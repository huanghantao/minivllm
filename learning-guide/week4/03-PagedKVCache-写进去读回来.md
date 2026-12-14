# 第 3 章：PagedKVCache——写进去，读回来

> 本章你将
>
> 1. 用一行 PyTorch 代码，把两个请求的新数据写进不同的槽位。
> 2. 实现 `write` 和 `gather`，把散在不同块里的 K/V 按原顺序读回来。
> 3. 亲手算一遍，看看给短请求补几个零，为什么会改变注意力的结果。

---

上一章，我们给请求 A 的第 6 个 token 找到了一个位置，**槽位 9**。

现在模型算出了这个 token 的 K。先把它简化成一个数，假设是 15。

怎么把 15 放进去？

## 3.1 先往槽位 9 里放一个数

还是那 4 个块，每块 4 个槽位，合起来就是 16 个槽位。先只看一层的 K，打开 Python 就能试。

```python
import torch

K = torch.zeros(16, dtype=torch.long)
K[9] = 15
print(K[9].item())  # 15
```

上一章先查块表、再算偏移，算出来的槽位号，到这里直接当下标用就行了。

### 两个请求一起写呢？

让请求 B 也加入这一轮 decode。我们先在 A、B 的块表上各调一次 `append_slot()`，拿到槽位号。模型也按 A、B 的顺序算出两个新的 K。

| 请求 | 新算出的 K | 写到哪个槽位 |
|:---:|:---:|:---:|
| A | 15 | 9 |
| B | 21 | 5 |

两个请求，写两行就够了。

```python
K[9] = 15
K[5] = 21
```

如果有一百个请求，你可能会写个循环，把每个数和它要去的槽位配成一对。

```python
for slot, k in zip([9, 5], [15, 21]):
    K[slot] = k
```

同一件事，PyTorch 一行就能写完。

```python
K[[9, 5]] = torch.tensor([15, 21])
```

留意左边的两层方括号。里面的 `[9, 5]` 是一整个列表，外面的方括号把它当作下标。第一个数 15 去列表里的第一个槽位 9，第二个数 21 去槽位 5。

这种写法叫**高级索引赋值**。两个槽位隔得再远，写法也一样。

### 换个顺序读，会发生什么？

先按写入的顺序读一次，再试着让 B 排在 A 前面。

```python
print(K[[9, 5]].tolist())
# [15, 21]
print(K[[5, 9]].tolist())
# [21, 15]
```

缓存里的两个数都没动。交换一下列表里的下标，读出来的顺序就跟着换了。

**你想按什么顺序拿到数据，就按什么顺序给出槽位号。**

那 A 想按顺序拿回自己的 6 个 K，该给出哪几个槽位号？

## 3.2 把 A 散落在两个块里的历史读回来

上一章 2.4 节里，A 拿到了块 0 和块 2，中间的块 1 归 B。那时 A 已经有 6 个位置，B 有 2 个。

这次我们换个顺序，让 A 和 B 在同一轮里各写入自己的最后一个数。写入前，A 已经存了 10 到 14，B 只存了一个 20。写入后，恰好得到上一章的布局。

下面这段可以单独运行。我们直接用块表算好的槽位号，把这一轮从头跑一次。

```python
import torch

K = torch.zeros(16, dtype=torch.long)

# A 的 14 已经跨到了槽位 8
K[[0, 1, 2, 3, 8]] = torch.tensor(
    [10, 11, 12, 13, 14]
)
K[4] = 20

# 本轮 A、B 各写一个新数
K[[9, 5]] = torch.tensor([15, 21])

print(K[:6].tolist())
# [10, 11, 12, 13, 20, 21]
```

读了 6 个数，前 4 个都对。**读完 13，怎么就跳到 20 了？**

看下图中间的 K 那一行。找到蓝色的 13，往右挪一格，已经到了绿色的 B。A 的 14 在哪里？

![上方的 15 和 21 分别写入槽位 9 和 5。中间的缓存里，A 的 13 和 14 分处块 0 和块 2。下方按块表读取后，13 和 14 重新相邻。](../../figures/out/w4_paged_cache_io.png)

14 在紫色的块 2 里。读完槽位 3，下一步应该去槽位 8。这正是上一章的 `physical_slots()` 替我们安排好的顺序。

```python
a_slots = [0, 1, 2, 3, 8, 9]
b_slots = [4, 5]

print(K[a_slots].tolist())
# [10, 11, 12, 13, 14, 15]
print(K[b_slots].tolist())
# [20, 21]
```

再看图的左下角，13 和 14 又挨在一起了。

顺便找找开头那个 15。它在图的左上角排第一，沿着紫色箭头写进槽位 9，读回来时排在 A 的最后，正好是第 6 个。图里的 `A:5` 就是这个位置，编号从 0 开始。

### 缓存怎么知道哪些数属于 A？

它根本不知道。翻一下 `PagedKVCache` 的代码就能发现，`write` 和 `gather` 的参数里连请求 ID 都没有。

**块表知道 A 的数据在哪里，缓存拿到槽位号就能存取。**

现在把图里的 V 也算上。每个 token 在这一层都有一份 K 和一份 V，合起来叫一行 K/V。两者用同一个槽位号。算注意力时，每个请求都要读回自己的全部历史，包含刚写的那一行。

| 这一轮 | A | B | 合计 |
|---|:---:|:---:|:---:|
| 写入新 K/V | 1 行 | 1 行 | 2 行 |
| 读回全部 K/V | 6 行 | 2 行 | 8 行 |

这就是这一轮 decode 要做的事。**写进去 2 行，读回来 8 行。**

## 3.3 真实的 K/V 可不止一个数

刚才的 `K[9]` 里只有一个数。下一章的小模型有 4 个注意力头，每个头为这个 token 算出 8 个 K 分量。

现在，槽位 9 里要放一张 4 行、8 列的小表。还能用 `K[9]` 取吗？

可以。只要第一维仍然是槽位，选中它，后面的维度就全跟着回来了。

| 操作 | 刚才的小实验 | 4 个头，每头 8 个分量 |
|---|---|---|
| 整层 K 按槽位排开 | `(16,)` | `(16, 4, 8)` |
| 取一个槽位 `K[9]` | 一个数 | `(4, 8)` |
| 取两个槽位 `K[[9, 5]]` | `(2,)` | `(2, 4, 8)` |

### 可是，代码里的 K 有四个维度

打开 `minivllm/cache/paged_cache.py`。构造函数已经写好了，每层各有一个 K 张量和一个 V 张量。它们按「块、块内偏移、头、头内分量」存放，形状是 `(4, 4, 4, 8)`。

想继续用槽位号做下标，只要把前两维合起来。4 个块，每块 4 个槽位，正好还原成 16 个槽位。

在项目根目录试一下。这段只用到构造函数，两个 TODO 都空着也能跑。

```python
from minivllm.cache import paged_cache

cache = paged_cache.PagedKVCache(
    num_layers=2,
    num_blocks=4, block_size=4,
    num_heads=4, head_dim=8,
)

# (4, 4, 4, 8) 变成 (16, 4, 8)
layer_k = cache.k_cache[0]
flat_k = layer_k.view(-1, 4, 8)

# 写进槽位 9，从块 2 的偏移 1 读回
flat_k[9, 0, 0] = 15
print(layer_k[2, 1, 0, 0].item())
# 15.0
```

找一找图里两个带橙框的 9。左上角按块找，块 2 前面已有 8 个槽位，再偏移 1，正好是 9。下方按槽位找，一步就到了。

![左上角块 2 偏移 1 和下方展平后的槽位 9 指向右上角同一张 4 行 8 列的 K 表。第 0 个头的第 0 个分量被写成了 15。](../../figures/out/w4_paged_cache_view.png)

图右上角展开了这个槽位里的 32 个数。代码里最后两个下标 `0, 0` 选中了第 0 个头的第 0 个分量，所以小表里只有左上角变成了 15。

这里的缓存由 `torch.zeros` 连续分配。`view` 里的 `-1` 让 PyTorch 算出第一维是 16。**`flat_k` 和 `layer_k` 共享存储**，所以从一边写，另一边马上就能读到。

换到第 1 层，A 还是用槽位 9。但那一层有自己的张量，刚才写进去的 15 会跟过去吗？

```python
layer_1 = cache.k_cache[1]
print(layer_1[2, 1, 0, 0].item())
# 0.0
```

<details>
<summary>这两层 K/V 一共占多少内存？（选读）</summary>

每层有 16 个槽位。每个槽位放 32 个 K 分量和 32 个 V 分量。默认用 `float32`，每个数占 4 字节。

两层共占 `2 × 16 × (32 + 32) × 4 = 8192` 字节，也就是 8 KiB。请求归还块时，这些存储会留在池里，供下一个请求复用。[第 6 章](./06-PagedAttention到底省了什么.md)还会算一笔读回历史时的临时开销。

</details>

## 3.4 动手写出 `write` 和 `gather`

回到 `minivllm/cache/paged_cache.py` 的两个 TODO。先只看 K，把最关键的两行放在一起。

| 方法 | 核心操作 | 槽位顺序 |
|---|---|---|
| `write` | `flat_k[slots] = k` | 本轮输入顺序 |
| `gather` | `k = flat_k[idx]` | 请求内的顺序 |

看带方括号的那一项。它在等号左边，就往缓存里写。在等号右边，就从缓存里读。V 照着 K 再做一遍。想自己试试的话，现在就可以去填这两个方法了。

### 写入时，跟着输入走

记头数为 `H`，每个头的分量数为 `D`。这一轮有两个新 token，传进来的 `k` 和 `v` 形状都是 `(2, H, D)`。换成一次处理整段提示词的 prefill，有多少个 token，第一维就是多少。

输入第 0 行来自 A，要去槽位 9。第 1 行来自 B，要去槽位 5。按输入顺序把目的地记下来，就是 `slot_mapping = [9, 5]`。

```python
def write(self, layer_idx, slot_mapping, k, v):
    slots = torch.as_tensor(slot_mapping, dtype=torch.long, device=k.device)
    flat_k = self.k_cache[layer_idx].view(-1, self.num_heads, self.head_dim)
    flat_v = self.v_cache[layer_idx].view(-1, self.num_heads, self.head_dim)
    flat_k[slots] = k.to(self.dtype)
    flat_v[slots] = v.to(self.dtype)
```

把最后两行里的 `slots` 换成 `[9, 5]`，就是 3.1 节的写法。旧的 6 行 K/V 一行也不用搬。

> ⚠️ **能把 `[9, 5]` 排成 `[5, 9]` 吗？**
>
> 只给槽位号排序，输入的顺序却没变，A 的 15 就写进了 B 的槽位 5。块表给每个新位置分配独立的槽位，调用方还要保证它们和输入行一一对应。

### 读回来时，跟着请求走

A 要读 6 行，就把 A 的 `physical_slots()` 返回的 6 个槽位传进来。列表里第几个槽位，对应输出的第几行。

```python
def gather(self, layer_idx, slots):
    idx = torch.as_tensor(slots, dtype=torch.long, device=self.device)
    flat_k = self.k_cache[layer_idx].view(-1, self.num_heads, self.head_dim)
    flat_v = self.v_cache[layer_idx].view(-1, self.num_heads, self.head_dim)
    return flat_k[idx], flat_v[idx]
```

所以 A 拿到的 K 和 V 形状都是 `(6, H, D)`，B 拿到的都是 `(2, H, D)`。还记得那个 15 吗？它来自输入行 0，写到槽位 9，最后回到 A 的输出行 5。下标从 0 开始，正好是第 6 行。

两段代码开头的 `torch.as_tensor` 都把槽位列表或张量转成 `torch.long` 类型的整数索引。本课程把输入、索引和缓存放在同一设备上。写入时多出来的 `.to(self.dtype)` 把 K/V 转成缓存使用的数据类型。

### 把读回来的 15 改掉，缓存会跟着变吗？

刚才用 `view` 展平缓存，两边看到的是同一份数据。用列表取出六行也会共享存储吗？拿 3.2 节的 `K` 试一下。

```python
a = K[[0, 1, 2, 3, 8, 9]]
a[-1] = -1

print(a.tolist())
# [10, 11, 12, 13, 14, -1]
print(K[9].item())  # 15
```

15 还在。**用整数列表或一维整数张量做高级索引读取，拿到的是副本。** 改动 `gather` 返回的张量，缓存不会跟着变。

这也解释了一个容易写错的地方。直接写 `flat_k[slots] = k` 会更新缓存。如果先取出 `tmp = flat_k[slots]`，再执行 `tmp.copy_(k)`，改到的就只有副本了。

## 3.5 A 有 6 行，B 只有 2 行，怎么一起算？

下一章的 `decode_batch` 要让 A 和 B 一起算注意力。先回到每个槽位只装一个 K 和一个 V 的小例子。这次我们盯着 V 看。

| 请求 | 刚从缓存里读回来的 V |
|:---:|---|
| A | `[1, 2, 3, 4, 5, 6]` |
| B | `[8, 10]` |

想用 `torch.stack` 把它们叠成一批，两行得一样长。给 B 的右边补 4 个零，就能和 A 一样排到位置 5。

| 请求 | 0 | 1 | 2 | 3 | 4 | 5 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| A | 1 | 2 | 3 | 4 | 5 | 6 |
| B | 8 | 10 | **0** | **0** | **0** | **0** |

K 也一样补齐。现在两个请求各有 6 列了。

> 💡 **B 的块里明明只剩 2 个空槽位，怎么能补 4 列？**
>
> 这 4 列只存在于本次计算的临时张量里。我们给 B 留出和 A 一样宽的一行，把 8 和 10 放在左边，右边 4 列留零。缓存池里的 B 依然只占块 1，长度还是 2。

形状对上了。补进去的又全是 0，B 算出来的结果应该和单独算时一样吧？

## 3.6 明明只补了几个 0，怎么连结果都变了？

先让 B 单独算一次。

为了方便口算，我们特意让这个头的查询 `Q = 0`。这样它和每个 K 的点积都是 0，所有位置得分相同。还记得 Week 2 的 softmax 吗？得分相同，权重就平分。

B 只有两个位置，8 和 10 各占一半。输出正好是它们的平均数。

$$
\frac{8 + 10}{2} = 9
$$

记住这个 **9**。现在只给 B 的右边补 4 个零，再算一次。

这回有几个位置平分权重？

6 个。两个真实位置也只能各分到六分之一。

$$
\frac{8 + 10 + 0 + 0 + 0 + 0}{6} = 3
$$

**输出从 9 变成了 3。** 在这个例子里，补进去的零没改变分子，却改变了分母。

### 怎么让 B 拿回自己的那份权重？

给 B 配一行布尔值，前两个位置填 `True`，后四个填 `False`。这就是补齐掩码 `pad_mask` 里属于 B 的那一行。

```python
mask_b = [True] * 2 + [False] * 4
```

在 softmax **之前**，注意力函数把后面四个位置的分数设成负无穷。这样它们的权重都是 0，前两个位置重新各分到一半，输出就回到了 **9**。

在下面的实验里，先点「只补零」，看看 8 和 10 下方的柱子变矮了多少。再点「加掩码」，看看哪四根柱子消失了。

<div class="paged-mask-demo">
  <style>
    @media screen and (max-width: 480px) {
      main:has(.paged-mask-demo) h1 { font-size: clamp(24px, 7.25vw, 32px); text-wrap: balance; }
      main:has(.paged-mask-demo) h2 { font-size: clamp(20px, 6vw, 24px); }
      main:has(.paged-mask-demo) pre > code { font-size: clamp(12px, 3.7vw, 14px); padding-inline: 6px; }
    }
    main:has(.paged-mask-demo) .table-wrapper { container: paged-kv / inline-size; }
    @container paged-kv (max-width: 560px) {
      .table-wrapper table :is(th, td) { padding: 5px 4px; font-size: 14px; text-wrap: balance; }
      .table-wrapper table:has(th:nth-child(7)) { width: 100%; }
      table th:first-child { white-space: nowrap; }
    }
    .paged-mask-demo { container-type: inline-size; }
    .paged-mask-demo iframe { display: block; width: 100%; height: 316px; border: 0; }
    @container (max-width: 580px) { .paged-mask-demo iframe { height: 350px; } }
    @media print { .paged-mask-demo { display: none; } }
  </style>
  <iframe src="./interactive/paged-mask.html" title="比较请求 B 单独计算、只补零和加上掩码时的注意力权重与输出" loading="lazy" sandbox="allow-scripts"></iframe>
</div>

[单独打开实验，切换三种计算方式](./interactive/paged-mask.html)

**补零让张量的形状对得上，掩码让计算的结果对得上。**

### 回到代码，谁来填这行掩码？

`PagedKVCache` 已经提供了 `gather_padded`。把两个请求的槽位列表合在一起，得到 `slot_lists = [[0, 1, 2, 3, 8, 9], [4, 5]]`。传进去后，它会分别调用你写的 `gather`，把读回来的 K、V 和对应的掩码排好。

先看图里请求 B 的 V 和 mask 两行。找到 8 和 10，正下方是两个 `True`。再往右看，四个补齐位置上方的槽位号全是短横线，它们在缓存里没有对应的槽位。

![A 有六个真实位置，B 只有前两个位置来自槽位 4、5。B 右侧四列的 K 和 V 补零，掩码为 False。](../../figures/out/w4_paged_cache_batch.png)

读这个方法时，先看它怎么填 B 这一行。B 在批次里的下标是 1，只有 `[4, 5]` 两个槽位，所以三个张量都只填前两列。

| 填什么 | 填到哪里 | 填入的值 |
|---|---|---|
| K | `k[1, :2]` | 20、21 |
| V | `v[1, :2]` | 8、10 |
| 掩码 | `mask[1, :2]` | `True`、`True` |

K 和 V 填到哪里，`True` 就标到哪里。**即使一个真实的 V 恰好是 0，它也会被标为有效。** 右边 4 列没人写入，保留了初始化时的零和 `False`。

<details>
<summary>展开查看 gather_padded 的完整实现</summary>

```python
def gather_padded(self, layer_idx, slot_lists):
    B = len(slot_lists)
    lens = [len(s) for s in slot_lists]
    max_len = max(lens)
    k = torch.zeros(
        B, max_len, self.num_heads, self.head_dim,
        device=self.device, dtype=self.dtype,
    )
    v = torch.zeros_like(k)
    mask = torch.zeros(B, max_len, dtype=torch.bool, device=self.device)
    for b, slots in enumerate(slot_lists):
        kk, vv = self.gather(layer_idx, slots)
        k[b, : len(slots)] = kk
        v[b, : len(slots)] = vv
        mask[b, : len(slots)] = True
    return k, v, mask
```

这里的变量 `B` 表示批次大小，`max_len` 是本批最长的历史长度。循环先用 `gather` 把一个请求的有效历史复制出来，再填进预先分配好的批量张量。轮到请求 B 时，`slots = [4, 5]`，三处 `: len(slots)` 都变成了 `:2`。

</details>

这一轮有 2 个请求，最长的历史有 6 个位置。返回的 K 和 V 形状都是 `(2, 6, H, D)`，`pad_mask` 的形状是 `(2, 6)`。一共留了 12 个位置，其中 8 个来自缓存，4 个用来补齐。

> 📌 **对照 vLLM 源码**
>
> 在课程使用的 vLLM v0.27.1 中，打开 `vllm/v1/attention/backends/flash_attn.py`。写入时，`do_kv_cache_update` 也把 `slot_mapping` 交给 `reshape_and_cache_flash`。读取时，留意 `flash_attn_varlen_func` 的参数 `k=key_cache`、`v=value_cache` 和 `block_table=block_table`。这条路径让注意力内核直接按块表找数据，省去了我们先复制、再补齐整批历史的步骤。

最后再看一眼开头那个 15。它属于 A 的**位置 5**，写进了缓存的**槽位 9**。下一章，我们把这两个编号一起交给模型，看看它们各自被哪一行代码用掉。

---

## 动手练习

**1. 填好两个方法。** 在 `minivllm/cache/paged_cache.py` 中实现 `write` 和 `gather`。可以先写 K，再给 V 加上相同的操作。`gather_padded` 已经写好。

**2. 用自己的缓存跑一轮。** 在项目根目录运行下面的代码。和第一张图一样，每个位置只用一个数表示 K、一个数表示 V。`rows` 给这串数补上大小为 1 的头数和头内分量两个维度。

```python
import torch
from minivllm.cache.paged_cache import PagedKVCache

cache = PagedKVCache(
    num_layers=2, num_heads=1, head_dim=1, num_blocks=4, block_size=4,
)

def rows(values):
    return torch.tensor(values, dtype=torch.float32).view(-1, 1, 1)

# 本轮之前，第 0 层已缓存 A 的五行和 B 的一行
cache.write(
    0, [0, 1, 2, 3, 8],
    rows([10, 11, 12, 13, 14]), rows([1, 2, 3, 4, 5]),
)
cache.write(0, [4], rows([20]), rows([8]))

# 这一轮按 A、B 的顺序写入
cache.write(0, [9, 5], rows([15, 21]), rows([6, 10]))
a_slots, b_slots = [0, 1, 2, 3, 8, 9], [4, 5]

# 找回 A 的 15，再试着改掉它
ka, va = cache.gather(0, a_slots)
print(ka[:, 0, 0].tolist())
# [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
assert (ka[5].item(), va[5].item()) == (15, 6)
ka[5] = -1
assert cache.k_cache[0][2, 1].item() == 15
assert cache.k_cache[1][2, 1].item() == 0

# 一起读，检查 B 的补齐位置
k_all, v_all, pad_mask = cache.gather_padded(0, [a_slots, b_slots])
assert v_all[1, :, 0, 0].tolist() == [8, 10, 0, 0, 0, 0]
assert pad_mask[1].tolist() == [True, True, False, False, False, False]
```

**3. 跑本章的三条测试。** 它们分别检查按指定顺序写入和读回、各层独立存储，以及批量补齐与掩码。

```bash
.venv/bin/pytest tests/test_w4.py -k "paged_cache or gather_padded"
```

## 参考答案

卡住 20 分钟再看 `reference/cache/paged_cache.py`。如果形状正确但值对不上，先查输入行 0 的 15 有没有写进槽位 9，再查 A 的输出行 5 有没有从槽位 9 取回它。

---

👉 下一章：[第 4 章：模型的分页接口——prefill 与 decode_batch](./04-模型的分页接口-prefill与decode_batch.md)
