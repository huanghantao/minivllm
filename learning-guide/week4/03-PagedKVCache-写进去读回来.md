# 第 3 章：PagedKVCache——写进去，读回来

> 本章你将
>
> 1. 跟踪一次批量 decode，看清两个请求如何共用一层 K/V 缓存。
> 2. 实现 `PagedKVCache.write` 和 `gather`，分清哪些操作会修改缓存，哪些会复制数据。
> 3. 读懂 `gather_padded`，用一组数字算出漏掉掩码会怎样改变注意力输出。

---

两个独立的推理请求 A 和 B 共用一份 KV cache。A 缓存了 6 个 token，第一个放在槽位 0。你从缓存开头连续取出 6 行 K/V，张量形状完全正确，**最后两行却来自 B**。

从哪一行开始读错了？沿着上一章的块表走一遍，就能找到出错的那一步。

## 3.1 一轮 decode，写两行，读八行

沿用上一章 2.4 节的块表布局。共享池有 4 个物理块，每块 4 个槽位。A 持有块 0 和 2，B 持有块 1，块 3 仍然空闲。

把时间往前推一轮。A 的 5 个 token 已经占用槽位 `[0, 1, 2, 3, 8]`，B 的 1 个 token 占用槽位 `[4]`。现在两个请求一起执行 decode，各输入一个新 token。逻辑位置 `i` 从 0 开始计数，所以两个新 token 在各自请求中的位置分别是 5 和 1。

调度层依次调用 A、B 各自块表的 `append_slot()`，得到新 token 的写入槽位。追加后再调用 `physical_slots()`，就能拿到包含新位置的完整读取列表。

| 请求 | 位置 `i` | 写入槽位 | 读取槽位 |
|:---:|:---:|:---:|---|
| A | 5 | 9 | `[0, 1, 2, 3, 8, 9]` |
| B | 1 | 5 | `[4, 5]` |

先看模型的第 0 层。每个新 token 在这一层产生一行 K 和一行 V，下文合称一行 K/V。**写入时看本轮输入的行号 `j`，读取时看请求内的逻辑位置 `i`。**

- 写入时，`slot_mapping = [9, 5]`。输入行 0 来自 A，写入槽位 9。输入行 1 来自 B，写入槽位 5。
- 读取时，A 的 query 需要看到自己的 6 个位置，B 的 query 需要看到自己的 2 个位置。两份读取列表都包含刚写入的那一行。

为了让每个数都能追踪，示例只用一个注意力头，每个头只有一个分量。图中每列放一个位置的 K 和 V，`A:5` 表示请求 A 的逻辑位置 5。试着沿紫色连线，找出输入行 0 的 `(K, V) = (15, 6)` 最后出现在哪里。

![本轮输入 A 的位置 5 和 B 的位置 1 分别写到槽位 9 和 5。完整块池中，A 从块 0 和 2 读出六行，B 从块 1 读出两行。](../../figures/out/w4_paged_cache_io.png)

同一对 `(15, 6)` 从**输入行 0** 写到**槽位 9**，再回到 **A 的第 6 行**（下标 5）。中间的槽位号 9，正是上一章用块号和偏移算出来的。

## 3.2 为什么槽位 9 可以直接当张量下标

`BlockTable` 记录一个请求占用的块号和长度。真正的 K/V 保存在所有请求共享的 `PagedKVCache` 对象中。它的构造函数已经写好，`self.k_cache` 和 `self.v_cache` 各是一个列表，每层各分配一个张量。

```python
# PagedKVCache.__init__ 中分配缓存的部分
shape = (num_blocks, block_size, num_heads, head_dim)
self.k_cache = [
    torch.zeros(shape, device=device, dtype=dtype)
    for _ in range(num_layers)
]
self.v_cache = [
    torch.zeros(shape, device=device, dtype=dtype)
    for _ in range(num_layers)
]
```

记头数为 `H = num_heads`，每个头的维度为 `D = head_dim`。第 0 层的 K 张量形状是 `(4, 4, H, D)`。前两维选中一个物理块和一个块内偏移，剩下的 `(H, D)` 就是这个 token 在该层所有头的 K。

以 A 的位置 5 为例，块号为 2，偏移为 1。块 2 前面有两个完整的块，共 8 个槽位，因此它在展平后的下标是 `2 × 4 + 1 = 9`。

```python
# cache 是本例的 PagedKVCache 实例
layer_k = cache.k_cache[0]                                  # (4, 4, H, D)
flat_k = layer_k.view(-1, cache.num_heads, cache.head_dim)  # (16, H, D)
# layer_k[2, 1] 和 flat_k[9] 指向同一行，形状都是 (H, D)
```

这里的 `torch.zeros` 创建了连续张量。`view` 把前两维合在一起，`-1` 让 PyTorch 根据元素总数推断出 16。**`flat_k` 与 `layer_k` 共享存储**，写入 `flat_k[9]` 就更新了 `layer_k[2, 1]`。V 也用同一个槽位号。下一层仍用槽位 9，但写入的是那一层自己的张量。

由此也能算出缓存池占用的内存。每层有 `num_blocks × block_size` 个槽位，每个槽位为 K 和 V 共存放 `2 × H × D` 个元素。再乘以层数和每个元素的字节数，就是初始化时分配的 K/V 张量总大小。请求归还块后，这些存储留在池里供后续请求复用。

## 3.3 write 按输入顺序写入新行

`write(layer_idx, slot_mapping, k, v)` 接收某一层刚算出的 `n` 个 token 的 K/V。`k` 和 `v` 的形状都是 `(n, H, D)`，`slot_mapping` 有 `n` 个槽位号。对于输入行 `j`，`k[j]` 和 `v[j]` 一起写到该层的槽位 `slot_mapping[j]`。

处理一段长为 `L` 的提示词时，一次写入 `n = L` 行。本轮 decode 有两个请求各输入一个 token，所以 `n = 2`。A 的数据排在 B 前面，目标槽位却更靠后。若单独把 `[9, 5]` 排成 `[5, 9]`，A 的 `(15, 6)` 就会写到 B 的槽位 5，B 的 `(21, 10)` 则会写到 A 的槽位 9。

```python
def write(self, layer_idx, slot_mapping, k, v):
    slots = torch.as_tensor(slot_mapping, dtype=torch.long, device=k.device)
    flat_k = self.k_cache[layer_idx].view(-1, self.num_heads, self.head_dim)
    flat_v = self.v_cache[layer_idx].view(-1, self.num_heads, self.head_dim)
    flat_k[slots] = k.to(self.dtype)
    flat_v[slots] = v.to(self.dtype)
```

`torch.as_tensor` 把调用方传来的列表或张量统一为一维整数索引。本课程把输入和缓存放在同一设备上，`.to(self.dtype)` 将要写入的数据转换成缓存使用的类型。

最后两行是 PyTorch 的**高级索引赋值**。把这一轮的数字代进去，`flat_k[[9, 5]] = k` 会把 15 写到槽位 9，把 21 写到槽位 5。其余槽位保持原值。每个新位置都应有独立的目标槽位，调用方通过块表保证这一点。

## 3.4 gather 按槽位列表的顺序取回历史

现在可以复现开头的错误了。沿着图里的 K 这一行，比较两种读法。

| 读取方式 | 读到的 K 值 |
|---|---|
| `flat_k[:6]`，取池里的前 6 行 | `[10, 11, 12, 13, 20, 21]` |
| `flat_k[[0, 1, 2, 3, 8, 9]]`，按 A 的块表读取 | `[10, 11, 12, 13, 14, 15]` |

两份结果的形状都是 `(6, H, D)`。分歧出现在读完 13 的那一刻。连续切片接着取槽位 4、5，进入了 B 的块 1。A 的块表告诉我们，**读完槽位 3，下一行该去槽位 8 取**。这样才能接上 14 和 15。

调用方把 `BlockTable.physical_slots()` 返回的列表传给 `gather`。给定长度为 `L` 的列表 `slots`，`gather` 返回两个形状为 `(L, H, D)` 的新张量。输出行 `i` 的 K 和 V 都复制自槽位 `slots[i]`。

```python
def gather(self, layer_idx, slots):
    idx = torch.as_tensor(slots, dtype=torch.long, device=self.device)
    flat_k = self.k_cache[layer_idx].view(-1, self.num_heads, self.head_dim)
    flat_v = self.v_cache[layer_idx].view(-1, self.num_heads, self.head_dim)
    return flat_k[idx], flat_v[idx]
```

> ⚠️ **这两行代码看起来很像，修改的对象却不同。**
>
> `flat_k[idx] = k` 直接更新缓存中的指定行。若先写 `tmp = flat_k[idx]`，高级索引读取会创建副本，接着执行 `tmp.copy_(k)` 只会改到副本。可以在章末实验里亲手验证这个差别。

本轮写入只更新两个槽位，已有 K/V 留在原处。读取时，`gather` 仍要为 A 复制 6 行、为 B 复制 2 行。随着历史变长，读取的成本也会增长。

## 3.5 gather_padded 把两份历史放进同一个批次

下一章的 `decode_batch` 要把 A 和 B 的注意力放在一起算。A 的 K 有 6 行，B 的 K 只有 2 行，沿批次维直接堆叠时，长度维对不上。

`PagedKVCache` 已经提供了 `gather_padded`。调用方按批次顺序传入每个请求的完整槽位列表，方法把读出的数据左对齐，在右侧补零。用 `B` 表示批次大小，`max_len` 表示本批最长的历史长度。补齐后的 K 和 V 形状都是 `(B, max_len, H, D)`，布尔掩码 `pad_mask` 的形状是 `(B, max_len)`。

```python
slot_lists = [[0, 1, 2, 3, 8, 9], [4, 5]]
k_all, v_all, pad_mask = cache.gather_padded(0, slot_lists)
# k_all 和 v_all 的形状都是 (2, 6, H, D)
# pad_mask 的形状是 (2, 6)
```

![批量读取后，A 的六列都来自真实槽位。B 只有前两列来自槽位 4、5，右侧四列的 K 和 V 补零，mask 为 False。](../../figures/out/w4_paged_cache_batch.png)

图里有个容易混淆的细节。B 的块 1 只剩 **2 个空槽位**，为什么图里能补 **4 列零**？

**补零只发生在这次计算的临时张量里。** 批量输出为 B 留了 6 列，填入两个真实位置后，还差 4 列。整个批次的 K、V 各分配了 `2 × 6 = 12` 行，其中 8 行来自缓存。B 依旧只持有块 1，长度仍然是 2。

读下面这段实现时，留意循环中三处相同的 `:len(slots)`。同一个切片决定了 K 和 V 写入的范围，也决定了哪些位置的掩码为 `True`。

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

循环到请求 B 时，批次下标 `b = 1`，`slots = [4, 5]`。`gather` 复制这两行，循环再把它们填入 `k[1, :2]` 和 `v[1, :2]`。右侧四列保留初始化时的零，`mask[1, 2:]` 保持 `False`。即使某个真实位置的 K 或 V 恰好为零，它仍然有效。

## 3.6 为什么补了零还需要掩码

把请求 B 单独拿出来算一次。它的两个 V 值是 8 和 10。为了只观察补零的影响，令这个注意力头的查询 `Q = 0`，这样它与每个 K 的点积都为 0。Week 2 讲过，softmax 会给分数相同的位置分配相等的权重。关键就在于，有几个位置来分这份权重？

| 计算方式 | 每个真实位置的权重 | B 的输出 |
|---|:---:|:---:|
| 单独算 B | $1/2$ | $(8 + 10) / 2 = 9$ |
| 只补零 | $1/6$ | $(8 + 10) / 6 = 3$ |
| 补零并加掩码 | $1/2$ | $(8 + 10) / 2 = 9$ |

**补上的 V 虽然是 0，补齐位置仍会分走 softmax 的权重。** 下一章会将 `pad_mask` 传给注意力函数，在 softmax 之前把无效位置的分数设为负无穷。这样四个补齐位置的权重都为 0，B 的输出就和单独计算时相同。

<div class="paged-mask-demo">
  <style>
    main:has(.paged-mask-demo) .table-wrapper { container: paged-kv / inline-size; }
    @container paged-kv (max-width: 560px) {
      .table-wrapper table :is(th, td) { padding: 5px 4px; font-size: 14px; text-wrap: balance; }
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

> 📌 **对照 vLLM 源码**
>
> 在本课程使用的 vLLM v0.27.1 中，打开 `vllm/v1/attention/backends/flash_attn.py`。写入时，`do_kv_cache_update` 把 `slot_mapping` 传给 `reshape_and_cache_flash`。读取时，可以看到 `flash_attn_varlen_func` 直接接收缓存张量和 `block_table`。这里的注意力内核能按块表访问数据，省去了本章先把全部历史复制到补齐张量的步骤。

回到这一轮 decode，`slot_mapping = [9, 5]` 决定两行新 K/V 写到哪里，两张块表决定每个请求读回哪些行，`pad_mask` 决定这些行里哪些位置参与注意力。下一章会把这三步接到模型的每一层。

---

## 动手练习

**1. 实现两个方法。** 在 `minivllm/cache/paged_cache.py` 中完成 `write` 和 `gather`。`gather_padded` 已经写好，会调用你实现的 `gather`。

**2. 复现图里的数据。** 在项目根目录运行下面的 Python 代码。为了只验证缓存读写，这里直接使用上一章算出的槽位号，用小整数代替模型投影结果。

```python
import torch
from minivllm.cache.paged_cache import PagedKVCache

cache = PagedKVCache(
    num_layers=2, num_heads=1, head_dim=1, num_blocks=4, block_size=4,
)

def rows(values):
    return torch.tensor(values, dtype=torch.float32).view(-1, 1, 1)

# 本轮之前，第 0 层已缓存 A 的五行和 B 的一行。
cache.write(
    0, [0, 1, 2, 3, 8], rows([10, 11, 12, 13, 14]), rows([1, 2, 3, 4, 5]),
)
cache.write(0, [4], rows([20]), rows([8]))

# 同一轮 decode，输入顺序为 A、B。
cache.write(0, [9, 5], rows([15, 21]), rows([6, 10]))
a_slots, b_slots = [0, 1, 2, 3, 8, 9], [4, 5]
flat_k = cache.k_cache[0].view(-1, 1, 1)
ka, va = cache.gather(0, a_slots)
print(flat_k[:6, 0, 0].tolist())   # [10.0, 11.0, 12.0, 13.0, 20.0, 21.0]
print(ka[:, 0, 0].tolist())        # [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
assert (ka[5].item(), va[5].item()) == (15, 6)

# 改动读回的副本，再检查第 0 层和第 1 层的槽位 9。
ka[5] = -1
assert flat_k[9].item() == 15
assert cache.k_cache[1][2, 1].item() == 0

k_all, v_all, pad_mask = cache.gather_padded(0, [a_slots, b_slots])
assert v_all[1, :, 0, 0].tolist() == [8, 10, 0, 0, 0, 0]
assert pad_mask[1].tolist() == [True, True, False, False, False, False]
```

**3. 跑本章的三条测试。** 它们分别检查按指定顺序写入和读回、各层独立存储，以及批量补齐与掩码。

```bash
.venv/bin/pytest tests/test_w4.py -k "paged_cache or gather_padded"
```

## 参考答案

卡住 20 分钟再看 `reference/cache/paged_cache.py`。如果形状正确但值对不上，先检查 A 的输入行 0 是否写到了槽位 9，再检查读回时 A 的输出行 5 是否来自同一个槽位。

---

👉 下一章：[第 4 章：模型的分页接口——prefill 与 decode_batch](./04-模型的分页接口-prefill与decode_batch.md)
