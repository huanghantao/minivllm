# 第 4 章：模型的分页接口——prefill 与 decode_batch

> 本章你将
>
> 1. 分清 `prefill` 和 `decode_batch` 的每一行输入代表什么。
> 2. 把上一章的 K/V 缓存接进模型，跑通 A、B 的一次批量推理。
> 3. 用几行 PyTorch 代码，检查掩码有没有用错维度。

---

上一章，A 的第 6 个 token 在序列里的**位置是 5**，它的 K/V 写进了**槽位 9**。这次把缓存接进模型，看看这两个编号分别用在哪里。

我们给小模型加两个入口。

- `prefill` 接收一个请求的整段提示词，返回一组分数，用来选出第一个新 token。
- `decode_batch` 让一批请求各走一步。每个请求输入一个 token，各自得到一组预测下一个 token 的分数。

## 4.1 从提示词到 A、B 一起解码

A 的提示词是 `[3, 1, 4]`，B 的是 `[7]`。缓存池仍有 4 个块，每块 4 个槽位。

上一章用 15、21 模拟 K 的值。这次让小模型自己算 K/V。表中每行是一次模型调用，最右列是分数最高的 token ID。A 单独解码时也用 `decode_batch`，这时批次大小为 1。

<style>
{{#include ./paged-tables.css}}
@container paged-table (min-width: 280px) {
  .tensor-shapes td code { white-space: nowrap; }
}
</style>

| 模型调用 | 输入 ID | 写入槽位 | 下个 ID |
|---|---|---|---|
| A prefill | `[3, 1, 4]` | `[0, 1, 2]` | 36 |
| A 解码 | 36 | 3 | 56 |
| B prefill | 7 | 4 | 43 |
| A 解码 | 56 | 8 | 52 |
| A、B 解码 | `[52, 43]` | `[9, 5]` | `[57, 38]` |

看第二行。A 用 **36 的 K/V** 填满了块 0，选出 56。等到 56 成为下一次输入，模型才会算出它的 K/V。

这期间，B 占了块 1。于是 A 拿到块 2，把 56 的 K/V 写进这个块的第一个槽位 8。

下图展开了表里的最后一次调用。沿着 A 这一行从左往右读，模型收到 52，把它的 K/V 写进槽位 9，读回 6 个位置的 K/V，最后选出 57。

![橙框标出本轮写入的位置。A 输入 52，位置 5 写到槽位 9。B 输入 43，位置 1 写到槽位 5。](../../figures/out/w4_model_batch.png)

图中 `j` 是请求的行号，`i` 是请求内的位置。橙框标出本轮写入的 K/V。最右边的 57 和 38 还没有自己的 K/V。

> 表和图使用 `tests/conftest.py` 的配置与随机种子，在 CPU 上每步选分数最高的 ID。[第 5 章的双请求实验](./05-铁证-分页和不分页一字不差.md#54-亲手复现再检查两行-logits)可以复现这五次调用。

## 4.2 A 的 52、5、9 分别交给谁？

把图左边的参数按请求排好，看看两个 5 分别属于谁。

```python
#                A   B
token_ids    = [52, 43]
positions    = [ 5,  1]
slot_mapping = [ 9,  5]
```

读 A 这一列。`_embed` 用 52 查 token 嵌入，用 5 查位置嵌入，再把两个向量相加。到了注意力层，`write` 把新算出的 K/V 写进槽位 9。

**第一个 5 是 A 的位置，第二个 5 是 B 的槽位。** 如果用 `slot_mapping` 代替 `positions`，形状完全一样，查到的位置向量却错了。

Week 3 的 `forward` 用 `past_kv.seq_len()` 取一个共同的起始位置。这一轮 A 从 5 开始，B 从 1 开始，调用方要分别查两张块表。

下面是表中最后一次调用。前四次的 K/V 已经写好，块表 `a`、`b` 的长度分别是 5 和 1。

```python
tables = [a, b]  # 2 张块表
token_ids = torch.tensor([52, 43])  # (2,)
slot_mapping = [bt.append_slot() for bt in tables]  # 列表 [9, 5]
positions = torch.tensor([bt.num_tokens - 1 for bt in tables])  # (2,)  [5, 1]

logits = model.decode_batch(
    token_ids, positions, kv_cache, slot_mapping, tables
)  # logits (2, 64)
next_ids = logits.argmax(dim=-1).tolist()  # argmax 得到 (2,)，转成列表 [57, 38]
```

为什么要减 1？`append_slot()` 已经把 A 的长度从 5 增到 6。第 6 个 token 的下标是 5，B 的第 2 个 token 同理，下标是 1。

> ⚠️ **每个新 token 只调一次 `append_slot()`。** 两层各有自己的缓存，都用同一个槽位号。每层都追加一次，会让同一个 token 占掉两个位置。

## 4.3 为什么只有 prefill 取 `x[-1]`？

打开 `minivllm/model/transformer.py`。三个类各有一对 `prefill` 和 `decode_batch`。先看 `MiniTransformer`。A 的提示词有 3 个 token，`prefill` 用 `arange` 生成位置 `[0, 1, 2]`。到了批量解码，`decode_batch` 直接接收上一节传来的 `[5, 1]`。

```python
# MiniTransformer
@torch.no_grad()
def prefill(self, input_ids, kv_cache, slot_mapping, block_table):
    L = input_ids.shape[0]  # input_ids (3,)，L = 3
    positions = torch.arange(L, device=input_ids.device)  # (3,)
    x = self._embed(input_ids, positions)  # (3, 32)
    for block in self.blocks:
        x = block.prefill(x, kv_cache, slot_mapping, block_table)  # (3, 32)
    return self._head(x[-1])  # x[-1] (32,) → logits (64,)

@torch.no_grad()
def decode_batch(self, token_ids, positions, kv_cache, slot_mapping, block_tables):
    # token_ids 和 positions 各 (2,)
    x = self._embed(token_ids, positions)  # (2, 32)
    for block in self.blocks:
        x = block.decode_batch(x, kv_cache, slot_mapping, block_tables)  # (2, 32)
    return self._head(x)  # (2, 32) → (2, 64)
```

最后一行为什么不同？**每个请求只需要最后一个位置的隐藏状态。** 输出头 `_head` 把这一行的 32 个数变成词表里 64 个候选 token 的分数。

<div class="tensor-shapes">

| 调用 | `x` 的形状 | 交给 `_head` 的行 | logits |
|---|---|---|---|
| prefill | `(3, 32)` | 三行都属于 A，只取最后一行 | `(64,)` |
| 批量解码 | `(2, 32)` | A、B 各占一行，两行都取 | `(2, 64)` |

</div>

如果第二种情况也取 `x[-1]`，只剩下 B。保留两行，调用方才能分别用 `argmax` 选出 57 和 38。

中间的 `DecoderBlock` 沿用 Week 2 的归一化、残差连接和 MLP，只需把缓存、写入槽位和块表传给 `self.attn`。

<details>
<summary>展开看 DecoderBlock 的两个方法</summary>

```python
# DecoderBlock
def prefill(self, x, kv_cache, slot_mapping, block_table):
    # x、ln1 输出、注意力输出和残差相加的结果都是 (3, 32)
    x = x + self.attn.prefill(self.ln1(x), kv_cache, slot_mapping, block_table)
    x = x + self.mlp(self.ln2(x))  # (3, 32) → (3, 128) → (3, 32)
    return x  # (3, 32)

def decode_batch(self, x, kv_cache, slot_mapping, block_tables):
    # x、ln1 输出、注意力输出和残差相加的结果都是 (2, 32)
    x = x + self.attn.decode_batch(self.ln1(x), kv_cache, slot_mapping, block_tables)
    x = x + self.mlp(self.ln2(x))  # (2, 32) → (2, 128) → (2, 32)
    return x  # (2, 32)
```

</details>

## 4.4 prefill 只预测一个 token，为什么要写三行 K/V？

回到 A 的提示词 `[3, 1, 4]`。输出头只用最后一行来预测 36。下一轮把 36 送回模型时，注意力层需要用到前三个位置的 K/V，所以 prefill 要把三行都存下来。

每个头有 3 个 query 和 3 个 key，算出一张 `3 × 3` 的分数表。`make_causal_mask(3, 3)` 遮住未来的位置，三个位置能看到的 ID 依次是 `[3]`、`[3, 1]`、`[3, 1, 4]`。

看 `MultiHeadAttention.prefill`。提示词长度 `L = 3`。投影后，每行的 32 个数拆成 4 个头，每头 8 个分量。K 和 V 的形状都是 `(3, 4, 8)`，正好写进槽位 `[0, 1, 2]`。

```python
# MultiHeadAttention
def prefill(self, x, kv_cache, slot_mapping, block_table):
    L = x.shape[0]  # x (3, 32)，L = 3
    # Q、K、V 投影后各为 (3, 32)，view 将 32 拆成 4 个头，每头 8 维
    q = self.q_proj(x).view(L, self.num_heads, self.head_dim)  # (3, 4, 8)
    k = self.k_proj(x).view(L, self.num_heads, self.head_dim)  # (3, 4, 8)
    v = self.v_proj(x).view(L, self.num_heads, self.head_dim)  # (3, 4, 8)

    # K、V 各写 3 行，每行 (4, 8)
    kv_cache.write(self.layer_idx, slot_mapping, k, v)
    slots = block_table.physical_slots()  # 3 个槽位 [0, 1, 2]
    k_all, v_all = kv_cache.gather(self.layer_idx, slots)  # 各 (3, 4, 8)

    # permute 后各为 (4, 3, 8)，unsqueeze 再补上批次维
    q4 = q.permute(1, 0, 2).unsqueeze(0)      # (1, 4, 3, 8)
    k4 = k_all.permute(1, 0, 2).unsqueeze(0)  # (1, 4, 3, 8)
    v4 = v_all.permute(1, 0, 2).unsqueeze(0)  # (1, 4, 3, 8)
    mask = make_causal_mask(L, L).to(x.device)  # (3, 3)
    # out (1, 4, 3, 8)，注意力权重 (1, 4, 3, 3)
    out, _ = scaled_dot_product_attention(q4, k4, v4, mask)
    # squeeze → (4, 3, 8)，permute → (3, 4, 8)，reshape → (3, 32)
    out = out.squeeze(0).permute(1, 0, 2).reshape(L, -1)
    return self.o_proj(out)  # (3, 32)
```

Week 2 的注意力函数按「批次、头、位置、头内分量」接收数据。跟着 `q` 看两步。

1. `permute(1, 0, 2)` 把头移到位置前面，`(3, 4, 8)` 变成 `(4, 3, 8)`。
2. `unsqueeze(0)` 补上批次维。这里只有 A，得到 `(1, 4, 3, 8)`。

算完后去掉批次维，把同一位置的四个头拼回一行，恢复成 `(3, 32)`。

> 💡 **刚写完就读回来，这次 `gather` 可以省吗？**
>
> 可以。首次 prefill 处理整段提示词，刚算出的 `k` 和 `v` 已经齐了。这里多读一次，方便检查块表读写。缓存仍要写，下一轮 decode 还要用。

## 4.5 decode_batch 怎样处理长短不同的请求？

回到最后一轮。注意力层把 52 和 43 的 K/V 分别写到槽位 9 和 5。写完后，两张块表给出了各自的读取顺序。

| 请求 | 读取槽位 | 对应的 token ID |
|---|---|---|
| A | `[0, 1, 2, 3, 8, 9]` | `[3, 1, 4, 36, 56, 52]` |
| B | `[4, 5]` | `[7, 43]` |

把这两组槽位号传给[上一章的 `gather_padded`](./03-PagedKVCache-写进去读回来.md#回到代码谁来填这行掩码)，它会做三件事。

1. **读取 K/V**，按槽位列表的顺序读回 A 的 6 个位置和 B 的 2 个位置。
2. **补齐 K/V**，在 B 的 K 和 V 右边各补 4 列零，和 A 对齐。
3. **生成掩码** `pad_mask`，真实位置标为 `True`，补出的 4 列标为 `False`，防止它们分走注意力权重。

每个请求只输入一个新 token，所以每个头只有 **1 个 query**。补齐后有 **6 个 key 位置**，分数表就是 `1 × 6`。当前 token 已经在序列末尾，没有未来的位置需要遮住，用补齐掩码就够了。

```python
# MultiHeadAttention
def decode_batch(self, x, kv_cache, slot_mapping, block_tables):
    B = x.shape[0]  # x (2, 32)，B = 2
    # Q、K、V 投影后各为 (2, 32)，只有 Q 要保留长度为 1 的查询维
    q = self.q_proj(x).view(B, self.num_heads, 1, self.head_dim)   # (2, 4, 1, 8)
    k_new = self.k_proj(x).view(B, self.num_heads, self.head_dim)  # (2, 4, 8)
    v_new = self.v_proj(x).view(B, self.num_heads, self.head_dim)  # (2, 4, 8)
    # K、V 各写 2 行，每行 (4, 8)
    kv_cache.write(self.layer_idx, slot_mapping, k_new, v_new)

    # 两个槽位列表，长度分别为 6 和 2
    slot_lists = [bt.physical_slots() for bt in block_tables]
    # k_all、v_all 各 (2, 6, 4, 8)，pad_mask (2, 6)
    k_all, v_all, pad_mask = kv_cache.gather_padded(self.layer_idx, slot_lists)
    k_all = k_all.permute(0, 2, 1, 3)  # (2, 6, 4, 8) → (2, 4, 6, 8)
    v_all = v_all.permute(0, 2, 1, 3)  # (2, 6, 4, 8) → (2, 4, 6, 8)
    mask = pad_mask.view(B, 1, 1, -1)  # (2, 6) → (2, 1, 1, 6)

    # out (2, 4, 1, 8)，注意力权重 (2, 4, 1, 6)
    out, _ = scaled_dot_product_attention(q, k_all, v_all, mask)
    out = out.squeeze(2).reshape(B, -1)  # (2, 4, 8) → (2, 32)
    return self.o_proj(out)  # (2, 32)
```

代码中的 `B` 是批次大小，本轮是 2。对照下表，看看 6 个历史位置在哪一维。

<div class="tensor-shapes">

| 张量 | 形状 | 怎样读 |
|---|---|---|
| `q` | `(2, 4, 1, 8)` | 2 个请求，各有 4 个头，每头 1 个 query，8 维 |
| 新 K、V | `(2, 4, 8)` | 两个新 token，各写一行 |
| 读回的 K、V | `(2, 6, 4, 8)` | 每个请求留 6 个位置，每个位置有 4 个头 |
| 换轴后的 K、V | `(2, 4, 6, 8)` | 把头移到位置前面，和 `q` 对齐 |
| 注意力分数 | `(2, 4, 1, 6)` | 每个 query 对应 6 个分数 |

</div>

算完后，`squeeze(2)` 去掉长度为 1 的查询维，四个头拼回 32 个数，得到 `(2, 32)`。A、B 各占一行。

### 掩码已经是两行六列，为什么还要 view？

**同一个请求的 4 个头，应该共用一行掩码。**

先只看请求 B。每个头有 1 个 query，会算出 6 个分数。把 4 个头的分数排成 4 行，拿一组好认的数试试。

```python
import torch

scores_b = torch.tensor([
    [1, 2, 3, 4, 5, 6],  # 头 0
    [2, 3, 4, 5, 6, 7],  # 头 1
    [3, 4, 5, 6, 7, 8],  # 头 2
    [4, 5, 6, 7, 8, 9],  # 头 3
], dtype=torch.float32)  # (4, 6)
mask_b = torch.tensor([
    [True, True, False, False, False, False]
])  # (1, 6)

masked_b = scores_b.masked_fill(~mask_b, float("-inf"))  # (4, 6)
print(masked_b)
# tensor([[1., 2., -inf, -inf, -inf, -inf],
#         [2., 3., -inf, -inf, -inf, -inf],
#         [3., 4., -inf, -inf, -inf, -inf],
#         [4., 5., -inf, -inf, -inf, -inf]])
```

只写了一行掩码，怎么四行的后四列全变成了 `-inf`？

这和 [Week 1 的广播加法](../week1/03-张量形状-从算法到代码.md#37-广播长度-1-的轴为什么有用)一样。那时两行数共用一行加数，这里 4 个头共用一行掩码。计算时，掩码从 `(1, 6)` 广播到 `(4, 6)`。

`~mask_b` 选中原来为 `False` 的位置，`masked_fill` 把这些位置的分数填成 `-inf`。经过 softmax，它们的权重就变成了 0。

**现在把 A 加回来。** 分数的形状是 `(2, 4, 1, 6)`，掩码的形状是 `(2, 6)`。两边的 2 都代表请求，得让它们对齐。

`pad_mask.view(B, 1, 1, -1)` 把掩码变成 `(2, 1, 1, 6)`。`B` 是批次大小 2，中间两个 1 分别给头和 query 留出位置。`-1` 让 PyTorch 自动算出最后一维的长度，这里是 6。

| 张量 | 请求 | 头 | query | key |
|---|:---:|:---:|:---:|:---:|
| `scores` | 2 | 4 | 1 | 6 |
| `view` 后的掩码 | 2 | **1** | 1 | 6 |
| 广播时的效果 | 2 | **4** | 1 | 6 |

**`view` 只调整形状，`masked_fill` 才用到广播。** 头这一维从 1 广播到 4，A 的 4 个头共用第一行，B 的 4 个头共用第二行。

**省掉 `view` 会怎样？** PyTorch 从右往左对齐，左边缺的轴按 1 处理。看掩码里的 2 落到了哪一列。

| 张量 | 请求 | 头 | query | key |
|---|:---:|:---:|:---:|:---:|
| `scores` | 2 | 4 | **1** | 6 |
| 原掩码右对齐后 | 1 | 1 | **2** | 6 |
| 广播后的结果 | 2 | 4 | **2** | 6 |

这次轮到分数的 query 维从 1 广播到 2。`masked_fill` 不会报错，却会给同一行分数套上两份掩码。跑一下就能看出区别。

```python
import torch

B = 2
scores = torch.zeros(B, 4, 1, 6)  # (2, 4, 1, 6)
pad_mask = torch.tensor([
    [True] * 6,               # A
    [True] * 2 + [False] * 4,  # B
])  # (2, 6)

wrong = scores.masked_fill(~pad_mask, float("-inf"))  # (2, 4, 2, 6)
mask = pad_mask.view(B, 1, 1, -1)                     # (2, 1, 1, 6)
right = scores.masked_fill(~mask, float("-inf"))      # (2, 4, 1, 6)

print(tuple(wrong.shape))
# (2, 4, 2, 6)
print(tuple(right.shape))
# (2, 4, 1, 6)
```

看 A 的第一个头。`wrong[0, 0]` 有两行，第一行用了 A 的掩码，第二行却用了 B 的。A 只有一个 query，所以应该像 `right[0, 0]` 那样，只保留一行，6 个位置都有效。

> 📌 **对照 vLLM 源码**
>
> 在课程使用的 vLLM v0.27.1 中，打开 `vllm/v1/worker/block_table.py`，找到 `compute_slot_mapping`。它把 `positions` 和块表一起交给内核，算出每个 token 的写入槽位。

还记得 A 的位置 5 和槽位 9 吗？假如有人把槽位号当成位置编号传给模型，下面这条生成测试一定能发现吗？

---

## 动手练习

1. 在 `minivllm/model/transformer.py` 完成三对方法。先写 `MultiHeadAttention`，再接上 `DecoderBlock` 和 `MiniTransformer`。
2. 运行 4.5 节的广播实验，比较 `wrong[0, 0]` 和 `right[0, 0]`。检查 A 的第一个头有几行分数，每行能看几个位置。
3. 在项目根目录跑下面的单请求测试。下一章再让 B 加入，检查不连续的块。

```bash
.venv/bin/pytest tests/test_w4.py -k paged_equals_naive
```

## 参考答案

卡住 20 分钟再看 `reference/model/transformer.py` 的同名方法。广播实验中，`wrong[0, 0]` 有两行，分别允许看 6 个和 2 个位置。`right[0, 0]` 只有一行，6 个位置都可见。

---

👉 下一章：[第 5 章：铁证——分页和不分页一字不差](./05-铁证-分页和不分页一字不差.md)
