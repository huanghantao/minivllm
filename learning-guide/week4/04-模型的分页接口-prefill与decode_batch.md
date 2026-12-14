# 第 4 章：模型的分页接口——prefill 与 decode_batch

> 本章你将
>
> 1. 分清 `prefill` 和 `decode_batch` 的每一行输入代表什么。
> 2. 把上一章的 K/V 缓存接进模型，跑通 A、B 的一次批量推理。
> 3. 用几行 PyTorch 代码，检查掩码有没有用错维度。

---

假设模型收到两个 token ID，`[52, 43]`。**算 43 的注意力时，它能看到 52 吗？**

得看这两个 token 属于谁。

- `prefill` 处理一个请求的整段提示词。如果提示词是 `[52, 43]`，43 就能看到前面的 52。
- `decode_batch` 让一批请求各走一步。如果 52 属于 A，43 属于 B，那 43 只能看到 B 的历史和自己。

上一章「写 2 行、读 8 行」的那一轮，就属于第二种情况。

## 4.1 52 和 43 是哪儿来的？

A 的提示词是 `[3, 1, 4]`，B 的是 `[7]`。缓存池仍有 4 个块，每块 4 个槽位。

上一章用 15、21 模拟 K 的值。这次让小模型自己算 K/V。表中每一行是一次模型调用，最右列是分数最高的 **token ID**。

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
| B prefill | 7 | 4 | **43** |
| A 解码 | 56 | 8 | **52** |
| A、B 解码 | `[52, 43]` | `[9, 5]` | `[57, 38]` |

看第二行。A 刚选出 56，槽位 3 里存的是谁的 K/V？是 **36** 的。等到 56 成为下一次输入，模型才会算出它的 K/V。

这期间，B 占了块 1，选出 43。等 A 带着 56 回来，块 0 已满，能拿到的下一个块是块 2。A 把 56 的 K/V 写到槽位 8，选出 52。两个请求可以一起走下一步了。

先看图里 B 这一行。左边输入 43，中间绿色的两列标着 7 和 43，那就是它能读到的两份 K/V。跟它一起输入的 52 在上面 A 那一行。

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
tables = [a, b]
token_ids = torch.tensor([52, 43])
slot_mapping = [bt.append_slot() for bt in tables]  # [9, 5]
positions = torch.tensor([bt.num_tokens - 1 for bt in tables])  # [5, 1]

logits = model.decode_batch(
    token_ids, positions, kv_cache, slot_mapping, tables
)
next_ids = logits.argmax(dim=-1).tolist()  # [57, 38]
```

为什么要减 1？`append_slot()` 已经把 A 的长度从 5 增到 6。第 6 个 token 的下标是 5，B 的第 2 个 token 同理，下标是 1。

> ⚠️ **每个新 token 只调一次 `append_slot()`。** 两层各有自己的缓存，都用同一个槽位号。每层都追加一次，会让同一个 token 占掉两个位置。

## 4.3 为什么只有 prefill 取 `x[-1]`？

打开 `minivllm/model/transformer.py`。三个类各有一对 `prefill` 和 `decode_batch`。先看 `MiniTransformer`。A 的提示词有 3 个 token，`prefill` 用 `arange` 生成位置 `[0, 1, 2]`。到了批量解码，`decode_batch` 直接接收上一节传来的 `[5, 1]`。

```python
# MiniTransformer
@torch.no_grad()
def prefill(self, input_ids, kv_cache, slot_mapping, block_table):
    L = input_ids.shape[0]
    positions = torch.arange(L, device=input_ids.device)
    x = self._embed(input_ids, positions)
    for block in self.blocks:
        x = block.prefill(x, kv_cache, slot_mapping, block_table)
    return self._head(x[-1])

@torch.no_grad()
def decode_batch(self, token_ids, positions, kv_cache, slot_mapping, block_tables):
    x = self._embed(token_ids, positions)
    for block in self.blocks:
        x = block.decode_batch(x, kv_cache, slot_mapping, block_tables)
    return self._head(x)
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
    x = x + self.attn.prefill(self.ln1(x), kv_cache, slot_mapping, block_table)
    x = x + self.mlp(self.ln2(x))
    return x

def decode_batch(self, x, kv_cache, slot_mapping, block_tables):
    x = x + self.attn.decode_batch(self.ln1(x), kv_cache, slot_mapping, block_tables)
    x = x + self.mlp(self.ln2(x))
    return x
```

</details>

## 4.4 prefill 只预测一个 token，为什么要写三行 K/V？

回到 A 的提示词 `[3, 1, 4]`。输出头只用最后一行，但 4 要读到前面的 3 和 1，后续 decode 也需要全部三份 K/V。

每个头有 3 个 query 和 3 个 key，算出一张 `3 × 3` 的分数表。`make_causal_mask(3, 3)` 遮住未来的位置，三个位置能看到的 ID 依次是 `[3]`、`[3, 1]`、`[3, 1, 4]`。换成开头假设的提示词 `[52, 43]`，43 也就能看到 52。

看 `MultiHeadAttention.prefill`。提示词长度 `L = 3`。投影后，每行的 32 个数拆成 4 个头，每头 8 个分量。K 和 V 的形状都是 `(3, 4, 8)`，正好写进槽位 `[0, 1, 2]`。

```python
# MultiHeadAttention
def prefill(self, x, kv_cache, slot_mapping, block_table):
    L = x.shape[0]
    q = self.q_proj(x).view(L, self.num_heads, self.head_dim)
    k = self.k_proj(x).view(L, self.num_heads, self.head_dim)
    v = self.v_proj(x).view(L, self.num_heads, self.head_dim)

    kv_cache.write(self.layer_idx, slot_mapping, k, v)
    slots = block_table.physical_slots()
    k_all, v_all = kv_cache.gather(self.layer_idx, slots)

    q4 = q.permute(1, 0, 2).unsqueeze(0)
    k4 = k_all.permute(1, 0, 2).unsqueeze(0)
    v4 = v_all.permute(1, 0, 2).unsqueeze(0)
    mask = make_causal_mask(L, L).to(x.device)
    out, _ = scaled_dot_product_attention(q4, k4, v4, mask)
    out = out.squeeze(0).permute(1, 0, 2).reshape(L, -1)
    return self.o_proj(out)
```

Week 2 的注意力函数按「批次、头、位置、头内分量」接收数据。跟着 `q` 看两步。

1. `permute(1, 0, 2)` 把头移到位置前面，`(3, 4, 8)` 变成 `(4, 3, 8)`。
2. `unsqueeze(0)` 补上批次维。这里只有 A，得到 `(1, 4, 3, 8)`。

算完后去掉批次维，把同一位置的四个头拼回一行，恢复成 `(3, 32)`。

> 💡 **刚写完就读回来，这次 `gather` 可以省吗？**
>
> 可以。首次 prefill 处理整段提示词，刚算出的 `k` 和 `v` 已经齐了。这里多读一次，方便检查块表读写。缓存仍要写，下一轮 decode 还要用。

## 4.5 一起 decode，43 为什么看不到 52？

回到最后一轮。注意力层先把 52 和 43 的 K/V 写到槽位 9 和 5，再用 `gather_padded` 按两张块表读回历史。

| 谁在查 | 读取槽位 | 对应的 token ID |
|---|---|---|
| A 的 52 | `[0, 1, 2, 3, 8, 9]` | `[3, 1, 4, 36, 56, 52]` |
| B 的 43 | `[4, 5]` | `[7, 43]`，右侧补 4 列零 |

试想一下，把 B 的掩码全部改成 `True`，43 就能看到 52 吗？

**还是看不到。** B 只读了槽位 4 和 5，52 的 K/V 在槽位 9。两条请求沿批次维各算各的。去掉掩码，只会让 B 补出的四列零也分走权重，就像上一章的口算实验。

### 这次每个头要算多少个分数？

每个请求只输入一个新 token，所以每个头只有 **1 个 query**。补齐后有 **6 个 key 位置**，分数表就是 `1 × 6`。每个 query 都在自己序列的末尾，没有未来的位置，只需遮住 B 的后四列。

```python
# MultiHeadAttention
def decode_batch(self, x, kv_cache, slot_mapping, block_tables):
    B = x.shape[0]
    q = self.q_proj(x).view(B, self.num_heads, 1, self.head_dim)
    k_new = self.k_proj(x).view(B, self.num_heads, self.head_dim)
    v_new = self.v_proj(x).view(B, self.num_heads, self.head_dim)
    kv_cache.write(self.layer_idx, slot_mapping, k_new, v_new)

    slot_lists = [bt.physical_slots() for bt in block_tables]
    k_all, v_all, pad_mask = kv_cache.gather_padded(self.layer_idx, slot_lists)
    k_all = k_all.permute(0, 2, 1, 3)
    v_all = v_all.permute(0, 2, 1, 3)
    mask = pad_mask.view(B, 1, 1, -1)

    out, _ = scaled_dot_product_attention(q, k_all, v_all, mask)
    out = out.squeeze(2).reshape(B, -1)
    return self.o_proj(out)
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

第 3 章返回的 `pad_mask` 形状是 `(2, 6)`。PyTorch 广播时从右往左对齐。看表里加粗的 2 落在哪一列。

| 张量 | 请求 | 头 | query | key |
|---|:---:|:---:|:---:|:---:|
| 分数 | 2 | 4 | 1 | 6 |
| 原掩码 | — | — | **2** | 6 |
| `view` 后 | **2** | 1 | 1 | 6 |

直接传进去，2 对上了 query 维。原来的 1 能广播成 2，所以 `masked_fill` 不会报错。试试下面的代码。

```python
import torch

scores = torch.zeros(2, 4, 1, 6)
pad_mask = torch.tensor([[True] * 6, [True] * 2 + [False] * 4])
wrong = scores.masked_fill(~pad_mask, float("-inf"))
mask = pad_mask.view(2, 1, 1, 6)
right = scores.masked_fill(~mask, float("-inf"))

print(tuple(wrong.shape))
# (2, 4, 2, 6)
print(tuple(right.shape))
# (2, 4, 1, 6)
```

`wrong` 给 A 的每个头都算出了两行，一行套用 A 的掩码，一行套用 B 的。用 `view(B, 1, 1, -1)` 把 2 放回批次维，同一请求的 4 个头就都用自己的掩码了。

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
