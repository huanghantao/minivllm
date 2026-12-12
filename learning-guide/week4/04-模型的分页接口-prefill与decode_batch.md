# 第 4 章：模型的分页接口——prefill 与 decode_batch

> 本章你将
>
> 1. 跟着两个请求跑一轮推理，分清 token ID、逻辑位置和写入槽位。
> 2. 把第 3 章的缓存读写接进 `MiniTransformer`、`DecoderBlock` 和 `MultiHeadAttention`。
> 3. 用真实的张量形状检查一处容易漏掉的掩码广播错误。

---

上一章，两个推理请求 A 和 B 在同一轮 decode 中各写入一行 K/V。现在把那一轮的参数摆在一起。

```python
positions    = [5, 1]
slot_mapping = [9, 5]
```

这里有两个 5。**第一个 5 属于 A，第二个 5 属于 B。**

A 的新 token 在自己的序列里排第 6，位置编号是 5，它的 K/V 要写到槽位 9。B 的新 token 在自己的序列里排第 2，位置编号是 1，它的 K/V 恰好写到槽位 5。把这两个列表弄混，张量形状照样正确，模型却会查错位置嵌入。

这次从提示词开始跑，看看这两行参数是怎样产生的，又分别被哪一行代码用掉。

## 4.1 先跑到上一章的那一轮

A 的提示词是 `[3, 1, 4]`，B 的提示词是 `[7]`。这些数字都是 token ID。继续用 4 个物理块、每块 4 个槽位的共享池。为了和第 5 章的测试对照，我们使用 `tests/conftest.py` 里的小模型配置和随机种子，在 CPU 上每次选 logits 最大的 token。

先让 A 单独跑两次，再让 B 加入。表中每一行都是一次模型调用，最右列是调用方从返回的 logits 中选出的 ID。[第 5 章的双请求实验](./05-铁证-分页和不分页一字不差.md#54-亲手复现再检查两行-logits)可以复现整张表。

<style>
{{#include ./paged-tables.css}}
</style>

| 模型调用 | 输入 ID | 写入槽位 | 选出的 ID |
|---|---|---|---|
| A 的 prefill | `[3, 1, 4]` | `[0, 1, 2]` | 36 |
| A 的第一次 decode | 36 | 3 | 56 |
| B 的 prefill | 7 | 4 | 43 |
| A 的第二次 decode | 56 | 8 | 52 |
| A、B 一起 decode | `[52, 43]` | `[9, 5]` | `[57, 38]` |

读到第二行时停一下。A 刚选出 56，块 0 已经填满。**此时缓存里有 36 的 K/V，56 还在等下一次前向。** 趁这段间隔，B 的提示词用掉了块 1。等 A 带着 56 回来，块池分给它的是块 2，所以这一步写到了槽位 8。

现在来看最后一行。批次行号 `j = 0` 对应 A，`j = 1` 对应 B。图中每列的 `i` 是请求内从 0 开始的逻辑位置。ID 标明这列 K/V 来自哪个 token，橙框标出本轮写入的位置。

![两个请求按行送入模型。A 输入 52，位置 5 写到槽位 9，读六个位置后选出 57。B 输入 43，位置 1 写到槽位 5，读两个位置后选出 38。](../../figures/out/w4_model_batch.png)

从左到右读 A 这一行。嵌入层用 `52` 查 token 向量，用 `5` 查位置向量。每层注意力把新算出的 K/V 写到 `9`，再读出 `[0, 1, 2, 3, 8, 9]`。最后，调用方从第 0 行 logits 中选出 57。下一步如果还要继续，57 就会成为 A 的新输入。

## 4.2 谁准备位置，谁分配槽位

Week 3 的 `forward` 从 `past_kv.seq_len()` 取一个共同的起始位置，再用 `arange` 为本次输入编号。上图里 A 从 5 开始，B 从 1 开始。一个起始位置已经描述不了这个批次。

我们给模型增加两个入口。`prefill` 一次处理一个请求的完整提示词，位置从 0 起连续排列。`decode_batch` 一次处理多个请求，每个请求输入一个 token，调用方给出各自的位置。

以图中最后一轮为例，假设 `a` 和 `b` 分别是两个请求的 `BlockTable`，长度还是 5 和 1。下面是调用方为这轮前向准备的全部信息。

```python
tables = [a, b]
token_ids = torch.tensor([52, 43], dtype=torch.long)
slot_mapping = [bt.append_slot() for bt in tables]          # [9, 5]
positions = torch.tensor([bt.num_tokens - 1 for bt in tables])  # [5, 1]

logits = model.decode_batch(token_ids, positions, kv_cache, slot_mapping, tables)
next_ids = logits.argmax(dim=-1).tolist()  # [57, 38]
```

为什么要减 1？`append_slot()` 已经把 A 的长度从 5 增到 6。刚刚追加的位置恰好是下标 5。也可以在追加前记录旧长度，两种写法得到相同的位置。最后的 `argmax(dim=-1)` 沿词表维取最大值的下标，每个请求各得到一个 ID。

一个请求每步只追加一次，所有层复用这一份 `slot_mapping`。第 0 层写自己的槽位 9，第 1 层也写自己的槽位 9。**如果在每层注意力里都调一次 `append_slot()`，同一个 token 就会让块表增长多次。** 本周由测试代码组织这些调用，Week 5 会把它们放进批量生成循环。

## 4.3 两个入口怎样走过同一组层

打开 `minivllm/model/transformer.py`，你会找到三对同名方法。先顺着模型入口走到注意力层，再看两种注意力各自怎样组织数据。

### MiniTransformer 选出哪些隐藏状态交给输出头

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

两个入口都调用 `_embed`，把 token 嵌入与位置嵌入相加。最值得对照的是最后一行。设隐藏维度为 `E`，词表大小为 `Vocab`。

- **prefill** 的 `x` 形状是 `(L, E)`。A 的三行分别对应提示词中的 3、1、4。预测整段提示词之后的 token，只用位置 2 的隐藏状态，所以 `_head(x[-1])` 给出一行 `(Vocab,)` 的 logits。
- **decode_batch** 的 `x` 形状是 `(B, E)`，这里的 `B` 表示批次大小。两行分别对应请求 A 和请求 B，各自都是当前最后一个位置。`_head(x)` 保留两行，返回 `(2, Vocab)`。如果照搬 `x[-1]`，A 的结果就丢了。

### DecoderBlock 把缓存参数传到注意力层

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

两条路径都保留了原有的归一化、残差连接和 MLP。注意力要读同一请求的其他位置，所以会收到块表。MLP 独立处理每一行，沿用 Week 2 的代码就够了。

## 4.4 prefill 要为三个位置同时算注意力

回到 A 的第一次调用。提示词 `[3, 1, 4]` 占了槽位 `[0, 1, 2]`。虽然最后只需要一行 logits，但后续 decode 会读这三个位置在每层的 K/V，所以三行都要经过投影并写入缓存。

令 `H` 表示头数，`D` 表示每个头的维度，`E = H × D`。本例有 4 个头，每头 8 维。投影后把 `(3, 32)` 拆成 `(3, 4, 8)`，正好满足第 3 章 `write` 的输入要求。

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

顺着 `q` 看维度变化。Week 2 的注意力函数按「批次、头、位置、头内分量」接收数据。`permute(1, 0, 2)` 把头移到位置前面，`unsqueeze(0)` 补上大小为 1 的批次维。于是 `(3, 4, 8)` 变成 `(1, 4, 3, 8)`。计算结束后再去掉批次维，把同一位置的四个头拼回一行，得到 `(3, 32)`。

这里有 3 个 query，也有 3 个 key。位置 0 只能看自己，位置 1 能看前两个，位置 2 能看全部三个。`make_causal_mask(3, 3)` 在一次并行计算中保留了这三种不同的可见范围。

> 💡 **刚写完就读回来，这次 `gather` 可以省吗？**
>
> 在这里可以。首次 prefill 一次处理完整提示词，刚投影出来的 `k` 和 `v` 已经包含全部历史。写入缓存是为了后面的 decode。教学实现额外读回一次，让你能单独检查块表读写是否正确，代价是多复制一次提示词的 K/V。

## 4.5 decode_batch 的两个 query 各自能看多远

现在回到图中的最后一轮。模型只收到 `[52, 43]`，因此每个请求只产生一个新 query。A 需要读 6 个位置，B 需要读 2 个。把两份历史补齐之后，**每个头要算的是两组各自独立的 `1 × 6` 分数**。两条请求分别位于批次维的第 0 行和第 1 行。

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

拿这轮的数字检查每个接口，重点看哪一维表示位置。

| 张量 | 本例形状 | 怎样读 |
|---|---|---|
| `q` | `(2, 4, 1, 8)` | 两个请求、四个头，每个头只有一个 query |
| `k_new` 和 `v_new` | `(2, 4, 8)` | `write` 要两行新数据，第一行写 9，第二行写 5 |
| 刚读回的 `k_all` | `(2, 6, 4, 8)` | 每个请求留六个位置，每个位置有四个头 |
| 换轴后的 `k_all` | `(2, 4, 6, 8)` | 每个头沿六个位置做注意力，V 做同样的换轴 |
| 注意力分数 | `(2, 4, 1, 6)` | 每个 query 对应六个分数 |
| 合头后的 `out` | `(2, 32)` | 去掉长度为 1 的查询维，每个请求恢复一行 |

这次为什么只用补齐掩码？每个 query 都在所属请求的最后一个真实位置，读到的历史只包含过去和自己。A 能看六列，B 能看前两列。图中 B 右侧灰色的四列才需要屏蔽。

### 少写一次 view，为什么掩码没有立刻报错

第 3 章返回的 `pad_mask` 形状是 `(2, 6)`。如果把它直接送进注意力，PyTorch 会从右向左对齐。6 对上了 key 维，**2 却对上了长度为 1 的 query 维**。实际运行下面的代码就能看到后果。

```python
import torch

scores = torch.zeros(2, 4, 1, 6)
pad_mask = torch.tensor([[True] * 6, [True] * 2 + [False] * 4])
wrong = scores.masked_fill(~pad_mask, float("-inf"))
mask = pad_mask.view(2, 1, 1, 6)
right = scores.masked_fill(~mask, float("-inf"))

print(tuple(wrong.shape))  # (2, 4, 2, 6)
print(tuple(right.shape))  # (2, 4, 1, 6)
```

错误在 `masked_fill` 这一步没有报出来。它给每个请求的每个头都造出了两行分数，一行套用 A 的掩码，一行套用 B 的掩码。等到合头时多出的那一维才会带来麻烦。`view(B, 1, 1, -1)` 把批次维放回最左边，让同一请求的所有头共用自己的掩码。

> 📌 **对照 vLLM 源码**
>
> 在课程使用的 vLLM v0.27.1 中，打开 `vllm/v1/worker/block_table.py`，找到 `compute_slot_mapping`。它把 `positions` 和块表一起交给内核来计算写入槽位。回想开头的两个 5，逻辑位置需要结合所属请求的块表，才能确定 K/V 存到哪里。

到这里，开头的两个 5 各有了去处。还有一个值得试的问题。假如有人写错了，把写入槽位当成位置编号传给模型，本周的测试一定能发现吗？

---

## 动手练习

1. 在 `minivllm/model/transformer.py` 完成三对方法。可以从 `MultiHeadAttention` 写起，再接上 `DecoderBlock` 和 `MiniTransformer`。
2. 运行 4.5 节的广播实验。打印 `wrong[0, 0]` 和 `right[0, 0]`，看看 A 的注意力里哪一行错误地屏蔽了后四列。
3. 在项目根目录运行单请求生成测试。下一章会让 B 加入，检查相同的模型能否处理不连续的块。

```bash
.venv/bin/pytest tests/test_w4.py -k paged_equals_naive
```

## 参考答案

卡住 20 分钟再对照 `reference/model/transformer.py` 的同名方法。广播实验里，`wrong[0, 0]` 的第二行来自 B 的掩码。A 应该只有一行分数，六个位置都可见。

---

👉 下一章：[第 5 章：铁证——分页和不分页一字不差](./05-铁证-分页和不分页一字不差.md)
