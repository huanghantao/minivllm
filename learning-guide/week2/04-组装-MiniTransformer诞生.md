# 第 4 章：组装——MiniTransformer 诞生

> 本章你将：
> 1. 搞懂嵌入（embedding）：怎么把一个词变成一串数，以及为什么还要告诉模型"顺序"；
> 2. 把 N 个 DecoderBlock 堆起来，接上最后的输出头 `lm_head`；
> 3. 写出 `MiniTransformer.forward`，让 `tests/test_w2.py` 8 个测试全绿；
> 4. 亲眼看到我们自己模型的真实注意力热力图和整机结构图。

---

## 4.1 整机地图：先知道自己在造什么

上一章造好了一层 `DecoderBlock`：接收每个词当前的向量，返回形状相同、数值更新后的向量。
这一章把多层这样的加工站接起来，在前面接上嵌入、后面接上输出头，组成完整的
`MiniTransformer`。先看全貌：

![MiniTransformer 结构图：嵌入 → N 层 DecoderBlock → LayerNorm → lm_head → logits](../../figures/out/w2_transformer_map.png)

整机分四段：

1. **嵌入**：token id + 位置 → 每个词一个 64 维向量；
2. **N 层 DecoderBlock**：逐层更新词向量，每层有各自的参数；
3. **最后的 LayerNorm**（`ln_f`）：出厂前最后一次校准；
4. **lm_head**：把每个位置的向量变成"词表里每个词的分数"——这就是 logits。

## 4.2 嵌入：词 → 坐标

模型不认识"小猫"这两个字，它只认识数字。分词器已经把词换成了 id
（比如"小猫" = 5），但一个孤零零的整数没法算注意力——需要把每个 id 变成
一个**向量**。这就是 `nn.Embedding`：

```python
self.tok_emb = nn.Embedding(C.vocab_size, C.hidden_size)
```

一句话解释：`nn.Embedding(V, E)` 就是一张 `(V, E)` 的查找表——**词表里每个词
发一张"身份证"，默认每张是 64 个数**。输入 `torch.tensor(5, dtype=torch.long)` 就会取第 5 行；
实际调用时要传整数张量。这些数随机初始化，训练会把它们调整成有利于后续预测的初始表示。
同一个 id 查到同一行，具体语境下的含义还要经过后面的 Transformer 层加工。

但光这样还不够。看这两句：

```
小狗 追 小猫
小猫 追 小狗
```

词相同，角色却随**顺序**变化。单看 `QKᵀ` 的内容匹配，里面没有显式的位置编号或距离。
因果掩码提供了“只能看左侧和自己”的可见范围；本模型还给每个位置加入一份可学习的
绝对位置向量，让后续层直接使用位置信息。这就是位置嵌入：

```python
self.pos_emb = nn.Embedding(C.max_seq_len, C.hidden_size)
```

又一张查找表：位置 0 一个向量、位置 1 一个向量……默认 `max_seq_len=128`，
每个位置也是 64 维。这两张表分别学习“词是谁”和“词在哪里”。

最终每个词的输入表示是**词的身份 + 位置的身份**，直接相加：

```python
def _embed(self, input_ids, positions):
    return self.tok_emb(input_ids) + self.pos_emb(positions)
```

> 💡 **你可能会问：词向量和位置向量直接加起来，不会互相污染吗？**
>
> 相加会把两份数混合，后续层接收到的是它们的和。词嵌入、位置嵌入和后续权重会联合学习，
> 让这个和能用于预测；不需要预先规定哪些维度只表示词、哪些只表示位置，也不保证两种信息
> 自动分到互不干扰的方向。Week 6 的 Qwen3 会采用另一种位置机制 RoPE。

## 4.3 堆叠 N 层 + 输出头

```python
self.blocks = nn.ModuleList(
    [DecoderBlock(C, i) for i in range(C.num_layers)]
)
self.ln_f = nn.LayerNorm(C.hidden_size)
self.lm_head = nn.Linear(C.hidden_size, C.vocab_size, bias=False)
```

`nn.ModuleList` 就是“一个装着子模块的 Python 列表”，PyTorch 靠它发现里面的参数。
默认 `num_layers=2`，这里会创建两层，**每层都有自己的一套参数**。
第二层读取的是第一层**已经融合过前文信息**的表示，再继续组合、加工；
每一层都保持相同的因果规则，输入、输出也始终是每个位置一个 64 维向量。

所有层加工完以后，`ln_f` 再为每个词的向量做一次校准，
`lm_head` 则把每个位置的 64 维向量变成 **128 个分数**，词表里每个词各得一分。
这些分数叫 **logits**——“还没归一化的打分，谁大谁更可能”。
Week 1 你已经在 `last_token_logits` 和 argmax 里用过它了，现在知道它是哪来的。

默认 `MiniConfig`（vocab=128, hidden=64, 2 层, 4 头）总共 **124,160** 个参数，
约 12 万。对比一下：Qwen3-0.6B 约有 6 亿个，是我们的五千倍。这个尺寸便于在 CPU 上做实验，
也保留了嵌入、注意力、MLP、残差、输出头这些共同骨架。Qwen3 的归一化、位置编码等具体设计，
会在 Week 6 实现。
具体怎么算，可以在跑通模型后再看[章末的可选阅读](#parameter-count)。

## 4.4 MiniTransformer.forward：整机总装

Week 1 的生成循环通过 `model(ids)` 取得词表分数。现在把这次调用的内部过程写进
`minivllm/model/transformer.py` 的 `MiniTransformer.forward`：先嵌入，依次经过所有层，
最后用输出头算出 logits。

```python
def forward(self, input_ids, past_kv=None, use_cache=False):
    if use_cache and past_kv is None:
        past_kv = NaiveKVCache(self.config.num_layers)
    offset = past_kv.seq_len() if past_kv is not None else 0
    B, L = input_ids.shape
    positions = torch.arange(offset, offset + L, device=input_ids.device)
    x = self._embed(input_ids, positions)
    for block in self.blocks:
        x = block(x, past_kv=past_kv)
    logits = self._head(x)
    if use_cache:
        return logits, past_kv
    return logits
```

本周真正要关心的只有主干四行：

1. `positions = torch.arange(offset, offset + L)`：生成 `[0, 1, ..., L-1]`——
   每个词的位置编号（`offset` 本周恒为 0，它服务的是 Week 3 的缓存场景）；
2. `x = self._embed(...)`：`(B, L)` 的 id → `(B, L, E)` 的向量；
3. `x = block(x, past_kv=past_kv)`：调用当前层的 `forward`，再把输出作为下一层的输入，
   形状始终是 `(B, L, E)`；
4. `logits = self._head(x)`：`ln_f` + `lm_head`，得到 `(B, L, V)`。

`use_cache` / `past_kv` 相关的三行是 Week 3 的接口，本周照抄即可——
`generate_naive` 只会走 `use_cache=False` 的路。（注意：此时 `NaiveKVCache`
的方法还是 TODO，所以别自己去碰 `use_cache=True`，下周填了缓存再开。）

沿着形状检查每个阶段：

| 阶段 | 形状 | 说明 |
|---|---|---|
| 输入 `input_ids` | `(B, L)` | 词 id |
| 嵌入后 `x` | `(B, L, E)` | 词向量 + 位置向量 |
| 每层 block 输出 | `(B, L, E)` | 形状不变 |
| `logits` | `(B, L, V)` | 每个位置对词表的打分 |

## 4.5 验收：8 个测试全绿

```bash
.venv/bin/pytest tests/test_w2.py
```

8 个测试里，最后三个是整机验收，每一条都值得说说它验的是什么：

- `test_transformer_output_shape`：`(1, 3)` 进去，`(1, 3, vocab)` 出来——
  每个位置都有一份"下一个词"的打分；
- `test_transformer_deterministic`：在这个固定模型、相同输入和 CPU 测试环境中，
  两次前向用 `torch.equal` 检查结果相同。这个实验验证本实现的重复性；
  `model.eval()` 设置模块的推理行为，并不是让所有硬件、所有算子都逐位确定的通用开关；
- `test_transformer_causality`：**最有成就感的一条**。`[1, 2, 3, 4]` 和
  `[1, 2, 9, 9]` 前两个词相同、后两个不同，用 `torch.allclose(..., atol=1e-6)`
  检查前两个位置的 logits 在数值容差内一致。
  它为什么能通过？就是因为第 2 章那张因果掩码——前面的词根本"看不见"后面改了什么。
  你亲手焊死的因果性，测试在这里给你盖章。

还有一件很酷的事：回到第 2 章那张热力图——

![我们自己模型的真实注意力权重热力图](../../figures/out/w2_attention_heatmap.png)

它不是网上找来的示意图，是 `figures/gen_w2_transformer.py` 用 **reference 版的
MiniTransformer** 真跑了一次前向、把第 0 层 4 个头的注意力权重截获画出来的。
也就是说：**你这周写的东西，和你正在看的这张图，是同一套代码。**

## 4.6 它能"说话"吗？

能生成 id，但没有经过语言训练，输出通常没有连贯的语言意义。
别失望，这正是课程的分工：

- **Week 2（本周）**：结构正确。形状对、因果对、确定性对；
- **Week 6**：按 Qwen3 的配置实现兼容的模型结构，再加载它的真实权重。
  本周的 MiniTransformer 用来熟悉骨架，真实权重需要与其对应的层、维度和计算方式配套。

一个乐队不需要先有好歌才能排练——先把乐器调准。

> 📌 **对标 vLLM：** 真实 Qwen3 的整机在 `.venv` 里的 `vllm/model_executor/models/qwen3.py`：
> `Qwen3Model`（约 264 行，继承自 `qwen2.py` 的 `Qwen2Model`）装着
> `embed_tokens` + 一串 `Qwen3DecoderLayer` + 最后的 `norm`；
> `Qwen3ForCausalLM`（约 271 行）再补上 `lm_head`。和你的 `MiniTransformer`
> 逐件对照，一件不缺。

> ⚠️ **易踩坑：**
>
> - `input_ids` 必须是**整数张量**（LongTensor）——`nn.Embedding` 只认整数下标，
>   浮点会直接报错；
> - 序列长度不能超过 `max_seq_len`（默认 128），否则位置嵌入查表越界；
> - 别忘了测试用的是 `model.eval()` 模式，自己手动实验时也建议加上，
>   行为更符合"推理"的语义。

> 📌 **划重点：** MiniTransformer = 嵌入（词+位置）→ N × DecoderBlock →
> LayerNorm → lm_head → logits `(B, L, V)`。生成时只取最后一个位置的 logits
> 挑下一个词——这正是 Week 1 的 `generate_naive` 干的事，黑盒今天彻底打开了。

## 动手练习

1. 打开 `minivllm/model/transformer.py`，填出 `MiniTransformer.forward`
   （4.4 节，`use_cache` 三行照抄）。
2. 跑本周全部测试，收 8 个绿：

```bash
.venv/bin/pytest tests/test_w2.py
```

3. 仪式感一下：把你写的模型接回 Week 1 的生成循环，亲眼看它"一个词一个词蹦"：

```bash
.venv/bin/python -c "
import torch
from minivllm.model.transformer import MiniConfig, MiniTransformer
from minivllm.generate import generate_naive, count_params
torch.manual_seed(0)
model = MiniTransformer(MiniConfig(vocab_size=64, hidden_size=32, num_layers=2, num_heads=4, max_seq_len=64))
model.eval()
ids = torch.tensor([[1, 2, 3]])
out = generate_naive(model, ids, max_new_tokens=5)
print('参数量:', count_params(model))
print('生成结果:', out.tolist())
"
```

   输出是随机 id，正常的——Week 6 它就说人话了。

## 参考答案

`reference/model/transformer.py` 里的 `MiniTransformer.forward` 是标准答案。
**卡住 20 分钟再看**，重点对比 `positions` 和 `offset` 的处理。

<a id="parameter-count"></a>

## 可选阅读：124,160 个参数从哪里来

模型跑通以后，还可以从“它需要学习多少个数”的角度回看整机结构。
这一节沿着嵌入、DecoderBlock 和输出头数一遍参数；想继续学习推理引擎，也可以直接进入下一章。

参数是训练时要学习、运行模型时反复使用的那些数。例如一张 `128 × 64` 的权重表，
里面就有 `128 × 64 = 8,192` 个参数。默认 `MiniConfig` 的完整尺寸如下：

```python
MiniConfig(
    vocab_size=128,
    hidden_size=64,
    num_layers=2,
    num_heads=4,
    max_seq_len=128,
    mlp_ratio=4,
)
```

其中 `max_seq_len` 决定位置嵌入表有多少行，`mlp_ratio` 决定 MLP 的中间维度：
默认是隐藏维度的 4 倍，也就是 `64 × 4 = 256`。

### 从两张嵌入表开始

`tok_emb` 为词表里的 128 个 token 各准备一个 64 维向量，所以有
`128 × 64 = 8,192` 个参数。`pos_emb` 为 128 个位置各准备一个 64 维向量，
也是 `128 × 64 = 8,192` 个参数。两张表合计 `16,384` 个参数。

即使这次输入只用到几个 token，整张表也已经在创建模型时准备好了，要把所有行都算上。
查表后把词向量与位置向量相加，是使用这些参数的计算，加法本身没有需要学习的参数。

### 数清一层 DecoderBlock

每层都有自己的一套参数。先算清一层，再乘以层数，就能得到全部 DecoderBlock 的参数量。
一层包含两次 LayerNorm、一个多头注意力和一个 MLP。

注意力的 `q_proj`、`k_proj`、`v_proj`、`o_proj` 都是
`nn.Linear(64, 64, bias=False)`：每个投影有一张 `64 × 64` 的权重矩阵，
没有偏置，四张合计 `4 × 64 × 64 = 16,384` 个参数。
这里的 4 数的是 **Q、K、V、O 四个投影**。

而配置里的 `num_heads=4`，决定的是把投影后的 64 维拆成 `4 × 16`。
以 Q 为例，按头看相当于四份 `64 × 16` 的投影，合起来仍然是
`4 × 64 × 16 = 4,096` 个参数。拆头、合头只是重新组织这些特征的形状，
因此在这份实现里，保持 `hidden_size=64`、只改变能整除它的头数，参数量不变。

MLP 先把 64 维放大到 256 维，再缩回 64 维。
它的两个 `nn.Linear` 没有指定 `bias=False`，会使用默认的偏置：
**一个线性层除了“输入维数 × 输出维数”个权重，还要为每个输出维度准备一个偏置。**
于是 `fc1` 要加上 256 个偏置，`fc2` 要加上 64 个。

LayerNorm 对应上一章说的“学一个缩放和平移”：64 个维度各有一个缩放参数 γ，
再各有一个平移参数 β，所以每个 `nn.LayerNorm(64)` 有 `64 + 64 = 128` 个参数。
把一层的这些部件放在一起，就能算出它的大小：

| 一层 DecoderBlock 的部件 | 计算方式 | 参数量 |
|---|---|---:|
| 注意力的 Q、K、V、O 投影 | `4 × 64 × 64`，均无偏置 | 16,384 |
| MLP 的 `fc1`：64 → 256 | `64 × 256 + 256` | 16,640 |
| MLP 的 `fc2`：256 → 64 | `256 × 64 + 64` | 16,448 |
| 两个 LayerNorm：`ln1`、`ln2` | `2 × (64 + 64)` | 256 |
| **一层合计** | `16,384 + 16,640 + 16,448 + 256` | **49,728** |

GELU、softmax、因果掩码和残差加法都没有可学习参数，所以这一层已经数全了。
默认堆两层，DecoderBlock 部分就是 `2 × 49,728 = 99,456` 个参数。

### 接上输出部分，得到整机总量

最后的 `ln_f` 和层内的 LayerNorm 一样，有 `64 + 64 = 128` 个参数。
`lm_head` 是一个不带偏置的 `64 → 128` 线性层，权重在 PyTorch 中的形状是
`(128, 64)`，所以有 `128 × 64 = 8,192` 个参数。
词嵌入和输出头虽然权重形状相同，但这里分别创建、各自学习，所以各算一份。

沿着整机地图，把嵌入、两层 DecoderBlock 和输出部分加起来：

| 整机部件 | 计算方式 | 参数量 |
|---|---|---:|
| 词嵌入 `tok_emb` | `128 × 64` | 8,192 |
| 位置嵌入 `pos_emb` | `128 × 64` | 8,192 |
| 两层 DecoderBlock | `2 × 49,728` | 99,456 |
| 最后的 LayerNorm：`ln_f` | `64 + 64` | 128 |
| 输出头 `lm_head` | `128 × 64` | 8,192 |
| **整机合计** | `8,192 + 8,192 + 99,456 + 128 + 8,192` | **124,160** |

Week 1 的 `count_params` 做的正是同一件事：
`sum(p.numel() for p in model.parameters())`。`model.parameters()` 找出模型的参数张量，
`numel()` 数出每张表里有多少个数，再把它们加起来。可以用它核对手算结果：

```python
from minivllm.model.transformer import MiniConfig, MiniTransformer
from minivllm.generate import count_params

model = MiniTransformer(MiniConfig())
print(count_params(model))  # 124160
```

这些参数在创建模型时就已经准备好了，所以这段代码可以在填完 `forward` 之前运行。
换一段更长的输入，会增加中间计算结果的大小，但不会改变这 124,160 个参数。

---

👉 下一章：[第 5 章：这就是 vLLM 里的 model](./05-这就是vLLM里的model.md)
