# 第 5 章：这就是 vLLM 里的 model

> 本章你将：
> 1. 把 MiniTransformer 和真实 vLLM 的 `qwen3.py` 逐件对照，认出共同的模型骨架；
> 2. 理解相同的模型语义怎样通过缓存、调度和底层算子更高效地执行；
> 3. 看清 MiniTransformer 现在"慢在哪"——这就是 Week 3 要解决的重复计算问题。

---

## 5.1 打开真实 vLLM 的模型目录

真实 vLLM（v0.27.1，就装在你的 `.venv` 里）中，所有模型的实现都住在一个目录：

```
vllm/model_executor/models/     ← 每个模型一个文件：qwen3.py、llama.py、gpt2.py……
```

打开 `qwen3.py`，按下面四组零件对照；有的类在这里定义，有的从其他模型文件复用：

| 你写的（minivllm） | 真实 vLLM（`qwen3.py`） | 干什么 |
|---|---|---|
| `MultiHeadAttention` | `Qwen3Attention`（约 65 行） | 注意力 |
| `MLP` | `Qwen3MLP`（从 `qwen2.py` 复用） | 前馈网络 |
| `DecoderBlock` | `Qwen3DecoderLayer`（约 173 行） | 一层 |
| `MiniTransformer` | `Qwen3Model` + `Qwen3ForCausalLM`（约 264、271 行） | 整机 |

点进 `Qwen3Attention` 看一眼，老朋友都在：

```python
self.qkv_proj = QKVParallelLinear(...)          # 打包 Q/K/V 投影，输出宽度还取决于各自的头数
self.o_proj = RowParallelLinear(..., bias=False)  # 和我们的 o_proj 一样，连 bias=False 都一样
self.scaling = self.head_dim**-0.5               # 我们的 1/sqrt(d)
```

再看 `Qwen3DecoderLayer` 的 forward 骨架：`input_layernorm` → `self_attn` → 残差 →
`post_attention_layernorm` → `mlp` → 残差——和你写的 `DecoderBlock.forward`
是同一个节奏。

**你已经能从真实模型文件里，认出嵌入、注意力、MLP、残差和输出头的共同骨架。**
具体模型还会有不同的归一化、位置编码和头配置，下一节把这些差别列出来。

## 5.2 差别在哪？一张升级清单

这里要分清两种变化：一种是在模型运行时加入缓存与调度；另一种是从本周的教学模型，
走向结构与权重都匹配 Qwen3 的模型实现。它们会在后面的课程分别完成。

| 差别 | 我们（Week 2） | 真实 vLLM | 课程哪里讲 |
|---|---|---|---|
| KV cache | 没有，每步重算整段 | 首次处理提示词，后续解码只新处理一个 token | **Week 3** |
| K/V 存哪 | 不存 | 分页块（PagedAttention） | **Week 4** |
| 批量请求 | 模型前向支持等长的 B 句话，Week 1 的生成循环只处理一句 | 引擎调度多个请求，continuous batching | **Week 5** |
| 归一化 | LayerNorm | RMSNorm | **Week 6** |
| MLP | Linear → GELU → Linear | 使用 SwiGLU 的门控 MLP | **Week 6** |
| 位置编码 | 查表位置嵌入 | RoPE（旋转位置编码） | **Week 6** |
| 注意力头 | 每个头一份 K/V | GQA：多个 Q 头共享 K/V | **Week 6** |
| Q/K 处理 | 投影、拆头后直接打分 | 按头做 Q/K 归一化，再加入 RoPE | **Week 6** |
| 权重 | 随机初始化 | 加载 Qwen3-0.6B 真实权重 | **Week 6** |
| 线性层 | `nn.Linear` | `QKVParallelLinear` 等（多卡切分） | 超出本课范围 |
| 打分/softmax | 朴素 PyTorch | 高度优化的底层 kernel | 超出本课范围 |

缓存、分页和调度会逐步接到当前模型上；到 Week 6，再按真实 Qwen3 的配置实现相应的模型层，
并加载配套权重。多卡切分和专用底层 kernel 超出本课的手写范围，但阅读真实引擎时仍要认出它们。

## 5.3 相同的模型语义，怎样跑得更快

比较 HF 和 vLLM 怎样运行**同一个 Qwen3**时，目标是执行同一套模型计算，而不靠重新训练
一份参数来提速。执行方式却有很大的优化空间：

1. **别重复算**：KV cache（Week 3）；
2. **内存别浪费**：分页管理（Week 4）；
3. **别让 GPU 闲着**：continuous batching（Week 5）；
4. **高效执行算子**：融合操作、优化内存访问、使用适合硬件的 kernel。它们也发生在模型内部，
   但本课程用 PyTorch 调用现成算子，不手写这些 kernel。

采样器、流式输出和对外接口则把这些计算组织成可以使用的引擎，Week 6、7 会逐步接好。
公式相同，不等于执行时间相同：例如注意力公式保持不变，底层实现仍能通过减少数据搬运来提速。
不同精度和算子还可能带来浮点差异，正确性要用约定的数值容差和生成测试验证。

本周的 MiniTransformer 与 Qwen3 还不是同一套具体模型，权重和结构都有差别。
我们先借小模型掌握共通的数据流，再用它研究缓存和调度；Week 6 实现与真实权重兼容的 Qwen3 后，
才会对照 HF 检查同一模型的 logits 与续写结果。

## 5.4 预告 Week 3：你的模型现在慢在哪？

最后，带着一个问题结束本周。回到 Week 1 的 `generate_naive`：每生成一个新词，
它都把**整段话**（提示词 + 已生成的所有词）重新丢给 `model(ids)` 算一遍。

假设提示词有 4 个 token。为了预测**第 20 个新 token**，这一轮的输入已经包含提示词和
前 19 个生成结果，一共 `4 + 19 = 23` 个 token：

- 前 22 个位置在上一轮都处理过；
- 最新的位置装着**第 19 个生成结果**，它是这一轮第一次送进模型的 token；
- 模型根据这个最新位置的 logits，才选出第 20 个生成结果。

注意“这轮处理哪个 token”和“这轮生成第几个 token”的区别。第 20 个新 token 在本轮前向结束后
才出现，不会先作为自己的输入。一般地，提示词长 p，预测第 t 个新 token 时输入长 `p+t-1`。

在固定权重、位置编号和推理模式下，因果掩码保证旧位置不受右侧新增 token 影响，
所以旧位置的中间结果在数学上不变。naive 仍然重做了这些位置的投影、注意力、MLP 等计算。
下一章会分别统计 token 处理次数和注意力分数，区分单步开销与全程累计，而不把实际耗时
笼统说成某一个次数的增长。

要让新位置直接读取历史，我们需要保留的是**每一层旧 token 的 K 和 V**。
保存它们后，旧位置就不必重新经过整台模型，最新位置可以直接用自己的 Q 查询已有 K/V。
**存什么、怎么存、怎么取，就是 Week 3 的 KV cache。**
你在第 2 章埋的伏笔（`kv_len > q_len` 的掩码）和第 3 章留的接口（`past_kv`），
下周全部点亮。

> 📌 **对标 vLLM：** 本周对照的完整模块映射表在仓库的
> `material/vllm-源码对照.md`，Week 8 会按它逐个带读真实源码。
> 现在只需要建立信心：那个目录里的代码，你已经认识骨架了。

> 📌 **划重点：** MiniTransformer 帮你认识了真实模型的共同骨架。接下来先用 KV cache
> 消除每次前向中对旧位置的重复计算，再加入分页、调度和采样；底层算子的高效实现也是实际引擎速度的来源。

## 动手练习

本章没有代码填空，练习是"去真实世界里认亲"：

1. 打开 `.venv` 里的 `vllm/model_executor/models/qwen3.py`，
   找到 `Qwen3Attention`、`Qwen3DecoderLayer`、`Qwen3ForCausalLM` 三个类，
   在你自己的 `minivllm/model/transformer.py` 里指出各自对应的类；
   在 `Qwen3Attention` 里找到 `self.scaling`，说出它对应你写的哪一行。
2. 再跑一遍本周全部测试，确认终点是绿的：

```bash
.venv/bin/pytest tests/test_w2.py
```

3. 思考题：提示词长 4，准备预测第 100 个新 token 时，输入序列有多少个 token？
   最新输入的是第几个生成结果？如果之前各层的 K/V 已经缓存，本轮有几个位置需要首次计算 K/V？

## 参考答案

本章没有代码填空。对照阅读的标准路径在 `material/vllm-源码对照.md`——
先看模块对照表即可，详细带读留给 Week 8。**卡住 20 分钟再看**的原则不变：
思考题先自己想，再想不通就翻下周的章节。

---

👉 下周见：Week 3《KV cache——别重复算已经算过的》，从
[浪费在哪——每步重算整段话](../week3/01-浪费在哪-每步重算整段话.md)开始。
