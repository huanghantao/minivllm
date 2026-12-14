# 课程大纲与写作说明书（给教程子 agent 的作业手册）

> 本文档是《minivllm：从零手写 LLM 推理引擎》的**总纲**。每周由一个独立的子 agent 负责撰写，
> 请严格遵守本文档的约定，保证 8 周风格一致、章节之间严丝合缝。

---

## 0. 一句话课程定位

参考真实 vLLM 源码（pip 安装 `vllm==0.27.1`，源码就在 `.venv` 的 site-packages 里），用 PyTorch 从零手写一个
**能加载 Qwen3-0.6B 真实权重、带分页 KV cache 和 continuous batching 的迷你推理引擎**，
全程在 macOS（Apple Silicon，MPS）上可跑。

## 1. 读者画像（写作前必读，是真人实测的）

- **Python：比较熟。** 类、模块、pip 都会。numpy 见过一点。
- **PyTorch：基本没用过。** Week 1 第 2 章专门热身（tensor 创建、索引、矩阵乘、device）。
  第 3 章“张量形状——从算法到代码”
  （`03-张量形状-从算法到代码.md`），用静态图与逐步动画建立语义、轴、接口之间的关系。
  之后每个新 torch 操作出现时，交代输入与输出的轴含义、变化原因和接收方要求，
  不能只翻译 API 名称（view/transpose/permute/softmax/argmax/cat…）。
- **Transformer：比较模糊。** 大概知道"注意力"，公式记不清。Week 2 从零重建，
  不许假设读者记得 Q/K/V。
- **LLM 推理：没概念。** Week 1 必须从"下一个词预测"讲起，prefill/decode 这些词第一次出现
  都要给定义。
- **内存：理解基本概念。** 读者理解连续存储、空间开销和分配/释放。Week 4 直接从
  KV cache 的扩容切入，重点讲共享块池、增长与回收、块表寻址及其成本；操作系统分页、
  设备分配语义和 GPU VMM 的比较作为章末选读，不作为实现主线的先修内容；
  不要求学过完整的操作系统课程，但不再用生活故事重讲内存基础。
- **数学：弱。** 向量/矩阵乘法用到时一句话带复习（"对应相乘再相加"）；不出现任何证明；
  softmax 第一次出现时给公式 + 直觉。
- **学习动机：读懂 vLLM 源码 + 亲手写出能跑真实模型的推理引擎。**
  每周都要有"这和真实 vLLM 的对应关系"（📌 对标 vLLM 盒子）。
- **每周投入 7 小时以上**，每章可以写长、配练习。

### 结业目标（第 8 周大结业围绕它们设计）

1. 能手写加载 Qwen3-0.6B 真实权重的推理引擎（分页 KV cache + continuous batching +
   采样 + 流式输出），并说出每个模块在解决什么问题；
2. 能打开真实 vllm v1 的 `scheduler.py` / `block_pool.py` / `llm_engine.py` 不慌，
   认得出每个核心概念；
3. 讲得清 PagedAttention 和 continuous batching 各自解决了什么浪费。

## 2. 仓库布局（写章节时引用的路径）

```
minivllm/
├── learning-guide/weekN/   ← 你写的东西在这里（教程正文）
├── minivllm/               ← 读者的战场：函数体 raise NotImplementedError("TODO")，读者自己填
├── reference/              ← 参考答案：完整实现（已定稿、已通过全部测试）
├── tests/                  ← 测试（已定稿：58 个快测 + 4 个慢测，reference 全绿）
├── figures/gen_*.py        ← 生图脚本（已定稿，图片已生成在 figures/out/）
├── figures/out/*.png       ← 教程里引用的图片
├── figures/data/bench.json ← 实测性能数据（写作时引用这些真实数字）
├── scripts/                ← 基准实测脚本（已定稿）
└── material/vllm-源码对照.md ← Week 8 的阅读材料
```

**代码与测试已经全部定稿并验证通过，子 agent 只写教程，不要改代码、测试、图片脚本。**
如果发现代码确有 bug，在交付说明里报告，不要自行修改。

### 测试机制（写"动手练习"时必须引用对）

- 测试用 IMPL 环境变量选择打哪个包：默认打 `minivllm`（读者的战场），
  `IMPL=reference` 打参考答案。
- 读者第一周跑 `IMPL=reference .venv/bin/pytest tests` 看全绿（见证终点），
  再跑 `.venv/bin/pytest tests` 看红（战场现状）。
- 每周的练习收尾命令：`.venv/bin/pytest tests/test_wN.py`（本周文件变绿）。
- 慢测试（要加载真实 Qwen3-0.6B 权重）：`pytest tests -m slow`，
  权重已在本地 HF 缓存（离线可用 `HF_HUB_OFFLINE=1`）。

## 3. 写作风格（统一要求）

1. **口语化、说人话。** 像一位耐心的朋友在讲解。允许"你可能会想…""慢着！"这类对话感。
2. **从具体问题或现有实现切入，再给出机制、图形/数值例子、代码和验证。**
   类比只在确实帮助理解新概念时简短使用，不作为每章固定前置步骤，也不替代技术解释。
   读者的知识起点随课程推进：已学过的张量操作、softmax、logits、KV cache、请求状态等，
   后续章节直接引用；只有新增用法或边界条件需要展开。避免在后半程重新解释 Python 基础，
   或继续用吃饭、叫号、储物柜等叙事代替数据流、状态迁移和资源约束。
   讨论连续分配和分页时，正文说明必要的比较对象和分配层次；操作系统分页、设备接口细节
   与替代方案放入章末选读。常规练习与后续实现应能在跳过选读的情况下独立完成。
3. **多用表格**总结对比、多用编号步骤。
4. **固定盒子**：
   - `> 📌 对标 vLLM：`——本节内容在真实 vLLM 源码里的对应（给出具体文件路径）；
   - `> 💡 你可能会问：`——预判读者困惑并解答；
   - `> ⚠️ 易踩坑：`——常见错误；
   - `> 📌 划重点：`——一句话总结本节。
5. **不许要求读者证明任何东西。** 只建立直觉。
6. **数学公式用 LaTeX**（mdBook 通过 `theme/head.hbs` 加载 jsdelivr 的 MathJax 3）：行内 `$...$`、独立行 `$$...$$`；
   **公式内换行必须写 `\\\\`（四个反斜杠）**——mdBook 的 Markdown 渲染会吃掉一层反斜杠。
   **代码块与行内代码中的内容绝不放 `$`。**
7. **每章开头**放一行 `> 本章你将：` 的导读，列出 3-5 个收获。
8. **每章结尾固定小节**：
   - `## 动手练习`：1-3 个练习（填 `minivllm/xxx.py` 里的函数 + 跑测试命令）；
   - `## 参考答案`：一句话指向 `reference/` 同名文件，提示"卡住 20 分钟再看"。
9. **代码引用必须真实**：所有函数签名、行为以 `reference/` 为准（见第 6 节 API 速查）。
   教程里出现的每一段代码都必须能在仓库里跑通，不许凭印象写 API。

## 4. 图片政策（硬性要求）

- **凡涉及精确坐标、几何位置的图，一律用仓库里已生成的 PNG**，**禁止 ASCII 图**。
- 图片引用方式（章节在 `learning-guide/weekN/` 下）：
  `![配图说明](../../figures/out/w4_kv_addressing.png)`
- 现有图片清单（`figures/out/`）：

| 文件 | 内容 | 归属周 |
|---|---|---|
| w1_autoregressive.png | 自回归流程：新词接回输入 | W1 |
| w1_generate_naive_one_round.png | generate_naive 单轮张量与形状变化 | W1 |
| w1_generate_naive_loop.png | generate_naive 循环与两条退出路径 | W1 |
| w1_shape_contract.png | 标量、一维、二维与批次/位置轴的接口约定 | W1 |
| w1_shape_index.png | 整数索引、切片保轴与 unsqueeze 恢复轴 | W1 |
| w1_shape_rearrange.png | reshape 与 permute 的元素对应关系 | W1 |
| w1_shape_broadcast.png | 广播的右对齐规则与每条序列一个偏移 | W1 |
| w1_benchmark.png | 实测：naive 39 vs vLLM 146 tok/s | W1 |
| w2_transformer_map.png | MiniTransformer 结构图 | W2 |
| w2_attention_heatmap.png | 真实注意力权重热力图（因果掩码） | W2 |
| w2_attention_one_query.png | 注意力手算例子的完整代码数据流 | W2 |
| w2_attention_shape_flow.png | 注意力四维张量与两次矩阵乘的形状变化 | W2 |
| w2_hidden_to_logits_bridge.png | input_ids → Attention 隐藏向量 → lm_head → logits → 新 token 的完整桥接 | W2 |
| w2_training_vs_generation.png | 同一位置 logits 在 generate 与整句训练 forward 中的输入差异 | W2 |
| w2_causal_parallel_leak.png | 整段并行计算时未来 token 如何造成答案泄漏 | W2 |
| w2_causal_mask_build.png | i/j 下标通过广播生成下三角 Boolean mask | W2 |
| w2_causal_mask_pipeline.png | 2×2 分数经 -∞ 与 softmax 变为零权重的完整链条 | W2 |
| w2_causal_cache_offset.png | KV cache 下长方形 mask 与 offset 的绝对位置换算 | W2 |
| w3_recompute_waste.png | naive 每步重算整段的浪费 | W3 |
| w3_speedup.png | 实测：KV cache 快 3.0 倍 | W3 |
| w3_memory_bill.png | KV cache 内存账（Qwen3-0.6B） | W3 |
| w4_kv_memory_models.png | 章末选读：同一组请求在 CPU 按需映射、普通 GPU 预分配与共享块池中的容量关系 | W4 |
| w4_kv_addressing.png | 完整逻辑序列、块表与八个物理块的全局映射；在原布局上标注 logical_block、block_id、offset、slot，并高亮 i=5 到槽位29 | W4 |
| w4_block_objects.png | A/B 的块表引用同一 BlockPool；明确列表下标、物理块号、请求内位置与池内槽位，尾块用所属块的同色斜纹表示 | W4 |
| w4_block_addressing.png | 同一组 A/B 请求中，A 的逻辑块通过 [0, 2] 映射到完整四块池；高亮 i=5、logical_block=1、block_id=2、offset=1、slot=9 | W4 |
| w4_block_lifecycle.png | 同一组请求从 A 长度4到5到6再释放；每一步展示队列、块表和全池槽位，直接画出新占用的槽位8、9及归还后的块 | W4 |
| w4_paged_cache_io.png | 第 0 层按 [9, 5] 写入 A、B 两行 K/V，展示全部 16 个槽位和两个请求按逻辑顺序读回的结果 | W4 |
| w4_paged_cache_view.png | 对照块 2 的偏移 1 和展平后的槽位 9，展开它们共同指向的 4 个头、每头 8 个分量的 K | W4 |
| w4_paged_cache_batch.png | 按列对齐两个请求的槽位来源、K、V 和 mask，区分池内槽位与批量输出的补齐位置 | W4 |
| w4_model_batch.png | 跟踪批量输入 [52, 43]、逻辑位置 [5, 1]、写入槽位 [9, 5]、两份历史与贪心输出 [57, 38] | W4 |
| w4_generation_test.png | 一次 prefill 和五次 decode 的缓存状态，逐行对照连续缓存和分页缓存选出的 token ID | W4 |
| w4_kv_budget.png | 同一份 16 槽预算，比较独立预分配与按块分配，展示 A 释放后 C 复用不连续的块 | W4 |
| w5_gantt.png | 静态批处理 vs continuous batching 甘特图 | W5 |
| w5_throughput.png | 实测：批处理吞吐 19.6→62.3 tok/s | W5 |
| w6_temperature.png | 三种温度的概率分布对比 | W6 |
| w6_top_p.png | top-p 截断示意 | W6 |
| w7_engine_arch.png | 引擎架构图 | W7 |
| w8_module_map.png | minivllm ↔ vLLM v1 模块对照 | W8 |
| w8_benchmark.png | 结业实测：minivllm vs vLLM | W8 |

- **每张图必须至少被一章引用一次**（按上表归属周引用即可）。
- 允许 ASCII 的唯一场景：**与坐标无关的纯文本示意**（如目录树、代码注释、队列状态）。
- 若某章确实需要新图：可以**新增** `figures/gen_wXdY_*.py` 脚本（模仿现有脚本：
  `sys.path.insert` 开头、用 `figures._common` 的助手、中文字体已配置），
  运行生成 PNG 后引用；**生图脚本必须保留在仓库里**，新脚本务必实际运行成功再交付。

### 交互演示政策

- 交互 HTML 只做“可反复操作的第二层解释”，**不能承载正文唯一的信息**；关闭 JavaScript、
  打印成 PDF 或只看仓库 Markdown 时，静态 PNG 与文字必须已经足够完成学习目标。
- 交互文件放在对应章节的 `learning-guide/weekN/interactive/` 下，使用自包含 HTML/CSS/JS，
  不依赖外部服务；正文用同源 `<iframe sandbox="allow-scripts">` 嵌入，并同时给出单独打开链接。
  Week 1 第 3 章的 `tensor-shape-lab.html` 和 Week 2 第 3 章的 `multihead-lab.html`
  仅提供独立页面链接，不在正文嵌入；正文保留同一组数字的静态图、计算表与文字说明。
- 每个交互只解决一个认知冲突，采用 3-5 个顺序步骤；按钮必须可键盘操作，动态结论使用
  `aria-live`，移动端 320px 宽不能溢出。
- 图、正文与交互必须使用同一组例子和同一套术语。交互是“让读者亲手验证正文结论”，
  不是再开一条叙事支线。

## 5. 章节文件命名（必须与 SUMMARY.md 完全一致）

`SUMMARY.md` 已经定死了每章的文件名（含中文），**一个字都不能差**。
每周要写的文件清单见第 7 节。

## 6. 代码 API 速查（写作时以这里为准，不许凭印象编 API）

> 完整实现见 `reference/`。这里只列读者要填/要用的公开接口。

### tensor_ops.py（W1）
`make_tensor(data, dtype)` / `zeros(shape)` / `ones(shape)` / `select_row(t,i)` /
`select_column(t,j)` / `row_sums(t)` / `column_means(t)` / `matmul(a,b)` /
`to_device(t, device)` / `last_token_logits(logits)`（取 `(1,L,V)` 最后位置 → `(V,)`）/
`best_device()`（已给出）

### generate.py（W1/W3）
`generate_naive(model, input_ids, max_new_tokens, eos_token_id=None)` —— 每步整段重算；
`generate_with_cache(model, input_ids, max_new_tokens, eos_token_id=None)` —— prefill+decode（W3）；
`count_params(model)`（已给出）。input_ids 形状 `(1, L)`。

### model/attention.py（W2）
`make_causal_mask(q_len, kv_len=None)` → `(q_len, kv_len)` BoolTensor，True=允许看；
`scaled_dot_product_attention(q, k, v, mask=None)` → `(out, weights)`；
q 形状 `(B, H, q_len, D)`，k/v 形状 `(B, H, kv_len, D)`，
out 形状 `(B, H, q_len, D)`，weights 形状 `(B, H, q_len, kv_len)`。

### model/transformer.py（W2/W3/W4）
`MiniConfig(vocab_size=128, hidden_size=64, num_layers=2, num_heads=4, max_seq_len=128, mlp_ratio=4)`；
`MiniTransformer(config)`：
- `forward(input_ids)` → logits `(B, L, V)`（W2）
- `forward(input_ids, past_kv=None, use_cache=True)` → `(logits, past_kv)`（W3）
- `prefill(input_ids(L,), kv_cache, slot_mapping, block_table)` → 最后位置 logits `(V,)`（W4）
- `decode_batch(token_ids(B,), positions(B,), kv_cache, slot_mapping, block_tables)` → `(B, V)`（W4/5）

### cache/kv_cache.py（W3）
`NaiveKVCache(num_layers)`：`append_and_get(layer_idx, k, v)` / `seq_len(layer_idx=0)` / `reset()`；
`kv_cache_memory_bytes(num_layers, num_heads, head_dim, seq_len, dtype_bytes=2)`。

### cache/block_pool.py + block_table.py + paged_cache.py（W4）
`BlockPool(num_blocks, block_size)`：`allocate()` / `free(bid)` / `num_free_blocks()`（已给出）/
`can_fit(n)`（已给出）；`OutOfBlocksError`。
`BlockTable(pool)`：`append_slot()` → 物理槽位号 / `physical_slots()` / `needed_blocks(n)`（已给出）/
`free()`（已给出）；属性 `block_ids`、`num_tokens`。
物理槽位 = 块号 × 块大小 + 块内偏移。
`PagedKVCache(num_layers, num_heads, head_dim, num_blocks, block_size, device, dtype)`：
`write(layer_idx, slot_mapping, k, v)`（k/v 形状 `(n, H, D)`）/
`gather(layer_idx, slots)` → `(L, H, D)` / `gather_padded(layer_idx, slot_lists)`（已给出）→
`(k, v, mask)`，k/v 形状 `(B, Lmax, H, D)`。

### scheduler/（W5）
`RequestStatus`（WAITING/RUNNING/FINISHED）；`Request(request_id, prompt_token_ids, sampling_params)`：
属性 `num_prompt_tokens/num_output_tokens/num_tokens`、`last_token_id()`、`is_finished()`、
`output_token_ids`、`block_table`、`finish_reason`。
`Scheduler(block_pool, max_num_seqs=8)`：`add_request(req)`（已给出）/ `has_unfinished()`（已给出）/
`schedule()` → SchedulerOutput（`.prefill` 新准入、`.decode` 在跑的）/
`update_after_step(sampled_tokens, eos_token_ids=())` → 本步结束的请求列表。
**保守准入**：块池要装得下"提示词+全部待生成"才放行（记账 `_reserved_blocks`）。
`continuous_batch_generate(model, prompts, max_new_tokens=16, num_blocks=64, block_size=4, max_num_seqs=8, eos_token_ids=())`
→ 与 prompts 同序的 `list[list[int]]`（贪心）。

### sampling/sampler.py（W6）
`SamplingParams(temperature=0.0, top_k=-1, top_p=1.0, max_new_tokens=16, stop_token_ids=(), seed=None)`
（temperature=0 即贪心）；
`greedy_sample(logits)` / `apply_temperature(logits, T)` / `top_k_filter(logits, k)` /
`top_p_filter(logits, p)` / `sample_token(logits, params=None, generator=None)`；
`Sampler()`：`sample_one(logits, request_id, params)`（已给出）/ `drop_request(rid)`（已给出）。

### model/qwen3.py（W6）
`Qwen3Config(dict)`；`RMSNorm(dim, eps)`；`RotaryEmbedding(head_dim, base)` → `(cos, sin)`；
`rotate_half(x)` / `apply_rotary_pos_emb(t, cos, sin)`；
`Qwen3Attention`（GQA：q 16 头、k/v 8 头、QK-Norm）；`Qwen3MLP`（SwiGLU）；
`Qwen3DecoderLayer`；`Qwen3ForCausalLM`：`forward(input_ids(1,L))` → `(1,L,V)`（朴素对拍用）、
`prefill/decode_batch`（引擎接口，同 MiniTransformer 签名）、
`from_pretrained(model_path, device, dtype)`（已给出）。
权重与 HF 完全同名，对拍测试见 `tests/test_w6_qwen3.py`。

### engine/（W7）
`LLMEngine(model, tokenizer, num_blocks=256, block_size=16, max_num_seqs=8, eos_token_id=None)`：
`add_request(prompt_token_ids, sampling_params)` → rid（已给出）/ `has_unfinished()`（已给出）/
`step()` → 本步完成的 rid 列表 / `generate(prompts_token_ids, sampling_params)` → `list[RequestOutput]` /
`stream(prompt_token_ids, sampling_params)` → 迭代器，逐片吐文本。
`RequestOutput`：`request_id / output_token_ids / text / finish_reason`。
`LLM(model_name="Qwen/Qwen3-0.6B", max_model_len=2048, device=None, dtype=None, num_blocks=None, block_size=16, max_num_seqs=8)`：
`generate(prompts, sampling_params)`（prompts 是字符串列表）/ `stream(prompt, sampling_params)`。

### bench/metrics.py（W8）
`BenchResult(num_prompts, num_output_tokens, total_time, ttft=None)`，
属性 `tokens_per_second`；`benchmark_throughput(generate_fn, prompts, sampling_params=None)`；
`measure_ttft(stream_fn)` → `(ttft秒, 完整文本)`；`format_report(result)`（已给出）。

### 实测数据（figures/data/bench.json，本机 Mac + Qwen3-0.6B 实测）

| 指标 | 数值 |
|---|---|
| naive_hf_tps（无 cache 整段重算） | 39.3 tok/s |
| cached_hf_tps（HF 带 cache） | 57.1 tok/s |
| minivllm_b1_tps（我们的引擎，单请求） | 19.6 tok/s |
| minivllm_b8_tps（我们的引擎，8 请求） | 62.3 tok/s |
| minivllm_ttft_ms | 62 ms |
| vllm_b1_tps（真实 vLLM，单请求） | 145.8 tok/s |
| vllm_b8_tps（真实 vLLM，8 请求） | 143.3 tok/s |

W3 小模型实测：KV cache 快 3.0 倍（4 层 hidden=256 模型，CPU）。

### 真实 vLLM 环境（第 1/8 章要用）

- **pip 安装进同一个 `.venv`，版本锁定 `vllm==0.27.1`**（不用 clone 源码仓库）：
  `.venv/bin/pip install "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.27.1/vllm-0.27.1%2Bcpu-cp312-cp312-macosx_11_0_arm64.whl" "vllm-metal @ https://github.com/vllm-project/vllm-metal/releases/download/v0.3.0.dev20260819070634/vllm_metal-0.3.0.dev20260819070634-cp312-cp312-macosx_11_0_arm64.whl"`
  （注意：PyPI 上的 vllm-metal 0.1.0 与 vLLM 0.27 不兼容，必须用 GitHub 上的 0.3.0.dev 构建）
- 源码就在 venv 里：`.venv/lib/python3.12/site-packages/vllm/`；
  教程引用真实源码时直接写包内相对路径（如 `vllm/v1/core/sched/scheduler.py`）。
- 本机是 macOS 14.1，预编译 Metal kernel 需要 macOS 15+，所以必须加环境变量
  `VLLM_METAL_USE_PAGED_ATTENTION=0`（退回 MLX 自带注意力）。
- vLLM 会 spawn 独立的 EngineCore 子进程，**必须从带 `if __name__ == "__main__":`
  守卫的 .py 脚本文件运行**，不能用 `python - <<EOF` 或 `python -c`。
- 模型走本地 HF 缓存：`HF_HUB_OFFLINE=1`。
- vLLM 内部用 TCPStore 做进程间协调，地址由"探测本机 IP"决定。本机若开着
  代理工具的 TUN 模式（Clash Verge 的 `utun4` / `198.18.0.1` fake-IP），
  探测会拿到那个虚拟地址，连接一发数据就被代理关掉，EngineCore 刷屏
  `Failed to recv, got 0 bytes` 并无限重试。**必须加 `VLLM_HOST_IP=127.0.0.1`。**

## 7. 每周任务分派

> 每周写一个目录 `learning-guide/weekN/`：`README.md`（本周导读）+ 下表所列章节。
> README.md 要求：本周定位、目录表（链接到各章）、"学完你会得到什么"、常用命令速查。
> 每章末尾的"动手练习"指向当周测试文件：`pytest tests/test_wN.py`（或 `-k` 具体用例）。

### Week 1：见证与上手——一个词一个词是怎么蹦出来的（⭐ 零基础可入）

| 文件 | 主题与要点 |
|---|---|
| 00-总览-vLLM为什么快.md | 从"打字机效果"聊起；推理引擎管什么；课程地图（8 周表）；怎么用本教程（战场/参考答案/测试三件套）；承诺"不用懂 CUDA、不用懂操作系统" |
| 01-环境搭建-装好工具先见证奇迹.md | python 版本检查（环境统一 3.12）、`.venv` + `pip install -r requirements.txt`；跑 `IMPL=reference pytest tests` 看全绿（见证终点）；跑 `pytest tests` 看红；pip 安装真实 vLLM（锁定 v0.27.1，macOS 用 GitHub release wheel + vllm-metal，注意 `VLLM_METAL_USE_PAGED_ATTENTION=0`、`VLLM_HOST_IP=127.0.0.1`、必须脚本文件运行）生成第一段话；源码约定框（源码在 venv 的 site-packages 里，定位命令）；图 w1_benchmark.png |
| 02-PyTorch热身-张量就是数表.md | tensor 创建/索引/矩阵乘/device（mps）；逐个实现 tensor_ops.py；跑 `pytest tests/test_w1.py -k "not generate"` |
| 03-张量形状-从算法到代码.md | 从算法语义与接收方接口推导形状；索引、补轴、拼接、换轴、广播；四张静态图与五组逐步动画；小张量实验与形状记录 |
| 04-自回归-一个词一个词蹦出来.md | 从模型打分与 `model(ids)` 引入前向计算，按一次前向、一轮生成、多轮循环、`no_grad` 的顺序展开；在独立小标题下首次引入隐藏向量，讲清 hidden 的含义、逐层与上下文更新、`hidden_size` 及与模型权重的区别；第 0–3 章使用具体的模型调用描述，不提前使用前向与隐藏向量术语；手写 generate_naive（先对 StubHFModel 跑通，再换真实 HF Qwen3）；图 w1_autoregressive.png；跑 `pytest tests/test_w1.py` |
| 05-推理引擎是干什么的.md | 训练 vs 推理；吞吐/延迟；vLLM 在生态里的位置；预告 Week 2 |

### Week 2：手写 mini Transformer——引擎的心脏（⭐⭐）

| 文件 | 主题与要点 |
|---|---|
| 01-注意力-每个词都回头看看.md | 一组小数字贯穿信息汇总、Q/K/V、点积缩放与 softmax；先二维代码再四维张量；最后必须补齐 Attention out → 隐藏向量 → lm_head → logits → generate 的概念桥；实现 scaled_dot_product_attention；图 w2_attention_one_query.png + w2_attention_shape_flow.png + w2_hidden_to_logits_bridge.png |
| 02-因果掩码-不许偷看未来.md | 先把 `model(prefix)` 的生成调用与 `model(full_sentence)` 的训练调用并排，讲清 shift labels 和“同一位置 logits”的差异，再解释无掩码如何经 V 与 lm_head 抄答案；之后实现 make_causal_mask、手算 2x2、讲 q_len≠kv_len；包含静态图与 causal-mask-lab.html 交互；跑 `pytest tests/test_w2.py -k "mask or sdpa"` |
| 03-多头与残差-把零件拼成一层.md | 多头=多双眼睛；_split_heads/_merge_heads（已给出，讲透形状）；同一组小矩阵贯穿拆头、各头 QK 转置与加权 V、合头和 o_proj，配套 multihead-lab.html 独立交互页面；LayerNorm/残差一句话直觉；MLP |
| 04-组装-MiniTransformer诞生.md | embedding（词→坐标）；堆叠 N 层；lm_head；跑 `pytest tests/test_w2.py`；图 w2_transformer_map.png + w2_attention_heatmap.png（我们自己模型的真实权重） |
| 05-这就是vLLM里的model.md | 对照 `vllm/model_executor/models/`；预告 Week 3 的重复计算问题 |

### Week 3：KV cache——别重复算已经算过的（⭐⭐）

| 文件 | 主题与要点 |
|---|---|
| 01-浪费在哪-每步重算整段话.md | 逐步数计算量；图 w3_recompute_waste.png |
| 02-KVcache-把中间结果存下来.md | K/V 是"每个词的档案"；NaiveKVCache.append_and_get；concat 的代价一句话带过 |
| 03-prefill与decode-一次吃饱与一口一口吃.md | generate_with_cache；两个阶段命名；forward(use_cache=True)；跑 `pytest tests/test_w3.py` |
| 04-实测加速与内存账.md | 图 w3_speedup.png（3.0 倍）；kv_cache_memory_bytes 手算 Qwen3-0.6B 每 token 112KB；图 w3_memory_bill.png |
| 05-KVcache是推理的头号内存.md | 内存=并发请求数的瓶颈；GQA 预告（W6）；PagedAttention 预告（W4） |

### Week 4：分页——向操作系统借智慧（⭐⭐⭐ 灵魂周之一）

| 文件 | 主题与要点 |
|---|---|
| 01-内存碎片-连续分配与分页管理.md | 正文按 cat 扩容→共享块池与尾块浪费→块表寻址→组件、准入与注意力接口展开；图 w4_kv_addressing.png；常规练习只依赖正文。练习与参考答案后设选读 A（操作系统分页与设备分配，图 w4_kv_memory_models.png）和选读 B（GPU VMM/vAttention 与 Mac 运行边界），支持直接跳到下一章 |
| 02-BlockPool与BlockTable-页表本尊.md | 以同一组 A/B 请求串起共享状态与三条约束→BlockPool 分配/回收→append_slot 跨块边界→physical_slots 有序寻址→needed_blocks 尾块预估与请求释放；图 w4_block_objects、w4_block_addressing、w4_block_lifecycle 从参考实现生成，均保留完整块池；区分槽位分配与 K/V 写入、单次失败与批量原子性、can_fit 与追加需求；跑 7 条池/块表测试 |
| 03-PagedKVCache-写进去读回来.md | 从 K[9] = 15 开始，按 [9, 5] 写入，按 A、B 的块表读回 6 行和 2 行。用 w4_paged_cache_io 和 w4_paged_cache_view 对照索引读写与 view 共享存储，再用 interactive/paged-mask.html 和 w4_paged_cache_batch 讲清补零、掩码与 gather_padded。跑 `pytest tests/test_w4.py -k "paged_cache or gather_padded"` |
| 04-模型的分页接口-prefill与decode_batch.md | 从 A、B 的模型调用讲清输入 ID、逻辑位置、写入槽位和掩码维度。实现三对方法，用 w4_model_batch 对照一轮输出，另做掩码广播实验 |
| 05-铁证-分页和不分页一字不差.md | 用 w4_generation_test 跟踪 test_paged_equals_naive 的六步预测。插入 B 暴露位置错误，将合批 logits 逐行与独立前向比较。跑 `pytest tests/test_w4.py` |
| 06-PagedAttention到底省了什么.md | 用 w4_kv_budget 和 interactive/kv-capacity.html 在 16 槽预算内比较块大小与回收。区分持久存储、gather 临时输出、按块读取和 Week 5 的保守准入 |

### Week 5：调度器——continuous batching（⭐⭐⭐ 灵魂周之二）

| 文件 | 主题与要点 |
|---|---|
| 01-静态批处理-陪跑的浪费.md | 甘特图讲故事；图 w5_gantt.png |
| 02-Request与两个队列-waiting与running.md | 请求状态机；finish_reason（length/stop） |
| 03-Scheduler-每步点名.md | schedule/update_after_step；保守准入与 `_reserved_blocks` 记账；跑 `pytest tests/test_w5.py -k scheduler` |
| 04-组装流水线-continuous_batch_generate.md | 全链路串一遍（读者实现这个函数）；跑 `pytest tests/test_w5.py` |
| 05-实测-批处理把吞吐抬高3倍.md | 图 w5_throughput.png（19.6→62.3）；为什么 b8 提升明显 |
| 06-真实vLLM调度器还多了什么.md | token budget、抢占、chunked prefill（各一段，指向 material/vllm-源码对照.md） |

### Week 6：采样与真实权重——让引擎说人话（⭐⭐）

| 文件 | 主题与要点 |
|---|---|
| 01-从logits到词-greedy与temperature.md | logits→softmax→概率；温度缩放；图 w6_temperature.png；跑 `pytest tests/test_w6_sampler.py -k "greedy or temperature"` |
| 02-topk与topp-给随机性画个圈.md | top_k_filter/top_p_filter 逐个实现；图 w6_top_p.png；跑 `-k "top"` |
| 03-Sampler-每个请求一套参数.md | SamplingParams；seed 复现；sample_token 流水线；跑 `pytest tests/test_w6_sampler.py` |
| 04-Qwen3的四处升级-RMSNorm与SwiGLU.md | 从 MiniTransformer 出发的四处升级（先讲这两处）；实现 RMSNorm/Qwen3MLP |
| 05-RoPE与GQA-位置编码与省内存.md | rotate_half/apply_rotary_pos_emb；GQA 的 repeat_interleave；QK-Norm 一句话 |
| 06-加载真实权重-和HuggingFace对拍.md | from_pretrained（已给出，讲流程）；实现 attention/层/模型三条路径；对拍测试逐行讲；跑 `pytest tests/test_w6_qwen3.py -m slow` |
| 07-模型文件里都装了什么.md | safetensors/config.json/tokenizer 三件套；tie_word_embeddings |

### Week 7：引擎化——从脚本到服务（⭐⭐）

| 文件 | 主题与要点 |
|---|---|
| 01-从函数到引擎-为什么要LLMEngine.md | W5 函数的局限（一次进一批）；长跑引擎的需求；图 w7_engine_arch.png |
| 02-step-引擎的心跳.md | step() 逐行讲（点名→prefill→decode→采样→登记）；实现 step |
| 03-generate与stream-两种用法.md | generate 循环；stream 的增量 decode（`text[len(sent):]`）；实现二者 |
| 04-LLM门面-一行起引擎.md | LLM 类（已给出 __init__，讲每一行）；实现 generate/stream 包装 |
| 05-实战-多人同时聊天.md | 用 LLM 批量+流式生成真实 Qwen3；跑 `pytest tests/test_w7.py`（含 slow） |
| 06-离vllmLLM还差什么.md | API server、AsyncLLM、多进程；一句话指向 vllm/entrypoints/ |

### Week 8：对标真实 vLLM——读懂源码（⭐⭐⭐ 结业周）

| 文件 | 主题与要点 |
|---|---|
| 01-模块对照-你已经认识它们了.md | 图 w8_module_map.png；material/vllm-源码对照.md 总览 |
| 02-带读vLLM调度器源码.md | 带读 vllm/v1/core/sched/scheduler.py 的 schedule() 前 100 行 + request.py + block_pool.py 的 get_new_blocks |
| 03-高级特性导览-prefixcaching与chunkedprefill.md | 各一节：解决什么、大概怎么做、在真实源码的哪里 |
| 04-性能测量-TTFT与吞吐.md | 实现 bench/metrics.py；两个指标的意义；跑 `pytest tests/test_w8.py` |
| 05-结业实测-我们追到了几成功力.md | 图 w8_benchmark.png；差距在哪（kernel、varlen、chunked prefill、前缀缓存） |
| 06-大结业-完整旅程回顾与下一步.md | 8 周地图回顾；下一步（投机采样、量化、多卡）；致谢 |

## 8. 交付要求（子 agent 写完一周后要自查）

1. 文件名与 SUMMARY.md 一字不差；每章有 `> 本章你将：` 导读、固定盒子、动手练习、参考答案；
2. 本周归属的图全部被引用（第 4 节的表）；不新增坐标类 ASCII 图；
3. 教程里出现的代码/API 与 reference/ 一致；引用真实 vLLM 时给出仓库内路径；
4. 引用实测数字时与 figures/data/bench.json 一致（不要编数字）；
5. 交付说明：列出写了哪些文件、引用了哪些图、自查发现的问题。
