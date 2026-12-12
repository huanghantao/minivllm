# Week 4 本周导读：分页——向操作系统借智慧

Week 3 的 KV cache 避免了历史 K/V 的重复计算，但 `NaiveKVCache` 每步仍用 `torch.cat` 重新分配并复制缓存。本周要让多个请求共享一份固定容量的缓存池，独立增长和结束，并复用释放出的容量。

核心机制是固定块分配与块表寻址：请求取得当前所需的块，用块表将逻辑 token 位置映射到池内槽位；增长时追加块，结束时归还块，已有 K/V 不因扩容而迁移。随后将这些操作接到模型的 `prefill`／`decode_batch` 接口，为 Week 5 的调度器准备资源管理能力。

正文围绕分配规则、寻址和读取成本展开。操作系统分页、CUDA 分配语义以及 VMM／vAttention 的比较放在第 1 章章末选读，可在完成基础练习后再读。

## 本周章节

| 章节 | 一句话内容 |
|---|---|
| [第 1 章：内存碎片——连续分配与分页管理](./01-内存碎片-连续分配与分页管理.md) | 共享块池、尾块浪费与块表寻址；章末选读讨论操作系统分页及替代方案 |
| [第 2 章：BlockPool 与 BlockTable——页表本尊](./02-BlockPool与BlockTable-页表本尊.md) | 用同一组请求贯穿共享状态、块分配、槽位追加、有序寻址与回收，配三张全局图 |
| [第 3 章：PagedKVCache——写进去，读回来](./03-PagedKVCache-写进去读回来.md) | 跟着 A、B 做一轮 decode，写入两行新 K/V，读回八行历史，再看补零如何影响注意力 |
| [第 4 章：模型的分页接口——prefill 与 decode_batch](./04-模型的分页接口-prefill与decode_batch.md) | MiniTransformer 长出引擎接口，一批长短不一的请求一起走 |
| [第 5 章：铁证——分页和不分页一字不差](./05-铁证-分页和不分页一字不差.md) | 对拍实验：换存储方式，生成的词一个都不许变 |
| [第 6 章：PagedAttention 到底省了什么](./06-PagedAttention到底省了什么.md) | 内存利用率如何变成吞吐量；我们和真实 vLLM kernel 的差别 |

## 学完你会得到什么

1. 解释共享块池如何分配、增长和回收容量，计算块数与尾块浪费；
2. 亲手写出 `BlockPool`、`BlockTable`、`PagedKVCache`，明确各自管理的元数据与张量；
3. 让 MiniTransformer 学会 `prefill` / `decode_batch` 两个引擎接口，一批请求共享一个仓库；
4. 用对拍测试验证：**分页路径在测试输入上生成与 Week 3 相同的 token**；
5. 为 Week 5 的 continuous batching 准备分配、追加和回收接口，区分缓存机制与调度策略。

## 本周要填的战场文件

| 文件 | 要实现的函数 |
|---|---|
| `minivllm/cache/block_pool.py` | `BlockPool.allocate` / `BlockPool.free` |
| `minivllm/cache/block_table.py` | `BlockTable.append_slot` / `BlockTable.physical_slots` |
| `minivllm/cache/paged_cache.py` | `PagedKVCache.write` / `PagedKVCache.gather` |
| `minivllm/model/transformer.py` | `prefill` / `decode_batch`（模型、层、注意力三层的同名方法） |

## 常用命令速查

```bash
# 打自己的实现（战场，没填完时是红的）
.venv/bin/pytest tests/test_w4.py

# 只跑某一部分
.venv/bin/pytest tests/test_w4.py -k "pool or block_table"   # 第 2 章
.venv/bin/pytest tests/test_w4.py -k "paged_cache or gather_padded"  # 第 3 章
.venv/bin/pytest tests/test_w4.py -k paged_equals_naive      # 第 4、5 章

# 偷看终点：参考答案应该全绿
IMPL=reference .venv/bin/pytest tests/test_w4.py

# 把教程构建成书
make book
```

> 📌 **划重点：** Week 3 保留历史计算结果，Week 4 管理这些结果的存储位置与生命周期，Week 5 决定每一步执行哪些请求。
