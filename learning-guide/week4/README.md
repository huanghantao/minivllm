# Week 4 本周导读：分页——向操作系统借智慧

Week 3 的 KV cache 避免了历史 K/V 的重复计算，但 `NaiveKVCache` 每步仍用 `torch.cat` 重新分配并复制缓存。面对长度不同、持续增长、随时结束的多个请求，还需要解决容量分配与复用。本周讨论如何让请求共享一个固定容量的 KV cache 池。

核心机制是**分页（paging）**：以固定大小的块分配 KV cache，用块表将请求的逻辑 token 位置映射到池内槽位。请求增长时追加块，结束时归还块，已有 K/V 不因扩容而迁移。这是理解 PagedAttention 存储管理的基础，也为 Week 5 的 continuous batching 提供可复用的缓存接口。

本周沿用前面已经学过的张量、内存开销与 prefill/decode。重点是分配策略、寻址和实现成本：固定块池仍有尾块浪费，教学版的 gather 仍会复制历史 K/V，调度器也可能继续预留未来容量。

## 本周章节

| 章节 | 一句话内容 |
|---|---|
| [第 1 章：内存碎片——连续分配与分页管理](./01-内存碎片-连续分配与分页管理.md) | 扩容与分配策略；外部碎片、容量预留、尾块浪费和块表寻址 |
| [第 2 章：BlockPool 与 BlockTable——页表本尊](./02-BlockPool与BlockTable-页表本尊.md) | 实现空闲块分配/回收和逻辑位置到物理槽位的映射 |
| [第 3 章：PagedKVCache——写进去，读回来](./03-PagedKVCache-写进去读回来.md) | 共享分页缓存：`write` 按槽位写、`gather` 按指定顺序复制读取 |
| [第 4 章：模型的分页接口——prefill 与 decode_batch](./04-模型的分页接口-prefill与decode_batch.md) | MiniTransformer 长出引擎接口，一批长短不一的请求一起走 |
| [第 5 章：铁证——分页和不分页一字不差](./05-铁证-分页和不分页一字不差.md) | 对拍实验：换存储方式，生成的词一个都不许变 |
| [第 6 章：PagedAttention 到底省了什么](./06-PagedAttention到底省了什么.md) | 内存利用率如何变成吞吐量；我们和真实 vLLM kernel 的差别 |

## 学完你会得到什么

1. 区分扩容拷贝、外部碎片与容量预留，计算分页后的块数和尾块浪费；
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
.venv/bin/pytest tests/test_w4.py -k paged                   # 第 3 章
.venv/bin/pytest tests/test_w4.py -k paged_equals_naive      # 第 4、5 章

# 偷看终点：参考答案应该全绿
IMPL=reference .venv/bin/pytest tests/test_w4.py

# 把教程构建成书
make book
```

> 📌 **划重点：** Week 3 保留历史计算结果，Week 4 管理这些结果的存储位置与生命周期，Week 5 决定每一步执行哪些请求。
