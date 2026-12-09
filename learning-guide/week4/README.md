# Week 4 本周导读：分页——向操作系统借智慧

Week 3 的 KV cache 避免了历史 K/V 的重复计算，但 `NaiveKVCache` 每步仍用 `torch.cat` 重新分配并复制缓存。为请求提前准备足够大的连续区间可以避免扩容拷贝，问题在于这次准备只保留地址，还是已经分配了整个区间的存储。

本周先区分 CPU 按需映射、普通设备张量分配与 GPU 虚拟内存映射，再选择本课程要实现的路线：在普通张量接口之上建立共享 KV 池，以固定大小的块分配容量，用块表将逻辑 token 位置映射到池内槽位。请求增长时追加块，结束时归还块，已有 K/V 不因扩容而迁移。

这条路线对应 PagedAttention 的存储管理，并为 Week 5 的 continuous batching 提供接口。它与利用 GPU VMM 保持连续地址、按需增加存储映射的方案解决相近的容量问题。本课程会明确比较前提、尾块和读取成本；在 Mac 的 CPU／MPS 上实现这些接口，并不等于验证了它优于操作系统按需映射。

## 本周章节

| 章节 | 一句话内容 |
|---|---|
| [第 1 章：内存碎片——连续分配与分页管理](./01-内存碎片-连续分配与分页管理.md) | 地址预留与存储分配；共享块池与 VMM 两条路线；分配粒度和块表寻址 |
| [第 2 章：BlockPool 与 BlockTable——页表本尊](./02-BlockPool与BlockTable-页表本尊.md) | 实现空闲块分配/回收和逻辑位置到物理槽位的映射 |
| [第 3 章：PagedKVCache——写进去，读回来](./03-PagedKVCache-写进去读回来.md) | 共享分页缓存：`write` 按槽位写、`gather` 按指定顺序复制读取 |
| [第 4 章：模型的分页接口——prefill 与 decode_batch](./04-模型的分页接口-prefill与decode_batch.md) | MiniTransformer 长出引擎接口，一批长短不一的请求一起走 |
| [第 5 章：铁证——分页和不分页一字不差](./05-铁证-分页和不分页一字不差.md) | 对拍实验：换存储方式，生成的词一个都不许变 |
| [第 6 章：PagedAttention 到底省了什么](./06-PagedAttention到底省了什么.md) | 内存利用率如何变成吞吐量；我们和真实 vLLM kernel 的差别 |

## 学完你会得到什么

1. 说清 CPU 按需映射与普通设备缓冲区的区别，比较应用层块表与 VMM，并计算块数和尾块浪费；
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
