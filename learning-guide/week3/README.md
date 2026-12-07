# Week 3 导读：KV cache——别重复算已经算过的

## 本周定位

Week 1 你用 `generate_naive` 让模型一个词一个词地蹦字，也亲眼看到它慢；
Week 2 你手写了 MiniTransformer，知道了每个词在每一层都要算出 Q、K、V 三样东西。

本周我们停下来问一个"斤斤计较"的问题：**每多生成一个词，就把整段话从头重算一遍，
这里面有多少是白算的？** 第一次必须处理完整提示词，之后却只有一个新位置；
序列越长，重复处理旧位置的开销就越明显。第 1 章会分别数 token 处理次数和注意力分数。

而修法出奇地朴素：**算过的 K 和 V 存下来，下次直接用。** 这个"存下来"的东西就叫
**KV cache**，是自回归 Transformer 推理中的重要缓存。后面的分页管理它的存储，
前缀缓存复用已有前缀的结果，调度器也要考虑可用的缓存空间。

> 📌 **划重点：** 本周通过复用旧位置的 K/V，减少每次前向中对旧 token 的重复计算，保持模型的计算语义。
> 验收时，用同一个小模型、相同输入和 greedy 策略，对拍缓存版与 naive 版的生成 token。

## 目录

| 章节 | 一句话内容 |
|---|---|
| [第 1 章：浪费在哪——每步重算整段话](./01-浪费在哪-每步重算整段话.md) | 拿笔算一算 naive 生成到底白算了多少 |
| [第 2 章：KV cache——把中间结果存下来](./02-KVcache-把中间结果存下来.md) | 跟踪 K/V 的计算、保存与复用，实现 `NaiveKVCache.append_and_get` |
| [第 3 章：prefill 与 decode——一次吃饱与一口一口吃](./03-prefill与decode-一次吃饱与一口一口吃.md) | 实现 `generate_with_cache`，给 `forward` 接上 `use_cache` 路径 |
| [第 4 章：实测加速与内存账](./04-实测加速与内存账.md) | 实测快 3.0 倍；手算 Qwen3-0.6B 每 token 112 KB |
| [第 5 章：KV cache 是推理的头号内存](./05-KVcache是推理的头号内存.md) | KV cache 的内存占用怎样约束并发容量 |

## 学完你会得到什么

1. 能说清 KV cache 缓存每层的 K/V；在固定权重、位置和推理模式下，追加右侧 token 不改变旧位置的前缀，旧结果因而可以复用；
2. 能手写 `NaiveKVCache` 和 `generate_with_cache`，并用对拍测试证明结果与 naive **一字不差**；
3. 能脱口而出 prefill / decode 两个阶段的区别——这是推理圈的黑话，也是 Week 5 调度器的地基；
4. 会用 `kv_cache_memory_bytes` 算内存账：给你模型尺寸和并发数，能估算 KV cache 要占多少内存；
5. `tests/test_w3.py` 全绿。

## 常用命令速查

```bash
# 跑本周全部测试（默认打你的 minivllm/ 战场）
.venv/bin/pytest tests/test_w3.py

# 卡住了，先看参考答案是不是全绿
IMPL=reference .venv/bin/pytest tests/test_w3.py

# 只跑某一个练习
.venv/bin/pytest tests/test_w3.py -k naive_cache      # 第 2 章
.venv/bin/pytest tests/test_w3.py -k memory_bytes     # 第 4 章
.venv/bin/pytest tests/test_w3.py -k matches_naive    # 第 3 章的对拍测试
```

> ⚠️ **易踩坑：** 本周要改的是 `minivllm/cache/kv_cache.py`、`minivllm/generate.py`，
> 以及 `minivllm/model/transformer.py` 里 Week 2 写过的 `forward`（要给它加上
> `past_kv` 分支）。**别动 `reference/`、`tests/`、`figures/` 里的任何东西。**
