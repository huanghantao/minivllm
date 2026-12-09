# 第 2 章：BlockPool 与 BlockTable——页表本尊

> 本章你将：
> 1. 实现 `BlockPool` 的 `allocate` / `free`，维护空闲块号与分配唯一性；
> 2. 实现 `BlockTable` 的 `append_slot` / `physical_slots`，维护请求的块号和逻辑顺序；
> 3. 将上一章的寻址公式落实到追加和读取两个操作；
> 4. 跑通 `pytest tests/test_w4.py -k "pool or block_table"`，本周第一次见绿。

---

## 2.1 空闲块管理：BlockPool

`BlockPool` 维护池内的空闲块号。分配时移出一个编号，回收时将编号放回；K/V 张量由下一章的 `PagedKVCache` 保存。这里首先要维持的约束是：**一个已分配块不能再次分给其他请求**。

```python
from collections import deque

class OutOfBlocksError(RuntimeError):
    """池子里没有空闲块了。"""

class BlockPool:
    """管理 num_blocks 个固定大小的块。"""

    def __init__(self, num_blocks, block_size):
        assert num_blocks > 0 and block_size > 0
        self.num_blocks = num_blocks
        self.block_size = block_size
        # 空闲块队列。用 deque 让取块/还块都是 O(1)。
        self._free = deque(range(num_blocks))
```

`__init__` 已经给你了，看一眼关键设计：

- 这里管理的是块号 `0..num_blocks-1`，不负责分配或释放底层张量；
- 空闲编号保存在 `deque` 中，分配用 `popleft`，回收用 `append`，两个队列操作都是 O(1)。下面 `free` 的重复归还检查还会遍历队列，因此整个 `free` 不是严格 O(1)。

你要填的是两个方法，每个都只有两三行：

**`allocate()`：领一个块，返回块号。**

```python
def allocate(self):
    """领一个空闲块，返回块号。池空则抛 OutOfBlocksError。"""
    if not self._free:
        raise OutOfBlocksError(
            f"KV cache 块用完了（共 {self.num_blocks} 块）"
        )
    return self._free.popleft()
```

空闲块耗尽时抛出 `OutOfBlocksError`，让调用方处理容量不足。Week 5 的教学调度器会在准入时保守检查容量，避免已准入请求运行到一半才遇到这个异常。

**`free(block_id)`：归还一个块。**

```python
def free(self, block_id):
    """归还一个块。"""
    if block_id in self._free:
        raise ValueError(f"块 {block_id} 已经是空闲状态，重复归还")
    self._free.append(block_id)
```

重复归还会在空闲队列中产生相同编号，后续可能把同一个块分给两个请求，导致 K/V 互相覆盖。因此在修改队列之前检查并报错。

另外两个方法已经给好了，读一遍就行：

- `num_free_blocks()`：还剩几个空块，就是 `len(self._free)`；
- `can_fit(num_tokens)`：判断当前空闲块能否容纳一段给定长度的 K/V，所需块数按上一章的公式向上取整：

```python
blocks_needed = -(-num_tokens // self.block_size)  # 向上取整
```

例如 7 个 token、块大小 4，需要 2 块。这里的 `-(-a // b)` 实现向上整除。`can_fit` 只检查当前物理空闲量；Week 5 的 `_can_admit` 还会单独扣除已经承诺给运行中请求的容量。

## 2.2 从块号换算到张量槽位

`BlockTable` 返回的槽位号要能够直接索引缓存张量。沿用上一章的换算规则：

$$
\text{物理槽位} = \text{块号} \times \text{块大小} + \text{块内偏移}
$$

将缓存张量的块维和块内位置维展平后，一个槽位对应一个 token 在该层的 K/V。块大小为 4 时：

| 块号 | 块内偏移 0 | 偏移 1 | 偏移 2 | 偏移 3 |
|---|---|---|---|---|
| 块 0 | 槽位 0 | 槽位 1 | 槽位 2 | 槽位 3 |
| 块 1 | 槽位 4 | 槽位 5 | 槽位 6 | 槽位 7 |
| 块 3 | 槽位 12 | 槽位 13 | 槽位 14 | 槽位 15 |

下一章的缓存张量形状是 `(num_blocks, block_size, num_heads, head_dim)`。`view(-1, H, D)` 将前两维合并为 `num_blocks × block_size`，上式的槽位号正好就是展平后的行下标。

## 2.3 请求的块映射：BlockTable

`BlockTable` 是**一个请求**的页表。它要记住两件事：这个请求占了哪些块（`block_ids`，按逻辑顺序排）、已经装了多少个 token（`num_tokens`）。`__init__` 已给好：

```python
class BlockTable:
    """一个请求的 逻辑位置 → 物理槽位 对照表。"""

    def __init__(self, pool):
        self.pool = pool
        self.block_ids = []  # 这个请求占用的块号，按逻辑顺序排
        self.num_tokens = 0  # 已经占用了多少个槽位
```

`pool` 引用用于在尾块填满后申请新块，以及在请求结束时回收全部块。

### `append_slot()`：为下一个 token 分配槽位

每来一个 token（prefill 的每个提示词 token、decode 的每个新 token），就调一次 `append_slot()`。调用前的 `self.num_tokens` 就是新 token 的逻辑位置 `i`，方法为这个位置分配并返回物理槽位：

```python
def append_slot(self):
    """为下一个 token 占一个槽位，返回它的物理槽位号。"""
    block_size = self.pool.block_size
    if self.num_tokens % block_size == 0:
        # 需要新开一个块（第一个 token 也会走到这里）
        self.block_ids.append(self.pool.allocate())
    block_id = self.block_ids[-1]
    offset = self.num_tokens % block_size
    self.num_tokens += 1
    return block_id * block_size + offset
```

逐行看（以块大小 2 为例，跟着走一遍）：

1. `if self.num_tokens % block_size == 0`：**当前块刚好装满**（或一个块都还没有，第 0 个 token 也满足）→ 找管理员领个新块，挂到 `block_ids` 尾巴上；
2. `block_id = self.block_ids[-1]`：新 token 永远住进**最后一块**（前面的块都满了）；
3. `offset = self.num_tokens % block_size`：它在这块里是第几格；
4. 套用公式 `block_id * block_size + offset`，返回物理槽位。

手算一遍（池子是新的，块按 0、1、2… 顺序发，块大小 2）：

| 第几次调用 | num_tokens（调用前） | 要新领块吗 | 块号 | 偏移 | 返回槽位 |
|---|---|---|---|---|---|
| 第 1 次 | 0 | 要（0 % 2 == 0），领块 0 | 0 | 0 | **0** |
| 第 2 次 | 1 | 不要（1 % 2 == 1） | 0 | 1 | **1** |
| 第 3 次 | 2 | 要（2 % 2 == 0），领块 1 | 1 | 0 | **2** |

这正是测试 `test_block_table_slots` 断言的 `[0, 1, 2]`。若块大小换成 4，请求依次得到块 3 和块 7，前 5 个 token 的槽位就是 `[12, 13, 14, 15, 28]`。槽位不连续，逻辑顺序仍然由 `block_ids` 保持。

### `physical_slots()`：按逻辑顺序生成槽位序列

注意力计算前，需要这个请求**全部** token 的物理槽位（按逻辑顺序），好去仓库里把 K/V 挨个取回来：

```python
def physical_slots(self):
    """返回全部 token 的物理槽位，按逻辑顺序（一个 list[int]）。"""
    block_size = self.pool.block_size
    slots = []
    for i in range(self.num_tokens):
        block_id = self.block_ids[i // block_size]
        slots.append(block_id * block_size + i % block_size)
    return slots
```

这里的 `i` 来自 `range(self.num_tokens)`，依次表示当前请求已占用的位置 `0..num_tokens-1`。`i // block_size` 是逻辑块号 `logical_block`，`i % block_size` 是块内偏移 `offset`；`block_ids` 再将逻辑块号映射到池内的 `block_id`。循环上限是 `num_tokens`，因此不会把尾块尚未使用的槽位加入读取序列。

![完整请求、块表与共享缓存池的全局映射，突出逻辑位置 i=5 到物理槽位29](../../figures/out/w4_kv_addressing.png)

图中上方是请求的全部 10 个逻辑位置，下方是共享缓存池的 8 个物理块。三条连线表示逻辑块 0、1、2 分别存放在物理块 3、7、1；右侧块表保存这些对应关系。橙色标出了 `i = 5` 的一次换算：逻辑块号为 1、偏移为 1，查表得到物理块号 7，最终槽位为 29。`physical_slots()` 对全部位置执行相同换算，按请求内顺序得到 `[12, 13, 14, 15, 28, 29, 30, 31, 4, 5]`；列表第 5 项就是图中的 29。

### 两个已给好的方法

- `needed_blocks(extra_tokens)`：计算追加后所需总块数，再减去当前已分配块数，得到还需要申请的块数。它描述实际增长需求，不包含调度器的容量承诺。
- `free()`：请求结束时归还全部块号，并清空 `block_ids` 和 `num_tokens`。块可立即分配给后续请求，底层缓存张量仍保留在池内。

> 💡 **你可能会问：为什么 `BlockTable` 一个请求一张，而不是全局一张大表？**
>
> 逻辑位置是请求内的编号，每个请求都从 0 开始。因此寻址需要同时确定请求和逻辑位置。用每请求一个对象保存映射，也便于独立追加和释放；共享的是 `BlockPool` 与缓存张量。

> ⚠️ **易踩坑：** `append_slot` 里"领新块"的判断是 `self.num_tokens % block_size == 0`，用的是**自增之前**的 `num_tokens`。先加一再取模、或先取模再加一，写反了第一格就错位。写完务必用 2.3 节那张手算表对一遍。

> 📌 **对标 vLLM：** 真实 vLLM v1 的 `vllm/v1/core/block_pool.py` 里也有一个 `BlockPool`，用 `free_block_queue` 管理空闲块，发块叫 `get_new_blocks`；页表的职责则分散在 `vllm/v1/core/kv_cache_manager.py` 里（每个请求对应一个 `KVCacheBlocks` 列表）。思想和你写的这两个类一一对应。

> 📌 **划重点：** `BlockPool` 管"哪些块闲着"，`BlockTable` 管"我的第 i 个 token 住在哪"，两者的翻译规则只有一条：物理槽位 = 块号 × 块大小 + 块内偏移。

---

## 动手练习

1. 填出 `minivllm/cache/block_pool.py` 的 `BlockPool.allocate` 和 `BlockPool.free`；
2. 填出 `minivllm/cache/block_table.py` 的 `BlockTable.append_slot` 和 `BlockTable.physical_slots`；
3. 跑：

```bash
.venv/bin/pytest tests/test_w4.py -k "pool or block_table"
```

   7 条测试（`test_pool_*` 4 条 + `test_block_table_*` 3 条）应该全绿。特别留意 `test_pool_double_free_raises`——它在检查你有没有写"重复归还"的防线。
4. （选做）验证非连续块：创建 `BlockPool(4, 4)`，先分配完 4 个块，再依次归还块 3、块 1。此时为一个新 `BlockTable` 追加 5 个槽位，结果应为 `[12, 13, 14, 15, 4]`。确认读取顺序与槽位数值大小无关。

## 参考答案

`reference/cache/block_pool.py` 和 `reference/cache/block_table.py`。**卡住 20 分钟再看**，重点对比你"领新块"的判断条件写的是自增前还是自增后。

---

👉 下一章：[第 3 章：PagedKVCache——写进去，读回来](./03-PagedKVCache-写进去读回来.md)
