# 第 2 章：BlockPool 与 BlockTable——页表本尊

> 本章你将：
> 1. 明确共享块池与请求块表各自保存的状态，以及它们必须共同维持的约束；
> 2. 实现 `allocate` / `free`，让空闲块在请求之间安全复用；
> 3. 实现 `append_slot` / `physical_slots`，把请求增长转成槽位分配与有序寻址；
> 4. 用同一组请求推演分配、追加、读取与回收，跑通本章的 7 条测试。

---

上一章确定了存储规则：请求按需取得固定大小的块，块号可以不连续，由块表保持逻辑顺序。这一章把规则落实成两个对象。重点是：**一次追加或释放之后，哪些状态要一起改变，哪些关系必须继续成立？**

接下来用两个独立的推理请求 A 和 B 推演这套机制。它们共享一个 KV cache 池，但各自维护自己的块表。设共享池有 `num_blocks = 4` 个块，每块 `block_size = 4` 个槽位。

初始时，请求 A 已为 4 个 token 分配槽位，刚好占满物理块 0；请求 B 已为 2 个 token 分配槽位，使用物理块 1 的前两个槽位。我们随后为请求 A 再分配两个 token 所需的槽位，并在它结束时归还全部块。

## 2.1 先看共享状态与请求状态

`BlockPool` 是所有请求共享的空闲块管理器，`BlockTable` 则每个请求各有一份。两者都只保存元数据；K/V 张量由下一章的 `PagedKVCache` 保存。

![A 和 B 的块表引用同一个 BlockPool；块表下标表示逻辑块号，表内值表示物理块号；底部保留完整的四个物理块及其槽位](../../figures/out/w4_block_objects.png)

初始状态可以直接从图中读出：

| 对象 | 状态 | 含义 |
|---|---|---|
| 共享的 `pool` | `_free = deque([2, 3])` | 块 2、3 可分配，左端是下一次分配的位置 |
| A 的块表 | `block_ids = [0]`，`num_tokens = 4` | A 的逻辑块 0 对应物理块 0，已占用位置 `i = 0..3` |
| B 的块表 | `block_ids = [1]`，`num_tokens = 2` | B 的逻辑块 0 对应物理块 1，已占用位置 `i = 0..1` |

两张块表的 `pool` 属性指向同一个 `BlockPool` 对象，因此请求 A 取得一个块后，请求 B 可申请的空闲量也随之减少。B 尾块的两个未用槽位仍归 B 持有，不能把它们作为空闲块分给 A。

这里的 `i` 始终是**当前请求内从 0 开始的位置编号**。A 的 `i = 0` 与 B 的 `i = 0` 是两个不同位置；`block_ids` 的下标表示请求的逻辑块号，列表中的值才是共享池内的物理块号。

本周采用“块由单个请求独占、按需追加”的规则。在所有已分配块都通过这些块表管理时，要共同维持三条约束：

1. 空闲队列中的块号没有重复，也不出现在任何请求的 `block_ids` 中；不同请求的块列表互不重叠。
2. 请求的 `block_ids` 按逻辑顺序保存，只有最后一块可能未填满；块数等于 `num_tokens` 除以块大小后向上取整，长度为 0 时块列表为空。
3. 空闲块数加上各请求持有的块数，等于池的总块数。分配与回收改变归属，不改变底层缓存池容量。

`num_tokens` 在本类中准确表示**已经分配了槽位的逻辑长度**。`append_slot()` 会先占用位置，再由模型路径写入 K/V；因此长度增加本身不代表数据已经写好。调用方必须在每层注意力读取前，完成该层新增 K/V 的写入。

## 2.2 BlockPool：维护空闲块队列

`BlockPool` 用实例属性 `self._free` 保存当前可分配的物理块号。它是一个 `deque`，初始化时包含 `0..num_blocks-1`；分配从左端取出块号，归还则将块号追加到右端：

```python
from collections import deque

class BlockPool:
    def __init__(self, num_blocks, block_size):
        assert num_blocks > 0 and block_size > 0
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free = deque(range(num_blocks))
```

`allocate()` 使用 `self._free.popleft()`，从**当前 `BlockPool` 对象的空闲块队列 `self._free`** 的队首（左端）移出一个物理块号，并返回给调用方。例如，本章初始状态下 `pool._free = deque([2, 3])`，调用 `pool.allocate()` 返回块号 `2`，空闲队列随之变为 `deque([3])`。

块 2 已从 `self._free` 中移除，在归还前，后续分配就不会再次取得它。如果 `self._free` 已为空，方法会抛出 `OutOfBlocksError`，表示池内没有可分配的块。

```python
def allocate(self):
    if not self._free:
        raise OutOfBlocksError(
            f"KV cache 块用完了（共 {self.num_blocks} 块）"
        )
    return self._free.popleft()
```

`OutOfBlocksError` 已定义在同一模块中，是 `RuntimeError` 的子类。这里的分配只转移块的使用权，不创建 K/V 张量。

`free(block_id)` 则使用 `self._free.append(block_id)`，把归还的物理块号追加到**同一个空闲块队列 `self._free`** 的队尾（右端）。加入前先检查该块号是否已经在队列中；若已存在就报错，防止重复记录让同一个块被分给两个请求，造成 K/V 覆盖。

```python
def free(self, block_id):
    if block_id in self._free:
        raise ValueError(f"块 {block_id} 已经是空闲状态，重复归还")
    self._free.append(block_id)
```

`BlockPool` 不另外记录“每个块属于哪个请求”；正常调用路径由请求的 `BlockTable` 保存归属，并在结束时归还自己的块。上面的检查能发现重复归还，调用方仍需传入池内合法、由自己持有的块号。

分配使用 `popleft`，回收使用 `append`，因此空闲块队列不会在归还块号后重新排序。

两个已给好的查询方法分别是：

- `num_free_blocks()` 返回 `len(self._free)`。
- `can_fit(num_tokens)` 将一段完整长度换算成所需块数，再与当前空闲块数比较：

```python
blocks_needed = -(-num_tokens // self.block_size)  # 向上整除
```

`deque.popleft()` 与 `deque.append()` 都是 O(1)。不过 `block_id in self._free` 会遍历队列，因此这里整个 `free()` 的最坏时间随空闲块数增长。

## 2.3 append_slot：从长度判断是否需要新块

一个请求的块表初始化如下：

```python
class BlockTable:
    def __init__(self, pool):
        self.pool = pool
        self.block_ids = []
        self.num_tokens = 0
```

为下一个 token 分配槽位时，调用前的 `num_tokens` 就是新位置 `i`。将 `i` 除以块大小，余数表示这个位置的块内偏移：

- 余数为 0：新位置处于一个逻辑块的开头，需要申请新块。空请求的 `i = 0` 也属于这种情况。
- 余数非 0：最后一块还有空间，直接使用尾块中的对应位置。

因此，**是否申请新块取决于追加前的长度**。先取得块号与偏移，再增加长度：

```python
def append_slot(self):
    block_size = self.pool.block_size
    if self.num_tokens % block_size == 0:
        self.block_ids.append(self.pool.allocate())
    block_id = self.block_ids[-1]
    offset = self.num_tokens % block_size
    self.num_tokens += 1
    return block_id * block_size + offset
```

沿用 2.1 节的初始状态，为 A 连续追加两次：

| 操作 | 调用前的位置 `i` | 块内偏移 | 分配动作 | 返回槽位 | 调用后的 A 块表 |
|---|---|---|---|---|---|
| 第一次 `append_slot()` | 4 | `4 % 4 = 0` | 从 `_free` 取得块 2 | `2 × 4 + 0 = 8` | `block_ids = [0, 2]`，长度 5 |
| 第二次 `append_slot()` | 5 | `5 % 4 = 1` | 继续使用块 2 | `2 × 4 + 1 = 9` | `block_ids = [0, 2]`，长度 6 |

第一次追加同时改变空闲队列、A 的块列表和长度；第二次只增加长度。两次操作都不会改变 B 的块表，也不会搬移 A 原有位置的 K/V。

如果需要新块而池已经为空，`allocate()` 会先抛出异常，块号不会加入列表，`num_tokens` 也不会增加。这保证了**这一次**失败的追加不会留下一个不存在的槽位；连续多次调用组成的批量分配则可能已经完成了前面几次追加，不能把它当成整体原子操作。

> ⚠️ **易踩坑：** 如果先增加 `num_tokens` 再计算偏移，第一个位置就会从偏移 1 开始。新 token 的位置、是否申请新块、块内偏移，都应使用追加前的长度。

## 2.4 physical_slots：按请求顺序生成读取位置

两次追加后，A 的块表记录了 `block_ids = [0, 2]`、`num_tokens = 6`。写入时，`append_slot()` 返回本次的新槽位；读取历史时，`physical_slots()` 则要为 A 的位置 `0..5` 生成完整的槽位序列。

沿用上一章的寻址规则，先按逻辑块号查表，再加上块内偏移：

```python
def physical_slots(self):
    block_size = self.pool.block_size
    slots = []
    for i in range(self.num_tokens):
        block_id = self.block_ids[i // block_size]
        slots.append(block_id * block_size + i % block_size)
    return slots
```

图中保留两个请求与完整块池，橙框标出 A 的 `i = 5`：它属于逻辑块 1，查 `block_ids[1]` 得到物理块 2，块内偏移为 1，最终槽位为 9。

![A 的逻辑位置0到5通过块表0到0、1到2映射到完整共享块池；B仍持有块1；橙框对齐i等于5、logical_block等于1、block_id等于2、offset等于1和slot等于9](../../figures/out/w4_block_addressing.png)

| A 的位置 `i` | 逻辑块号 `i // 4` | 查表后的物理块号 | 偏移 `i % 4` | 槽位 |
|---|---|---|---|---|
| 0～3 | 0 | `block_ids[0] = 0` | 0～3 | 0～3 |
| 4～5 | 1 | `block_ids[1] = 2` | 0～1 | 8～9 |

所以返回值是 `[0, 1, 2, 3, 8, 9]`。位置 `4、5` 的 K/V 在块 2；物理槽位 `4、5` 属于 B 的块 1，不能因为 A 的逻辑长度为 6 就读取池中的前 6 个槽位。

`block_ids` 的列表顺序决定请求的历史顺序，不能对块号或槽位号重新排序。循环上限使用 `num_tokens`，所以 A 的尾块中尚未占用的槽位 `10、11` 不会出现在返回值里。空块表自然返回 `[]`。

槽位号是下一章张量索引的接口：每层缓存形状为 `(num_blocks, block_size, num_heads, head_dim)`，将前两维展平后，槽位 `s` 就是 `(num_blocks × block_size, H, D)` 中的第 `s` 行。`physical_slots()` 只生成索引列表，不读取或复制 K/V；下一章的 `gather()` 才会按这些索引取出数据。这里生成长度为 `L` 的列表，时间与额外列表空间都是 O(L)。

## 2.5 预估增长与请求回收

### needed_blocks：先利用已有尾块

`needed_blocks(extra_tokens)` 已经给好。它接收非负的追加长度，先计算追加后的总块数，再减去当前持有的块数：

```python
def needed_blocks(self, extra_tokens):
    block_size = self.pool.block_size
    total = self.num_tokens + extra_tokens
    return -(-total // block_size) - len(self.block_ids)
```

A 当前长度为 6、已持有 2 块，其中尾块还剩两个槽位：

| 追加量 | 追加后的长度 | 需要的总块数 | 还需申请 |
|---|---|---|---|
| 2 | 8 | 2 | 0 |
| 3 | 9 | 3 | 1 |
| 6 | 12 | 3 | 1 |

因此，不能直接用 `pool.can_fit(extra_tokens)` 判断一个已有请求能否增长。当前只有 1 个空闲块，`pool.can_fit(6)` 会按一段新的 6-token 数据计算出需要 2 块，返回 `False`；A 追加 6 个位置却只需要 1 块，因为它还能使用自己的尾块。应使用 A 的块表计算 `needed_blocks(6)`，再与当前空闲块数比较。

这里计算的是实际新增需求。Week 5 的调度器还会管理已准入请求的未来容量承诺，那是另一层记账。

### free：归还请求持有的全部块

请求结束时，调用块表的 `free()`，按列表顺序归还块号，再将块表恢复为空状态。这个方法也已经给好：

```python
def free(self):
    for block_id in self.block_ids:
        self.pool.free(block_id)
    self.block_ids = []
    self.num_tokens = 0
```

A 持有 `[0, 2]`，池内原来还有空闲块 `[3]`。依次归还后，队列是 `[3, 0, 2]`；下一次 `allocate()` 会取出 3。B 仍持有块 1。

把本章的操作放在一起，下图逐行保留空闲队列、A 的块表与完整缓存池。两次追加分别标出新占用的槽位 8 和 9，最后一行展示释放后的归属。

![同一组请求从A长度4开始，申请块2并占用槽位8，再复用槽位9，最后归还块0和2；每一步展示完整块池及B保持不变的块1](../../figures/out/w4_block_lifecycle.png)

归还块号不会清零 K/V，也不会释放底层缓存张量。图中的灰色只表示块可以再次分配；后续请求取得这些块后，必须先写入自己的有效数据，再允许注意力读取。调用 `BlockTable.free()` 两次时，第二次面对的已是空列表；直接对同一个块号调用两次 `BlockPool.free(block_id)`，第二次则会触发重复归还检查。

> 💡 **你可能会问：一个逻辑位置为什么还需要先确定请求？**
>
> 因为每个请求都从 `i = 0` 开始。请求确定使用哪张块表，逻辑位置再确定表中的哪一项和块内偏移；共享池只提供全局唯一的物理块号。

> 📌 **对标 vLLM：** 本仓库对照的 vLLM v0.27.1 中，`vllm/v1/core/block_pool.py` 的 `BlockPool` 通过 `free_block_queue` 管理空闲块，批量分配入口为 `get_new_blocks()`；请求的缓存块管理位于 `vllm/v1/core/kv_cache_manager.py`。真实实现还要处理块的引用计数、前缀缓存等情况，本章先实现单一块大小、请求独占块的基本路径。

> 📌 **划重点：** 分配时从共享队列移出块号，追加时维护请求的块列表与长度，寻址时保持逻辑顺序，结束时归还全部块号并清空请求状态。这几个操作共同维持 2.1 节的三条约束。

---

## 动手练习

1. 在 `minivllm/cache/block_pool.py` 中完成 `allocate` / `free`，在 `minivllm/cache/block_table.py` 中完成 `append_slot` / `physical_slots`。先用空请求检查第一次追加，再检查恰好跨块边界的追加。
2. 完成后，用本章的同一组操作检查状态。运行下面的代码，确认新增槽位、历史顺序和回收后的空闲量都符合预期：

```python
from minivllm.cache.block_pool import BlockPool
from minivllm.cache.block_table import BlockTable

pool = BlockPool(num_blocks=4, block_size=4)
a, b = BlockTable(pool), BlockTable(pool)
assert [a.append_slot() for _ in range(4)] == [0, 1, 2, 3]
assert [b.append_slot() for _ in range(2)] == [4, 5]
assert [a.append_slot() for _ in range(2)] == [8, 9]
assert a.block_ids == [0, 2]
assert a.physical_slots() == [0, 1, 2, 3, 8, 9]
assert a.needed_blocks(2) == 0
assert a.needed_blocks(6) == 1
assert not pool.can_fit(6)
a.free()
assert a.block_ids == [] and a.num_tokens == 0
assert pool.num_free_blocks() == 3
assert b.physical_slots() == [4, 5]
```

还可以在 `a.free()` 后创建请求 C，连续追加 5 个位置。先根据队列 `[3, 0, 2]` 手算槽位序列，再运行验证；特别留意返回值是否按请求位置排列。

3. 运行本章测试：

```bash
.venv/bin/pytest tests/test_w4.py -k "pool or block_table" -q
```

共 7 条：4 条检查池的分配、耗尽、重复归还与容量查询；3 条检查块表的槽位、增长预估与回收。需要核对参考实现时，在命令前加 `IMPL=reference`。

## 参考答案

`reference/cache/block_pool.py` 与 `reference/cache/block_table.py`。卡住 20 分钟再看，重点对照追加前的长度、块列表的逻辑顺序，以及回收时同时重置列表和长度。

---

👉 下一章：[第 3 章：PagedKVCache——写进去，读回来](./03-PagedKVCache-写进去读回来.md)
