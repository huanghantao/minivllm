"""W4：同一组请求的对象关系、槽位寻址与完整块池状态变化。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import C_BLUE, C_GREEN, C_ORANGE, C_PURPLE, arrow, save
from reference.cache.block_pool import BlockPool
from reference.cache.block_table import BlockTable

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle


INK = "#1e293b"
MUTED = "#64748b"
FREE = "#e5e7eb"
BLOCK_COLORS = {0: C_BLUE, 1: C_GREEN, 2: C_PURPLE}


def state_trace():
    """运行参考类生成快照；图中的块、槽位与队列均取自实际状态。"""
    pool = BlockPool(num_blocks=4, block_size=4)
    table_a, table_b = BlockTable(pool), BlockTable(pool)
    for _ in range(4):
        table_a.append_slot()
    for _ in range(2):
        table_b.append_slot()

    states = []

    def snapshot(action, detail, result=None, changed_blocks=()):
        owners = {block: "A" for block in table_a.block_ids}
        owners.update({block: "B" for block in table_b.block_ids})
        states.append({
            "action": action, "detail": detail, "result": result,
            "free": list(pool._free), "block_size": pool.block_size,
            "num_blocks": pool.num_blocks,
            "a_blocks": list(table_a.block_ids), "a_tokens": table_a.num_tokens,
            "b_blocks": list(table_b.block_ids), "b_tokens": table_b.num_tokens,
            "a_slots": table_a.physical_slots(), "b_slots": table_b.physical_slots(),
            "owners": owners, "changed_blocks": tuple(changed_blocks),
        })

    snapshot("初始状态", "A 已占用 4 个槽位；B 已占用 2 个")
    result = table_a.append_slot()
    snapshot("A.append_slot()", "i=4，offset=0；申请块 2", result, (2,))
    result = table_a.append_slot()
    snapshot("A.append_slot()", "i=5，offset=1；复用尾块", result)
    table_a.free()
    snapshot("A.free()", "归还块 0、2，清空 A 的块表", changed_blocks=(0, 2))
    return states


def code(ax, x, y, label, size=12, color=INK, **kwargs):
    return ax.text(x, y, label, fontsize=size, color=color,
                   fontfamily="DejaVu Sans Mono", **kwargs)


def tint(color, white=0.88):
    return tuple(value * (1 - white) + white for value in to_rgb(color))


def card(ax, x, y, w, h):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#f8fafc",
                           edgecolor="#cbd5e1", linewidth=1.4))


def numbered_cell(ax, x, y, w, h, number, face=FREE, selected=False, size=14):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face,
                           edgecolor=C_ORANGE if selected else "white",
                           linewidth=2.1 if selected else 1))
    code(ax, x + w / 2, y + h / 2, str(number), size=size,
         color="white" if face != FREE else INK, ha="center", va="center")


def cache_layout(ax, state, x, y, slot_w, slot_h, gap, *, slot_numbers=True,
                 selected_slot=None, changed_blocks=(), compact=False):
    """保留全池；实色为已占槽位，同色斜纹为已持有尾部，灰色为可分配。"""
    size = state["block_size"]
    block_w = size * slot_w
    block_step = block_w + gap
    for block_id in range(state["num_blocks"]):
        x0 = x + block_id * block_step
        owner = state["owners"].get(block_id)
        if owner:
            blocks = state[f"{owner.lower()}_blocks"]
            logical_block = blocks.index(block_id)
            length = state[f"{owner.lower()}_tokens"]
        for offset in range(size):
            sx = x0 + offset * slot_w
            logical_i = logical_block * size + offset if owner else None
            used = owner is not None and logical_i < length
            tail = owner is not None and not used
            color = BLOCK_COLORS.get(block_id, MUTED)
            face = FREE if owner is None else (color if used else tint(color))
            ax.add_patch(Rectangle((sx, y), slot_w - 0.035, slot_h,
                                   facecolor=face, edgecolor=color if tail else "white",
                                   linewidth=0.9, hatch="///" if tail else None))
            if used:
                code(ax, sx + (slot_w - 0.035) / 2, y + slot_h / 2,
                     f"{owner}:{logical_i}", size=11, color="white", ha="center", va="center")
            slot = block_id * size + offset
            if slot_numbers:
                code(ax, sx + (slot_w - 0.035) / 2, y - 0.3, str(slot), size=10,
                     color=C_ORANGE if slot == selected_slot else MUTED, ha="center")
            if slot == selected_slot:
                ax.add_patch(Rectangle((sx - 0.025, y - 0.025), slot_w + 0.015, slot_h + 0.05,
                                       facecolor="none", edgecolor=C_ORANGE, linewidth=2.7, zorder=5))
        if block_id in changed_blocks:
            ax.add_patch(Rectangle((x0 - 0.05, y - 0.05), block_w + 0.065, slot_h + 0.1,
                                   facecolor="none", edgecolor=C_ORANGE, linewidth=1.8, zorder=4))
        center = x0 + block_w / 2
        if compact:
            label = f"块 {block_id} · {owner or '空闲'} · slot {block_id * size}–{(block_id + 1) * size - 1}"
            ax.text(center, y - 0.4, label, fontsize=10.5, ha="center", color=MUTED)
        else:
            code(ax, center, y - 0.75, f"block_id={block_id}", size=11.5, ha="center")
            ax.text(center, y - 1.16, f"请求 {owner} 持有" if owner else "空闲，可分配",
                    fontsize=11.5, ha="center", color=MUTED)
    return block_step


def object_graph(initial):
    fig, ax = plt.subplots(figsize=(12.5, 8))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10.3)
    ax.axis("off")
    ax.text(8, 9.91, "一个共享 BlockPool，每个请求一份 BlockTable", ha="center", fontsize=17, color=INK)

    card(ax, 5.45, 7.02, 5.1, 2.1)
    code(ax, 8, 8.71, "BlockPool", size=16, ha="center")
    code(ax, 8, 8.21, "num_blocks=4, block_size=4", size=12, ha="center", color=MUTED)
    code(ax, 5.78, 7.51, "_free =", size=13)
    for index, block_id in enumerate(initial["free"]):
        numbered_cell(ax, 7.75 + index * 0.85, 7.35, 0.75, 0.59, block_id)
    ax.text(8.55, 7.08, "左端为队首", fontsize=10.5, color=MUTED, ha="center")

    def table_card(x, request):
        blocks, tokens = initial[f"{request.lower()}_blocks"], initial[f"{request.lower()}_tokens"]
        card(ax, x, 4.1, 5.1, 2.3)
        code(ax, x + 2.55, 5.94, f"BlockTable {request}", size=15, ha="center")
        code(ax, x + 0.3, 5.13, "block_ids =", size=13)
        for index, block_id in enumerate(blocks):
            cell_x = x + 2.6 + index * 0.76
            ax.text(cell_x + 0.34, 5.62, f"下标 {index}", fontsize=10, ha="center", color=MUTED)
            numbered_cell(ax, cell_x, 4.9, 0.68, 0.58, block_id, BLOCK_COLORS[block_id])
        code(ax, x + 0.3, 4.47, f"num_tokens = {tokens}", size=13)

    table_card(0.65, "A")
    table_card(10.25, "B")
    arrow(ax, (3.2, 6.46), (5.42, 7.82), color=MUTED, lw=1.7)
    arrow(ax, (12.8, 6.46), (10.58, 7.82), color=MUTED, lw=1.7)
    code(ax, 2.45, 7.35, "A.pool", size=11.5, color=MUTED)
    code(ax, 12.12, 7.35, "B.pool", size=11.5, color=MUTED)

    ax.text(0.65, 2.97, "共享缓存池", fontsize=12.5, color=INK)
    cache_layout(ax, initial, 0.9, 1.74, 0.66, 0.82, 1.11)
    arrow(ax, (2.4, 4.03), (2.22, 2.62), color=C_BLUE, lw=2)
    arrow(ax, (11.0, 4.03), (5.97, 2.62), color=C_GREEN, lw=2,
          connectionstyle="arc3,rad=0.1")
    ax.text(8, 0.12, "格内 A:0 表示 A 的 i=0；格下数字是 slot。同色斜纹仍归请求持有，灰色块才在 _free 中。",
            fontsize=11.2, ha="center", color=MUTED)
    save(fig, "w4_block_objects.png")


def addressing(state):
    fig, ax = plt.subplots(figsize=(13, 8.1))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.5)
    ax.axis("off")
    size, length = state["block_size"], state["a_tokens"]
    selected_i = length - 1
    logical_block, offset = divmod(selected_i, size)
    selected_block = state["a_blocks"][logical_block]
    selected_slot = state["a_slots"][selected_i]

    ax.text(0.55, 9.04, f"请求 A：num_tokens={length}，block_size={size}", fontsize=15, color=INK)
    logical_x, logical_y, step, width = 0.85, 6.9, 1.15, 1.02
    for logical in range(len(state["a_blocks"])):
        first = logical * size
        used = min(size, length - first)
        center = logical_x + (first + (used - 1) / 2) * step + width / 2
        physical = state["a_blocks"][logical]
        code(ax, center, 8.14, f"logical_block={logical}", size=12.3,
             color=BLOCK_COLORS[physical], ha="center")
        target_x = 0.75 + physical * (size * 0.75 + 0.85) + size * 0.75 / 2
        arrow(ax, (center, logical_y - 0.12), (target_x, 3.65),
              color=BLOCK_COLORS[physical], lw=2.1, connectionstyle="arc3,rad=0.1")
    for i in range(length):
        x = logical_x + i * step
        physical = state["a_blocks"][i // size]
        numbered_cell(ax, x, logical_y, width, 0.86, i, BLOCK_COLORS[physical], i == selected_i, size=15)
    code(ax, logical_x + selected_i * step + width / 2, 6.34,
         f"i={selected_i}, offset={offset}", color=C_ORANGE, ha="center",
         bbox=dict(facecolor="white", edgecolor="none", pad=2), zorder=6)

    table_x, column_w = 9.45, 2.6
    code(ax, table_x + column_w, 9.04, f"A.block_ids={state['a_blocks']}", size=12.3, ha="center")
    code(ax, table_x + column_w / 2, 8.3, "logical_block", size=11.2, color=MUTED, ha="center")
    code(ax, table_x + 1.5 * column_w, 8.3, "block_id", size=11.2, color=MUTED, ha="center")
    for logical, physical in enumerate(state["a_blocks"]):
        for column, value in enumerate((logical, physical)):
            numbered_cell(ax, table_x + column * column_w, 7.34 - logical * 0.7,
                          column_w, 0.7, value, BLOCK_COLORS[physical], logical == logical_block)

    ax.text(0.55, 4.78, "共享池", fontsize=12.5, color=INK)
    ax.text(9.45, 5.42, "B 持有块 1；块 3 仍然空闲", fontsize=12, color=MUTED)
    cache_layout(ax, state, 0.75, 2.72, 0.75, 0.84, 0.85, selected_slot=selected_slot)
    selected_x = 0.75 + selected_block * (size * 0.75 + 0.85) + (offset + 0.5) * 0.75
    code(ax, selected_x + 0.7, 4.05, f"offset={offset}", size=12, color=C_ORANGE, ha="center")
    arrow(ax, (selected_x + 0.7, 3.91), (selected_x, 3.61), color=C_ORANGE, lw=1.6)
    ax.text(8, 0.99, "格内是请求及其逻辑位置；格下数字才是槽位 slot。同色斜纹未占用，读取时跳过。",
            ha="center", fontsize=11.3, color=MUTED)
    code(ax, 8, 0.31,
         f"i={selected_i}  →  logical_block={logical_block}  →  block_id={selected_block}, offset={offset}"
         f"  →  slot={selected_slot}", ha="center", size=12.3, color=C_ORANGE)
    save(fig, "w4_block_addressing.png")


def lifecycle(states):
    fig, ax = plt.subplots(figsize=(13, 10.8))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 15.5)
    ax.axis("off")
    ax.text(8, 15.05, "A 申请新块、复用尾块、释放；每一步都保留完整块池",
            ha="center", fontsize=16.5, color=INK)
    ax.text(8, 14.47, "实色：已占槽位　同色斜纹：持有但未占用　灰色：可分配　橙框：本次变化",
            ha="center", fontsize=11.5, color=MUTED)

    for row, state in enumerate(states):
        y = 13.35 - row * 3.2
        ax.text(0.4, y + 0.24, f"{row + 1}. {state['action']}", fontsize=14, color=INK)
        ax.text(0.4, y - 0.27, state["detail"], fontsize=10.7, color=MUTED)
        if state["result"] is not None:
            code(ax, 0.4, y - 0.76, f"return slot = {state['result']}", size=12.3, color=C_ORANGE)

        code(ax, 5.05, y + 0.13, "_free =", size=12)
        for index, block_id in enumerate(state["free"]):
            numbered_cell(ax, 6.53 + index * 0.68, y - 0.05, 0.6, 0.57, block_id,
                          selected=block_id in state["changed_blocks"], size=12.5)
        if row in (0, 3):
            ax.text(6.54, y - 0.55, "队首 → 队尾", fontsize=10.3, color=MUTED)

        code(ax, 9.5, y + 0.13, "A.block_ids=", size=11.7)
        if state["a_blocks"]:
            for index, block_id in enumerate(state["a_blocks"]):
                numbered_cell(ax, 12.16 + index * 0.72, y - 0.05, 0.62, 0.57,
                              block_id, BLOCK_COLORS[block_id], block_id in state["changed_blocks"], size=12.5)
        else:
            code(ax, 12.2, y + 0.13, "[]", size=13)
        code(ax, 9.5, y - 0.5, f"A.num_tokens={state['a_tokens']}", size=12)

        cache_layout(ax, state, 0.75, y - 1.91, 0.75, 0.77, 0.85,
                     slot_numbers=False, selected_slot=state["result"],
                     changed_blocks=state["changed_blocks"], compact=True)
        ax.plot([0.35, 15.7], [y - 2.56, y - 2.56], color="#e2e8f0", linewidth=1)

    ax.text(8, 0.35, "释放后 _free=[3, 0, 2]；B 的块 1 不变。灰色表示可再次分配，不表示 K/V 被清零。",
            fontsize=11.5, ha="center", color=MUTED)
    save(fig, "w4_block_lifecycle.png")


if __name__ == "__main__":
    trace = state_trace()
    object_graph(trace[0])
    addressing(trace[2])
    lifecycle(trace)
