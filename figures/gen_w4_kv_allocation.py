"""W4：连续区间分配示意，以及带寻址字段标注的全局块表映射。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import (
    C_BLUE, C_GREEN, C_ORANGE, C_PURPLE, C_RED, arrow, save,
)

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle


def allocation():
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.5))
    layout = ["A"] * 4 + [None] * 2 + ["B"] * 5 + [None] * 3 + ["C"] * 2
    colors = {"A": C_BLUE, "B": C_GREEN, "C": C_ORANGE, "D": C_PURPLE, None: "#e5e7eb"}

    for ax, paged in zip(axes, (False, True)):
        owners = layout.copy()
        if paged:
            for i in (4, 5, 11, 12):
                owners[i] = "D"
        for i, owner in enumerate(owners):
            ax.add_patch(Rectangle((i, 0), 0.95, 0.8, facecolor=colors[owner], edgecolor="white"))
            ax.text(i + 0.475, 0.4, owner or "空闲", ha="center", va="center",
                    color="white" if owner else "#374151", fontsize=11 if owner else 9)
            ax.text(i + 0.475, -0.17, str(i), ha="center", va="top", fontsize=9, color="#475569")
        if paged:
            title = "固定块分配：新请求 D 需要 4 块，分配 [4, 5, 11, 12]"
            detail = "块表保持逻辑顺序；块号不必连续，块 13 仍然空闲。"
            color = C_PURPLE
        else:
            title = "连续分配：新请求 D 需要连续 4 个容量单位"
            detail = "总空闲量 = 2 + 3 = 5，最大连续空闲量 = 3；无法满足本次分配。"
            color = C_RED
        ax.set_title(title, loc="left", fontsize=13, pad=12)
        ax.text(0, -0.65, detail, fontsize=11, color=color)
        ax.set_xlim(-0.2, 16.1)
        ax.set_ylim(-0.95, 1.05)
        ax.axis("off")

    fig.suptitle("同一容量布局下的两种分配约束（每个单位大小相同）", fontsize=14, y=1.01)
    fig.tight_layout(h_pad=1.5)
    save(fig, "w4_kv_allocation.png")


def addressing():
    block_size = 4
    block_ids = [3, 7, 1]
    num_tokens = 10
    num_blocks = 8
    logical_position = 5
    logical_block, offset = divmod(logical_position, block_size)
    block_id = block_ids[logical_block]
    slot = block_id * block_size + offset
    accent = C_ORANGE
    ink = "#1e293b"
    muted = "#64748b"
    colors = [C_BLUE, C_GREEN, C_PURPLE]

    fig, ax = plt.subplots(figsize=(13, 7.4))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.4)
    ax.axis("off")

    def code(x, y, label, size=12, color=ink, **kwargs):
        ax.text(x, y, label, fontsize=size, color=color,
                fontfamily="DejaVu Sans Mono", **kwargs)

    ax.text(0.45, 8.0, f"一个请求的逻辑位置 i（L = {num_tokens}，S = {block_size}）",
            fontsize=14, color=ink)
    logical_x, logical_step, logical_width = 0.65, 0.95, 0.84
    logical_y, logical_height = 6.0, 0.85
    for group in range(len(block_ids)):
        first = group * block_size
        length = min(block_size, num_tokens - first)
        center = logical_x + (first + (length - 1) / 2) * logical_step + logical_width / 2
        code(center, 7.25, f"logical_block={group}", size=11.3,
             ha="center", color=colors[group])
    for i in range(num_tokens):
        x = logical_x + i * logical_step
        ax.add_patch(Rectangle((x, logical_y), logical_width, logical_height,
                               facecolor=colors[i // block_size]))
        code(x + logical_width / 2, logical_y + logical_height / 2,
             str(i), size=15, color="white", ha="center", va="center")
        if i == logical_position:
            ax.add_patch(Rectangle((x - 0.035, logical_y - 0.035),
                                   logical_width + 0.07, logical_height + 0.07,
                                   facecolor="none", edgecolor=accent, linewidth=2.7))
    selected_logical_x = logical_x + logical_position * logical_step + logical_width / 2
    code(selected_logical_x, 5.45, f"i={logical_position}, offset={offset}", color=accent,
         ha="center", bbox=dict(facecolor="white", edgecolor="none", pad=2), zorder=6)

    # 保留右侧块表，以及三条逻辑块到物理块的全局映射。
    table_x, table_width, column_width = 10.65, 2.8, 1.4
    code(table_x + table_width / 2, 8.0, f"block_ids={block_ids}", size=11.3, ha="center")
    code(table_x + column_width / 2, 7.4, "logical_block", size=9.8, ha="center", color=muted)
    code(table_x + 1.5 * column_width, 7.4, "block_id", size=9.8, ha="center", color=muted)
    for group, physical_block in enumerate(block_ids):
        y = 6.65 - group * 0.6
        selected = group == logical_block
        for column, value in enumerate((group, physical_block)):
            x = table_x + column * column_width
            ax.add_patch(Rectangle((x, y), column_width, 0.6,
                                   facecolor=colors[group],
                                   edgecolor=accent if selected else "white",
                                   linewidth=2 if selected else 1))
            code(x + column_width / 2, y + 0.3, str(value), size=13,
                 ha="center", va="center", color="white")

    physical_x, block_step, slot_width = 0.45, 1.57, 0.34
    physical_y, physical_height = 2.3, 0.85
    ax.text(0.45, 4.25, "共享 KV cache 池", fontsize=13, color=ink)
    ax.text(0.45, 3.85, f"{num_blocks} 块 × {block_size} 槽位", fontsize=11, color=muted)
    block_to_logical = {physical: logical for logical, physical in enumerate(block_ids)}
    for physical_block in range(num_blocks):
        x0 = physical_x + physical_block * block_step
        group = block_to_logical.get(physical_block)
        for position_in_block in range(block_size):
            x = x0 + position_in_block * slot_width
            cached_i = group * block_size + position_in_block if group is not None else None
            tail = cached_i is not None and cached_i >= num_tokens
            face = "#e5e7eb" if group is None else ("#fef3c7" if tail else colors[group])
            physical_slot = physical_block * block_size + position_in_block
            ax.add_patch(Rectangle((x, physical_y), slot_width - 0.025, physical_height,
                                   facecolor=face, edgecolor="#94a3b8" if tail else "white",
                                   hatch="///" if tail else None))
            if cached_i is not None and not tail:
                code(x + (slot_width - 0.025) / 2, physical_y + physical_height / 2,
                     str(cached_i), size=10.2, color="white", ha="center", va="center")
            code(x + (slot_width - 0.025) / 2, 1.98, str(physical_slot),
                 size=9, ha="center", color=accent if physical_slot == slot else muted)
            if physical_slot == slot:
                ax.add_patch(Rectangle((x - 0.02, physical_y - 0.025),
                                       slot_width + 0.015, physical_height + 0.05,
                                       facecolor="none", edgecolor=accent, linewidth=2.7, zorder=5))
        code(x0 + block_size * slot_width / 2, 1.5, f"block_id={physical_block}",
             size=10.3, ha="center", color=ink)

    for group, physical_block in enumerate(block_ids):
        first = group * block_size
        length = min(block_size, num_tokens - first)
        source_x = logical_x + (first + (length - 1) / 2) * logical_step + logical_width / 2
        target_x = physical_x + physical_block * block_step + block_size * slot_width / 2
        bend = 0.16 if group == 0 else -0.12
        arrow(ax, (source_x, logical_y - 0.14), (target_x, physical_y + physical_height + 0.08),
              color=colors[group], lw=2.1, connectionstyle=f"arc3,rad={bend}")

    selected_slot_x = physical_x + block_id * block_step + offset * slot_width + (slot_width - 0.025) / 2
    code(selected_slot_x + 0.5, 3.7, f"offset={offset}", ha="center", color=accent,
         bbox=dict(facecolor="white", edgecolor="none", pad=2), zorder=6)
    arrow(ax, (selected_slot_x + 0.5, 3.57), (selected_slot_x, physical_y + physical_height + 0.04),
          color=accent, lw=1.6)
    ax.legend(handles=[Patch(facecolor="#e5e7eb", label="空闲块"),
                       Patch(facecolor="#fef3c7", edgecolor="#94a3b8", hatch="///", label="尾块未用槽位")],
              loc="lower left", bbox_to_anchor=(0.02, 0.085), ncol=2, frameon=False, fontsize=10)
    ax.text(7.05, 0.95, "彩色格内为逻辑位置 i；格下数字为槽位 slot。", fontsize=10.5, color=muted)
    code(7, 0.25,
         f"i={logical_position}  →  logical_block={logical_block}  →  block_id={block_id}, offset={offset}"
         f"  →  slot({logical_position})={slot}", ha="center", size=12, color=accent)
    save(fig, "w4_kv_addressing.png")


if __name__ == "__main__":
    allocation()
    addressing()
