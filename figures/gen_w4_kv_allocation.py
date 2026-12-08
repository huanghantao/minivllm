"""W4：连续区间与固定块分配、逻辑位置到 KV cache 槽位的映射。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import (
    C_BLUE, C_GRAY, C_GREEN, C_ORANGE, C_PURPLE, C_RED, arrow, save,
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
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    colors = [C_BLUE, C_GREEN, C_PURPLE]
    logical_x, logical_step = 0.65, 0.95
    physical_x, block_step, slot_width = 0.45, 1.57, 0.34

    ax.text(0.45, 7.15, "逻辑序列：L = 10，block_size = 4", fontsize=14)
    for i in range(10):
        x = logical_x + i * logical_step
        ax.add_patch(Rectangle((x, 5.85), 0.84, 0.78, facecolor=colors[i // 4]))
        ax.text(x + 0.42, 6.24, str(i), ha="center", va="center", color="white", fontsize=12)
    for j, (start, length) in enumerate(((0, 4), (4, 4), (8, 2))):
        center = logical_x + (start + (length - 1) / 2) * logical_step + 0.42
        ax.text(center, 6.82, f"逻辑块 {j}", ha="center", fontsize=10, color=colors[j])

    ax.text(12, 6.65, "block_ids", ha="center", fontsize=12)
    ax.text(12, 5.7, "0 → 3\n1 → 7\n2 → 1", ha="center", va="center", fontsize=12,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor=C_GRAY))

    ax.text(0.45, 3.65, "池内存储", fontsize=13)
    block_to_logical = {3: 0, 7: 1, 1: 2}
    for block_id in range(8):
        x0 = physical_x + block_id * block_step
        logical_block = block_to_logical.get(block_id)
        for offset in range(4):
            token = logical_block * 4 + offset if logical_block is not None else None
            is_tail = token is not None and token >= 10
            face = "#e5e7eb" if token is None else ("#fef3c7" if is_tail else colors[logical_block])
            ax.add_patch(Rectangle((x0 + offset * slot_width, 2.15), slot_width - 0.02, 0.85,
                                   facecolor=face, edgecolor="#94a3b8" if is_tail else "white",
                                   hatch="///" if is_tail else None))
            if token is not None and not is_tail:
                ax.text(x0 + (offset + 0.5) * slot_width, 2.57, str(token),
                        ha="center", va="center", color="white", fontsize=10)
        ax.text(x0 + 2 * slot_width, 1.83, f"物理块 {block_id}", ha="center", fontsize=10)
        ax.text(x0 + 2 * slot_width, 1.48, f"槽位 {block_id * 4}～{block_id * 4 + 3}",
                ha="center", fontsize=9, color="#475569")

    for j, (start, length, block_id, rad) in enumerate(((0, 4, 3, -0.12), (4, 4, 7, 0.1), (8, 2, 1, 0.18))):
        x1 = logical_x + (start + (length - 1) / 2) * logical_step + 0.42
        x2 = physical_x + block_id * block_step + 2 * slot_width
        arrow(ax, (x1, 5.68), (x2, 3.05), color=colors[j], lw=2,
              connectionstyle=f"arc3,rad={rad}")

    ax.legend(handles=[Patch(facecolor="#e5e7eb", label="空闲块，可分给其他请求"),
                       Patch(facecolor="#fef3c7", edgecolor="#94a3b8", hatch="///",
                             label="本请求尾块未使用槽位（2 个）")],
              loc="lower center", bbox_to_anchor=(0.5, 0.09), ncol=2, frameon=False, fontsize=10)
    ax.text(7, 0.35, "按逻辑顺序读取槽位：[12, 13, 14, 15, 28, 29, 30, 31, 4, 5]",
            ha="center", fontsize=12, color="#334155")
    save(fig, "w4_kv_addressing.png")


if __name__ == "__main__":
    allocation()
    addressing()
