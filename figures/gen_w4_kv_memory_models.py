"""W4：同一请求需求在按需映射、设备预分配与共享块池中的容量关系。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import C_BLUE, C_GREEN, C_PURPLE, C_RED, save

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle


COLORS = {"A": C_BLUE, "B": C_GREEN, "C": C_PURPLE}


def cell(ax, index, face, label="", edge="white", hatch=None, dashed=False):
    ax.add_patch(Rectangle(
        (index, 0), 0.96, 0.8,
        facecolor=face, edgecolor=edge, linewidth=1.0,
        hatch=hatch, linestyle="--" if dashed else "-",
    ))
    if label:
        ax.text(index + 0.48, 0.4, label, ha="center", va="center",
                color="white" if label in COLORS else "#475569", fontsize=11)


def memory_models():
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 8.5))

    ax = axes[0]
    ax.set_title("CPU 按需映射：三个请求各保留 4 GiB 地址，当前各写入 1 GiB", loc="left", fontsize=13, pad=14)
    for request_index, request in enumerate("ABC"):
        start = request_index * 4
        for offset in range(4):
            if offset == 0:
                cell(ax, start + offset, COLORS[request], request)
            else:
                cell(ax, start + offset, "white", edge="#94a3b8", dashed=True)
        ax.text(start + 1.98, -0.2, f"{request}：4 GiB 虚拟地址", ha="center", va="top", fontsize=10)
    ax.text(0, -0.76, "虚拟地址共 12 GiB；彩色部分有有效数据，物理存储约需 3 GiB。", fontsize=11, color="#334155")

    ax = axes[1]
    ax.set_title("普通 GPU 缓冲区预分配：每请求上限对应的存储随缓冲区分配", loc="left", fontsize=13, pad=14)
    for request_index, request in enumerate("AB"):
        start = request_index * 4
        for offset in range(4):
            cell(ax, start + offset,
                 COLORS[request] if offset == 0 else to_rgba(COLORS[request], 0.18),
                 request if offset == 0 else "",
                 edge="white" if offset == 0 else to_rgba(COLORS[request], 0.6),
                 hatch=None if offset == 0 else "//")
        ax.text(start + 1.98, -0.2, f"已分配给 {request}：4 GiB", ha="center", va="top", fontsize=10)
    for offset in range(4):
        cell(ax, 8 + offset, "#fff7f7", edge=C_RED, dashed=True)
    ax.text(9.98, 0.4, "C 的申请：未分配", ha="center", va="center", fontsize=11, color=C_RED,
            bbox=dict(facecolor="#fff7f7", edgecolor="none", pad=2))
    ax.plot([7.98, 7.98], [-0.08, 1.14], color=C_RED, linewidth=1.6)
    ax.text(7.78, 1.24, "8 GiB 预算边界", ha="right", fontsize=10, color=C_RED)
    ax.text(0, -0.76, "A、B 的未写入容量仍属于各自缓冲区；预算已用完，无法再提供 C 的 4 GiB。", fontsize=11, color=C_RED)

    ax = axes[2]
    ax.set_title("共享 KV 块池：先建立 8 GiB 池，再按当前需求把块分给请求", loc="left", fontsize=13, pad=14)
    for index, request in enumerate("ABC"):
        cell(ax, index, COLORS[request], request)
    for index in range(3, 8):
        cell(ax, index, "#e5e7eb", "空闲")
    ax.text(1.48, -0.2, "请求共取得约 3 GiB", ha="center", va="top", fontsize=10)
    ax.text(5.48, -0.2, "池内约 5 GiB 可复用", ha="center", va="top", fontsize=10)
    ax.text(10, 0.4, "池的张量容量\n仍为 8 GiB", ha="center", va="center", fontsize=12,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor="#cbd5e1"))
    ax.text(0, -0.76, "池内空闲块仍由进程持有，可供其他请求或后续增长使用。", fontsize=11, color="#334155")

    for ax in axes:
        ax.set_xlim(-0.15, 12.25)
        ax.set_ylim(-1.02, 1.45)
        ax.axis("off")

    fig.suptitle("同一需求：3 个请求，上限各 4 GiB，当前有效 K/V 各 1 GiB", fontsize=15, y=0.995)
    fig.text(0.5, 0.94, "每格表示 1 GiB 容量，不代表实际页／块大小；忽略权重、工作区与粒度开销。",
             ha="center", fontsize=11, color="#475569")
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=1.8)
    save(fig, "w4_kv_memory_models.png")


if __name__ == "__main__":
    memory_models()
