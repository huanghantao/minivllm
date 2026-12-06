"""W3：用具体数字展示 torch.cat 的拼接轴，以及 KV 为什么沿 dim=2 拼接。"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from figures._common import C_BLUE, C_GRAY, arrow, canvas, save

import matplotlib.pyplot as plt
import torch


OLD = "#eef0f3"
NEW = "#e7f2fc"
RULE = "#c9cfd6"


def matrix(ax, values, x, top, colors, cw=.65, ch=.58):
    for r, row in enumerate(values):
        for c, value in enumerate(row):
            color = colors(r, c)
            ax.add_patch(plt.Rectangle((x + c * cw, top - (r + 1) * ch), cw, ch,
                                       facecolor=color, edgecolor=RULE, lw=1))
            ax.text(x + (c + .5) * cw, top - (r + .5) * ch, str(value),
                    ha="center", va="center", fontsize=13)


def cat_2d():
    a = torch.tensor([[1, 2], [3, 4]])
    b = torch.tensor([[5, 6], [7, 8]])
    rows = torch.cat([a, b], dim=0)
    cols = torch.cat([a, b], dim=1)
    fig, ax = canvas(w=12, h=7.8, xlim=(0, 15), ylim=(0, 10))
    ax.text(.25, 9.65, "同样的两张表，dim 决定哪条轴变长", fontsize=16)
    for dim, y, result in [(0, 8.55, rows), (1, 4.35, cols)]:
        description = "行数增加：2 行 + 2 行，得到 4 行 2 列" if dim == 0 else "列数增加：2 列 + 2 列，得到 2 行 4 列"
        ax.text(.3, y, f"dim={dim} · {description}", fontsize=12)
        top = y - .88
        for name, values, x, fill in [("a", a, .8, OLD), ("b", b, 3.25, NEW)]:
            ax.text(x + .65, top + .35, f"{name} · (2, 2)", ha="center", fontsize=11)
            matrix(ax, values.tolist(), x, top, lambda r, c, fill=fill: fill)
        ax.text(7.3, top - .25, f"torch.cat([a, b], dim={dim})", ha="center", fontsize=11)
        arrow(ax, (5.25, top - .65), (9.35, top - .65), color=C_BLUE)
        shape = tuple(result.shape)
        ax.text(9.65 + result.shape[1] * .65 / 2, top + .35, f"结果 · {shape}", ha="center", fontsize=11)
        matrix(ax, result.tolist(), 9.65, top,
               (lambda r, c: OLD if r < 2 else NEW) if dim == 0 else
               (lambda r, c: OLD if c < 2 else NEW))
        if dim == 0:
            arrow(ax, (9.22, top - .08), (9.22, top - 2.25), color=C_BLUE)
            ax.text(8.95, top - 1.65, "行轴", ha="right", fontsize=10, color=C_BLUE)
        else:
            arrow(ax, (9.7, top - 1.5), (12.2, top - 1.5), color=C_BLUE)
            ax.text(10.95, top - 1.9, "列轴", ha="center", fontsize=10, color=C_BLUE)
    ax.text(.3, .35, "轴编号从 0 开始：二维表的 shape = (行数, 列数)。选中的那一项长度累加，其他项保持不变。", fontsize=11)
    save(fig, "w3_cat_dim_2d.png", dpi=180)


def token_table(ax, rows, words, x, top, fresh_start, offset=0):
    for i, (values, word) in enumerate(zip(rows, words)):
        y = top - i * .65
        ax.text(x, y - .28, f"{i + offset} · {word}", fontsize=11, va="center")
        ax.add_patch(plt.Rectangle((x + .9, y - .57), 1.55, .57,
                                   facecolor=NEW if i >= fresh_start else OLD,
                                   edgecolor=C_BLUE if i >= fresh_start else RULE, lw=1))
        ax.text(x + 1.675, y - .285, f"[{values[0]}, {values[1]}]",
                ha="center", va="center", fontsize=12)


def cat_kv():
    old_k = torch.tensor([[8, 3], [9, 4], [7, 2]]).reshape(1, 1, 3, 2)
    new_k = torch.tensor([[8, 3]]).reshape(1, 1, 1, 2)
    all_k = torch.cat([old_k, new_k], dim=2)
    assert all_k.shape == (1, 1, 4, 2)
    assert torch.equal(all_k[:, :, :3], old_k)
    assert torch.equal(all_k[:, :, 3:], new_k)
    fig, ax = canvas(w=12, h=7, xlim=(0, 14), ylim=(0, 8.5))
    ax.text(.25, 8.1, "K/V 的 dim=2：把新词接在序列 S 的后面", fontsize=16)
    for i, (name, content) in enumerate([("B", "句子数"), ("H", "头数"), ("S", "词数"), ("D", "每个向量的分量数")]):
        x = .65 + i * 3.25
        fill = NEW if i == 2 else OLD
        ax.add_patch(plt.Rectangle((x, 6.8), 2.8, .73, facecolor=fill, edgecolor=RULE, lw=1))
        ax.text(x + 1.4, 7.29, f"shape[{i}] · {name}", ha="center", fontsize=11)
        ax.text(x + 1.4, 6.98, content, ha="center", fontsize=10)
    ax.text(.65, 6.27, "固定 batch=0、head=0，展开各位置的 K：", fontsize=11, color=C_GRAY)
    for x, title, shape in [(.6, "历史 old_k", "(1, 1, 3, 2)"), (4.85, "新词 new_k", "(1, 1, 1, 2)"), (9.4, "拼接后的 all_k", "(1, 1, 4, 2)")]:
        ax.text(x, 5.65, title, fontsize=12)
        ax.text(x, 5.19, shape, fontsize=11, color=C_BLUE if x > 9 else C_GRAY)
    token_table(ax, old_k[0, 0].tolist(), ["巴", "黎", "是"], .6, 4.75, fresh_start=3)
    token_table(ax, new_k[0, 0].tolist(), ["法"], 4.85, 4.75, fresh_start=0, offset=3)
    token_table(ax, all_k[0, 0].tolist(), ["巴", "黎", "是", "法"], 9.4, 4.75, fresh_start=3)
    ax.plot([7.65, 8.35, 8.35], [4.46, 4.46, 2.515], color=C_BLUE, lw=1.7)
    arrow(ax, (8.35, 2.515), (9.0, 2.515), color=C_BLUE)
    ax.text(6.05, 3.3, "torch.cat([old_k, new_k], dim=2)", ha="center", fontsize=11)
    ax.text(6.05, 2.83, "S 从 3 变成 3+1=4", ha="center", fontsize=12, color=C_BLUE)
    ax.text(.6, 1.63, "完整形状：(B, H, S, D) = (1, 1, 3, 2) 变为 (1, 1, 4, 2)，只增加 S。", fontsize=11)
    ax.text(.6, 1.02, "图中显示的是固定 B、H 后的 (S, D) 小表；它的行轴，对应原四维张量的 dim=2。", fontsize=11)
    ax.text(.6, .42, "每个词的 K 向量保持原值，旧词在前，新词在后；V 按相同的轴拼接。", fontsize=11)
    save(fig, "w3_cat_dim_kv.png", dpi=180)


if __name__ == "__main__":
    cat_2d()
    cat_kv()
