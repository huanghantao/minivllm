"""多头注意力：与 multihead-lab.html 相同的小矩阵和默认两头配置。"""

import pathlib
import sys

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import C_BLUE, C_ORANGE, C_PURPLE, arrow, canvas, save  # noqa: E402


WORDS = ["我", "爱", "吃"]
QKV = {
    "Q": np.array([[1, 0, 1, 0, 1, 0], [0, 1, 1, 1, 0, 1], [1, 1, 0, 0, 1, 1]]),
    "K": np.array([[1, 0, 0, 1, 1, 0], [0, 1, 0, 0, 1, 1], [1, 1, 1, 1, 0, 1]]),
    "V": np.array([[1, 2, 0, 4, 0, 2], [0, 1, 3, 0, 3, 1], [2, 0, 1, 1, 2, 4]]),
}
COLORS = [C_BLUE, C_ORANGE]
FILLS = ["#eaf3ff", "#fff0e3"]
TEXT = "#263448"


def fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def panel(ax, x, y, w, h, title):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.07", linewidth=1.1,
        facecolor="#fcfdff", edgecolor="#d0dbe7", zorder=1,
    ))
    ax.text(x + .18, y + h - .18, title, va="top", fontsize=12,
            fontweight="bold", color=TEXT)


def matrix(ax, x, y, values, title, head=None, cw=.6, ch=.5, col_labels=None,
           row_labels=None, selected_row=2, fontsize=11, mask=False):
    """x、y 是表格左下角；按行展示的顺序与正文、网页一致。"""
    rows, cols = values.shape
    ax.text(x, y + rows * ch + .44, title, fontsize=11, color=TEXT, fontweight="bold")
    for r in range(rows):
        cy = y + (rows - r - 1) * ch
        if row_labels:
            ax.text(x - .1, cy + ch / 2, row_labels[r], ha="right", va="center",
                    fontsize=10, color=TEXT)
        for c in range(cols):
            h = head if head is not None else c // 3
            future = mask and c > r
            fill = "#f1f3f6" if future else FILLS[h]
            edge = "#ccd5e0" if future else COLORS[h]
            ax.add_patch(Rectangle((x + c * cw, cy), cw, ch,
                                   facecolor=fill, edgecolor="white", linewidth=1.5, zorder=2))
            ax.text(x + (c + .5) * cw, cy + ch / 2, fmt(values[r, c]),
                    ha="center", va="center", fontsize=fontsize, color=TEXT, zorder=3)
            if r == selected_row:
                ax.plot([x + c * cw, x + (c + 1) * cw], [cy, cy],
                        color=edge, linewidth=2.2, zorder=4)
    if col_labels:
        for c, label in enumerate(col_labels):
            ax.text(x + (c + .5) * cw, y + rows * ch + .1, label,
                    ha="center", fontsize=9, color="#5c6e83")


def attention_heads():
    heads = []
    for h in range(2):
        q, k, v = [QKV[kind][:, h * 3:(h + 1) * 3] for kind in ("Q", "K", "V")]
        scores = q @ k.T / np.sqrt(3)
        scores[np.triu_indices(3, k=1)] = -np.inf
        exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights = exp / exp.sum(axis=-1, keepdims=True)
        heads.append((q, k, v, weights, weights @ v))
    return heads


def main():
    heads = attention_heads()
    merged = np.concatenate([head[4] for head in heads], axis=-1)
    fig, ax = canvas(w=17, h=12.8, xlim=(0, 18), ylim=(0, 13.5))
    ax.text(.35, 13.16, "多头注意力：分特征、各头计算、按词拼回", fontsize=20,
            fontweight="bold", color=TEXT)
    ax.text(.35, 12.69, "B = 1 句 · L = 3 词 · E = 6 维 · H = 2 头 · D = 3 维    |    蓝色：头 0    橙色：头 1",
            fontsize=12, color="#526579")

    panel(ax, .4, 8.6, 5.3, 3.65, "投影结果 Q：每行是一个词")
    matrix(ax, 1.0, 9.35, QKV["Q"], "(B, L, E) = (1, 3, 6)", cw=.66, ch=.58,
           row_labels=WORDS, col_labels=[f"d{i}" for i in range(6)])
    ax.text(.66, 8.82, "K、V 也各有一张 3×6 的表，按相同方式拆头。", fontsize=10, color=TEXT)

    panel(ax, 6.1, 8.6, 5.45, 3.65, "view：先给每个词分两组")
    ax.text(6.38, 11.48, "(B, L, H, D) = (1, 3, 2, 3)", fontsize=11, color=TEXT)
    for t, word in enumerate(WORDS):
        y = 10.64 - t * .7
        ax.text(6.45, y + .24, word, va="center", fontsize=11, color=TEXT)
        for h in range(2):
            x = 6.9 + h * 2.12
            ax.add_patch(FancyBboxPatch((x, y), 1.93, .49, boxstyle="round,pad=0.03",
                                       facecolor=FILLS[h], edgecolor=COLORS[h]))
            ax.text(x + .965, y + .245, str(QKV["Q"][t, h * 3:(h + 1) * 3].tolist()),
                    ha="center", va="center", fontsize=11, color=TEXT)
    ax.text(6.95, 8.83, "头 0：原特征 d0–d2        头 1：原特征 d3–d5", fontsize=10, color=TEXT)

    panel(ax, 11.95, 8.6, 5.65, 3.65, "transpose(1, 2)：换成按头读取")
    matrix(ax, 12.55, 9.35, heads[0][0], "Q_0 · (L, D)", head=0, cw=.57, ch=.58,
           row_labels=WORDS)
    matrix(ax, 15.18, 9.35, heads[1][0], "Q_1 · (L, D)", head=1, cw=.57, ch=.58,
           row_labels=WORDS)
    ax.text(12.18, 8.83, "(B, H, L, D) = (1, 2, 3, 3)；每个头都有全部三个词。", fontsize=10, color=TEXT)
    arrow(ax, (5.74, 10.3), (6.02, 10.3))
    arrow(ax, (11.59, 10.3), (11.88, 10.3))

    for h, (_, _, v, weights, out) in enumerate(heads):
        px = .4 + h * 8.95
        panel(ax, px, 4.45, 8.25, 3.7, f"头 {h} 独立计算：Q_{h}、K_{h}、V_{h} 只在本头内配对")
        ax.text(px + .2, 7.25, f"A_{h} = softmax(Q_{h} K_{h}^T / √3 + 因果掩码)", fontsize=11, color=TEXT)
        for dx, values, title, masked in [(.55, weights, f"A_{h} · 3×3", True),
                                           (3.15, v, f"V_{h} · 3×3", False),
                                           (5.8, out, f"O_{h} · 3×3", False)]:
            matrix(ax, px + dx, 4.94, values, title, head=h, cw=.66, ch=.52,
                   row_labels=WORDS, fontsize=10.5, mask=masked)
        ax.text(px + 2.69, 5.7, "×", fontsize=20, ha="center", color=TEXT)
        ax.text(px + 5.29, 5.7, "=", fontsize=20, ha="center", color=TEXT)
        ax.text(px + .22, 4.62, "下划线跟踪“吃”这一行；因果掩码使右上方未来位置的权重为 0。", fontsize=9.6, color=TEXT)

    panel(ax, .4, .45, 17.2, 3.6, "合头：transpose(1, 2) 后 reshape(1, 3, 6)，同一个词的两份结果接在一起")
    matrix(ax, 1.0, 1.1, merged, "C · (B, L, E) = (1, 3, 6)", cw=.9, ch=.58,
           row_labels=WORDS, col_labels=[f"d{i}" for i in range(6)])
    ax.text(7.25, 3.05, "“吃”的两份三维输出", fontsize=12, fontweight="bold", color=TEXT)
    ax.text(7.25, 2.55, "头 0 ≈ [1.21, 0.79, 1.26]", fontsize=12, color=C_BLUE)
    ax.text(11.25, 2.55, "头 1 ≈ [1.32, 1.94, 2.06]", fontsize=12, color=C_ORANGE)
    ax.text(7.25, 1.98, "拼接后：一行六维；词的位置与行数保持不变。", fontsize=12, color=TEXT)
    ax.text(7.25, 1.36, "o_proj：Y = C W_o^T → (1, 3, 6)", fontsize=13, color=C_PURPLE,
            fontweight="bold")
    ax.text(7.25, .88, "投影再混合各头特征，得到多头注意力模块的输出。", fontsize=11, color=TEXT)
    ax.text(.4, .03, "教学小矩阵；显示值保留两位小数。Q/K/V 完整数值与逐格计算见正文和交互实验。", fontsize=10,
            color="#526579")
    save(fig, "w2_multihead_split_merge.png", dpi=160)


if __name__ == "__main__":
    main()
