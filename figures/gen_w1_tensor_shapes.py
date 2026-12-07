"""W1 形状专题：生成与正文、交互实验共用例子的四张静态图。"""

import pathlib
import sys

from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import C_BLUE, C_ORANGE, C_GREEN, C_RED, arrow, canvas, save

TEXT = "#263649"
MUTED = "#54657a"
BLUE_FILL = "#eaf3fc"
ORANGE_FILL = "#fff0de"
GREEN_FILL = "#eaf6ec"
IDS = [[10, 11, 12], [20, 21, 22]]


def label(ax, x, y, text, size=11, color=TEXT, weight="normal", ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color, weight=weight)


def panel(ax, x, y, w, h, title, subtitle):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.15",
        facecolor="#fbfcfe", edgecolor="#d8e1eb", linewidth=1.2,
    ))
    label(ax, x + w / 2, y + h - 0.43, title, 13, weight="bold")
    label(ax, x + w / 2, y + h - 0.91, subtitle, 10.5, color=MUTED)


def grid(ax, x, top, rows, *, sources=None, cw=0.95, ch=0.91, selected=None,
         coordinates=False, fill=None):
    """按逻辑坐标画格子，颜色始终对应原始批次，而非当前所在行。"""
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            source = sources[r][c] if sources else (r, c)
            source_row, source_col = source
            bg = fill or (BLUE_FILL if source_row == 0 else ORANGE_FILL)
            edge = C_BLUE if source_row == 0 else C_ORANGE
            linewidth = 2.5 if value == selected else 1.2
            ax.add_patch(Rectangle(
                (x + c * cw, top - (r + 1) * ch), cw - 0.06, ch - 0.06,
                facecolor=bg, edgecolor=edge, linewidth=linewidth,
            ))
            center_x = x + (c + 0.5) * cw - 0.03
            center_y = top - (r + 0.5) * ch - 0.03
            label(ax, center_x, center_y + (0.12 if coordinates else 0), str(value), 13)
            if coordinates:
                label(ax, center_x, center_y - 0.23, f"原({source_row},{source_col})", 8, MUTED)


def heading(ax, title, subtitle, top=9.6):
    label(ax, 8, top, title, 17, weight="bold")
    label(ax, 8, top - 0.52, subtitle, 11, MUTED)


def contract():
    fig, ax = canvas(w=14, h=8.8, xlim=(0, 16), ylim=(0, 10))
    heading(ax, "元素个数相同，轴的数量可以不同", "先确认每个轴表示谁，再把长度代入接口")
    cards = [
        (0.35, "标量", "torch.tensor(42)", "shape = ()", "没有轴"),
        (5.6, "一维向量", "torch.tensor([42])", "shape = (1,)", "一个轴，长度为 1"),
        (10.85, "二维输入", "torch.tensor([[42]])", "shape = (1, 1)", "两个轴，各长 1"),
    ]
    for x, title, code, shape, note in cards:
        panel(ax, x, 5.55, 4.8, 3.05, title, code)
        grid(ax, x + 1.94, 7.12, [[42]], cw=0.98, ch=0.78)
        label(ax, x + 2.4, 6.08, shape, 11.5, C_BLUE, "bold")
        label(ax, x + 2.4, 5.76, note, 9.5, MUTED)
    arrow(ax, (7.38, 7.3), (8.72, 7.3), color=C_BLUE, lw=1.2)
    label(ax, 8.97, 7.3, "轴 0", 8.5, C_BLUE)
    arrow(ax, (12.63, 7.3), (13.97, 7.3), color=C_BLUE, lw=1.2)
    label(ax, 14.22, 7.3, "轴 1", 8.5, C_BLUE)
    arrow(ax, (12.42, 7.12), (12.42, 6.35), color=C_ORANGE, lw=1.2)
    label(ax, 11.97, 6.74, "轴 0", 8.5, C_ORANGE)
    panel(ax, 0.35, 0.75, 7.5, 4.35, "一条序列，三个位置", "(B, L) = (1, 3)")
    grid(ax, 2.55, 3.55, [[42, 17, 9]], cw=1.05, ch=0.86)
    arrow(ax, (2.52, 3.73), (5.62, 3.73), color=C_BLUE)
    label(ax, 4.07, 3.97, "位置轴 L", 10, C_BLUE)
    label(ax, 4.1, 1.78, "[[42, 17, 9]]", 12)
    label(ax, 4.1, 1.17, "同一条序列里的三个 token", 10.5, MUTED)
    panel(ax, 8.15, 0.75, 7.5, 4.35, "三条序列，各一个位置", "(B, L) = (3, 1)")
    grid(ax, 11.48, 3.75, [[42], [17], [9]],
         sources=[[(0, 0)], [(0, 1)], [(0, 2)]], cw=1, ch=0.65)
    arrow(ax, (11.1, 3.75), (11.1, 1.87), color=C_ORANGE)
    label(ax, 10.1, 2.75, "批次轴 B", 10, C_ORANGE)
    label(ax, 13.53, 2.75, "[[42],\n [17],\n [9]]", 11)
    label(ax, 11.9, 1.17, "三条序列分别提供一个 token", 10.5, MUTED)
    label(ax, 8, 0.3, "模型接收 (B, L)：一条序列、本次一个 token → (1, 1) → [[next_token]]", 11, weight="bold")
    save(fig, "w1_shape_contract.png")


def indexing():
    fig, ax = canvas(w=14, h=6.9, xlim=(0, 16), ylim=(0, 8))
    heading(ax, "取到同样的数，位置轴可以保留，也可以移除", "看清整数索引与切片的区别", top=7.58)
    panel(ax, 0.3, 1.35, 4.8, 5.1, "原始输入 ids", "(B, L) = (2, 3)")
    panel(ax, 5.6, 1.35, 4.8, 5.1, "整数索引", "ids[:, -1]")
    panel(ax, 10.9, 1.35, 4.8, 5.1, "切片保留轴", "ids[:, -1:]")
    grid(ax, 1.2, 4.83, IDS, coordinates=True, selected=12)
    grid(ax, 7.05, 4.55, [[12, 22]], sources=[[(0, 2), (1, 2)]], coordinates=True)
    grid(ax, 12.82, 4.92, [[12], [22]], sources=[[(0, 2)], [(1, 2)]], coordinates=True)
    label(ax, 2.7, 2.33, "两条序列，各三个位置", 10.5)
    label(ax, 8, 3.1, "shape = (2,)", 12, C_ORANGE, "bold")
    label(ax, 8, 2.33, "只剩批次轴", 11)
    label(ax, 13.3, 2.8, "shape = (2, 1)", 12, C_GREEN, "bold")
    label(ax, 13.3, 2.14, "批次轴 + 长度为 1 的位置轴", 10)
    arrow(ax, (8, 1.05), (13.25, 1.05), color=C_GREEN,
          label="unsqueeze(1)：在第 1 轴补回长度 1")
    label(ax, 8, 0.25, "选到了哪个数，与结果还保留哪些轴，是两件都要检查的事。", 11, weight="bold")
    save(fig, "w1_shape_index.png")


def rearrange():
    fig, ax = canvas(w=14, h=7.4, xlim=(0, 16), ylim=(0, 8.6))
    heading(ax, "shape 相同，元素对应关系仍可能不同", "跟住数字 20：蓝色来自原第 0 行，橙色来自原第 1 行", top=8.17)
    for x, title, subtitle in [
        (0.3, "原始输入", "ids：shape = (2, 3)"),
        (5.6, "按原逻辑顺序重新分组", "ids.reshape(3, 2)"),
        (10.9, "交换两个轴", "ids.permute(1, 0)"),
    ]:
        panel(ax, x, 1.05, 4.8, 6.0, title, subtitle)
    grid(ax, 1.2, 5.35, IDS, coordinates=True, selected=20)
    grid(ax, 7.03, 5.35, [[10, 11], [12, 20], [21, 22]],
         sources=[[(0, 0), (0, 1)], [(0, 2), (1, 0)], [(1, 1), (1, 2)]],
         coordinates=True, selected=20)
    grid(ax, 12.33, 5.35, [[10, 20], [11, 21], [12, 22]],
         sources=[[(0, 0), (1, 0)], [(0, 1), (1, 1)], [(0, 2), (1, 2)]],
         coordinates=True, selected=20)
    label(ax, 2.7, 2.12, "20 在旧坐标 (1, 0)", 10.5)
    label(ax, 8, 1.73, "20 到了新坐标 (1, 1)", 10.5, C_ORANGE)
    label(ax, 13.3, 1.73, "20 到了新坐标 (0, 1)", 10.5, C_GREEN)
    label(ax, 8, 0.41, "换轴需要核对索引关系：(b, l) → (l, b)。只看结果的 (3, 2) 不够。", 11, weight="bold")
    save(fig, "w1_shape_rearrange.png")


def broadcasting():
    fig, ax = canvas(w=14, h=8, xlim=(0, 16), ylim=(0, 9.1))
    heading(ax, "给每条序列加一个偏移：先补对轴，再广播", "沿最右侧对齐，轴长相同或其中一个为 1，才可兼容", top=8.68)
    panel(ax, 0.3, 4.4, 7.35, 3.15, "直接使用一维偏移", "ids (2, 3) + bias (2,)")
    label(ax, 3.98, 5.98, "最右侧：3 与 2 不兼容", 13, C_RED, "bold")
    label(ax, 3.98, 5.1, "bias 没有说明“每条序列一个值”的方向", 10.4, MUTED)
    panel(ax, 8.2, 4.4, 7.5, 3.15, "补上位置轴", "ids (2, 3) + bias[:, None] (2, 1)")
    label(ax, 11.95, 5.98, "3 与 1 兼容；2 与 2 相等", 13, C_GREEN, "bold")
    label(ax, 11.95, 5.1, "每条序列的一个偏移，应用于三个位置", 10.4, MUTED)
    grid(ax, 0.8, 3.8, IDS, cw=0.94, ch=0.85)
    label(ax, 2.2, 1.65, "ids：(2, 3)", 11)
    label(ax, 4.0, 2.96, "+", 19)
    grid(ax, 4.6, 3.8, [[100], [200]], cw=1.05, ch=0.85, fill=GREEN_FILL)
    label(ax, 5.1, 1.65, "偏移：(2, 1)", 11)
    arrow(ax, (5.92, 2.96), (7.25, 2.96), color=C_GREEN)
    grid(ax, 7.55, 3.8, [[100, 100, 100], [200, 200, 200]], cw=1.03, ch=0.85, fill=GREEN_FILL)
    label(ax, 9.05, 1.65, "逻辑上沿位置轴扩展", 10.7)
    arrow(ax, (10.85, 2.96), (11.65, 2.96), color=C_GREEN)
    label(ax, 11.25, 4.03, "与 ids 相加", 9.8, C_GREEN)
    grid(ax, 11.85, 3.8, [[110, 111, 112], [220, 221, 222]], cw=1.12, ch=0.85)
    label(ax, 13.5, 1.65, "结果：(2, 3)", 11)
    label(ax, 8, 0.85, "图中重复列出偏移是为了展示对应关系；广播不要求预先复制出整张偏移表。", 10.6, MUTED)
    label(ax, 8, 0.32, "长度为 1 的轴保留了“沿哪个方向共享”的信息。", 11.5, weight="bold")
    save(fig, "w1_shape_broadcast.png")


def main():
    contract()
    indexing()
    rearrange()
    broadcasting()


if __name__ == "__main__":
    main()
