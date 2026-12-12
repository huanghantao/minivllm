"""Week 4 第 3 章。用参考实现生成一次批量 decode 的读写示意图。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import C_BLUE, C_GREEN, C_ORANGE, C_PURPLE, arrow, save
from reference.cache.block_pool import BlockPool
from reference.cache.block_table import BlockTable
from reference.cache.paged_cache import PagedKVCache

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import torch


INK, MUTED, GRAY = "#192c40", "#50637a", "#e7ebf0"
BLOCK = [C_BLUE, C_GREEN, C_PURPLE]
LIGHT = ["#e6f2fb", "#e5f5e8", "#f0eafa"]
ACCENT = "#b24a00"


def example():
    pool = BlockPool(num_blocks=4, block_size=4)
    a, b = BlockTable(pool), BlockTable(pool)
    cache = PagedKVCache(num_layers=2, num_heads=1, head_dim=1,
                         num_blocks=pool.num_blocks, block_size=pool.block_size)

    def write(slots, keys, values):
        k = torch.tensor(keys, dtype=torch.float32).view(-1, 1, 1)
        v = torch.tensor(values, dtype=torch.float32).view(-1, 1, 1)
        cache.write(0, slots, k, v)

    # 先保留 A 的 5 个位置、B 的 1 个位置。A 的第二块由块池分配到块 2。
    write([a.append_slot() for _ in range(4)], [10, 11, 12, 13], [1, 2, 3, 4])
    write([b.append_slot()], [20], [8])
    write([a.append_slot()], [14], [5])
    mapping = [a.append_slot(), b.append_slot()]
    write(mapping, [15, 21], [6, 10])
    histories = [a.physical_slots(), b.physical_slots()]
    return cache, mapping, histories


def canvas(height):
    fig = plt.figure(figsize=(10, height / 75))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 750), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def label(ax, x, y, value, size=13, color=INK, *, align="center", mono=False, bold=False):
    ax.text(x, y, str(value), fontsize=size, color=color, va="center", ha=align,
            family="DejaVu Sans Mono" if mono else "sans-serif",
            weight="bold" if bold and mono else "normal")


def box(ax, x, y, w, h, face, edge="none", lw=0.8, **kwargs):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge,
                           linewidth=lw, **kwargs))


def kv_row(ax, x, y, w, block, pos, key, value):
    """一个竖列放同一行的请求内位置、K 和 V。"""
    for r, item in enumerate((pos, int(key), int(value))):
        box(ax, x, y + 29 * r, w - 1.5, 28, LIGHT[block] if r else BLOCK[block])
        label(ax, x + (w - 1.5) / 2, y + 29 * r + 14, item,
              13 if r else 12, INK if r else "white", mono=True, bold=True)


def io_map(cache, mapping, histories):
    fig, ax = canvas(473)
    size = cache.block_size
    ks, vs = (data[0].view(-1).int().tolist() for data in (cache.k_cache, cache.v_cache))
    positions = {s: f"{name}:{i}" for name, slots in zip("AB", histories)
                 for i, s in enumerate(slots)}

    def left(s):
        return 61 + s * 40 + (s // size) * 12

    label(ax, 9, 15, "write", 17, align="left", mono=True, bold=True)
    label(ax, 90, 15, f"slot_mapping = {mapping}", 14, align="left", mono=True)
    label(ax, 736, 15, "第 0 层  ·  4 个物理块，每块 4 个槽位", 13, MUTED, align="right")
    for x, name in zip((44, 104, 158, 198), ("输入行", "位置", "K", "V")):
        label(ax, x, 47, name, 12, MUTED)
    for j, s in enumerate(mapping):
        y = 72 + 33 * j
        block = s // size
        box(ax, 9, y - 15, 210, 30, LIGHT[block])
        box(ax, 9, y - 15, 4, 30, BLOCK[block])
        for x, item in zip((44, 104, 158, 198), (f"j={j}", positions[s], ks[s], vs[s])):
            label(ax, x, y, item, 13, mono=True, bold=True)
        arrow(ax, (220, y), (left(s) + 19, 138), color=BLOCK[block],
              connectionstyle="angle,angleA=0,angleB=-90,rad=9")
    for i, (face, title) in enumerate(((C_ORANGE, "本轮写入"), (LIGHT[1], "尾块未用"), (GRAY, "空闲块"))):
        y = 56 + 26 * i
        if i == 0:
            box(ax, 585, y - 8, 24, 16, "none", face, 2)
        elif i == 1:
            box(ax, 585, y - 8, 12, 16, face, C_GREEN, hatch="///")
            box(ax, 597, y - 8, 12, 16, LIGHT[2], C_PURPLE, hatch="///")
        else:
            box(ax, 585, y - 8, 24, 16, face)
        label(ax, 621, y, title, 12, MUTED, align="left")

    for y, row in zip((148, 178, 207, 236), ("slot", "位置", "K", "V")):
        label(ax, 49, y, row, 13, MUTED, align="right")
    for s in range(len(ks)):
        x, block = left(s), s // size
        label(ax, x + 19, 148, s, 13, ACCENT if s in mapping else MUTED,
              mono=True, bold=s in mapping)
        if s in positions:
            kv_row(ax, x, 164, 40, block, positions[s], ks[s], vs[s])
        elif block < len(BLOCK):
            box(ax, x, 164, 38, 86, LIGHT[block], BLOCK[block], hatch="///")
        else:
            box(ax, x, 164, 38, 86, GRAY)
        if s in mapping:
            box(ax, x - 1, 163, 40.5, 88, "none", C_ORANGE, 2.4)
    for block in range(cache.num_blocks):
        label(ax, left(block * size) + 79, 267, f"block_id={block}", 12, MUTED, mono=True)

    # A 分两段读，B 只取两个槽位。跨过连线时用白色描边保留前后关系。
    for start, end, color in ((140, 171, C_BLUE), (445, 351, C_PURPLE), (273, 612, C_GREEN)):
        ax.plot([start, end], [283, 327], color="white", lw=6, zorder=3)
        arrow(ax, (start, 283), (end, 327), color=color, lw=2)
    for name, start, slots in zip("AB", (52, 553), histories):
        k, v = cache.gather(0, slots)
        for i, s in enumerate(slots):
            x = start + i * 60
            label(ax, x + 29, 343, s, 13, MUTED, mono=True)
            kv_row(ax, x, 359, 60, s // size, positions[s], k[i].item(), v[i].item())
        label(ax, start + len(slots) * 30, 463, f"gather  ·  请求 {name} 的 {len(slots)} 行", 13)
    for y, row in zip((343, 373, 402, 431), ("slot", "位置", "K", "V")):
        for x in (43, 544):
            label(ax, x, y, row, 12, MUTED, align="right")
    save(fig, "w4_paged_cache_io.png")


def padded_batch(cache, histories):
    """对齐同一列的槽位来源、K/V 以及 mask，补齐位置没有来源槽位。"""
    k, v, mask = cache.gather_padded(0, histories)
    fig, ax = canvas(307)
    label(ax, 10, 15, "gather_padded", 16, align="left", mono=True, bold=True)
    label(ax, 735, 15, "slot 标明数据来源，灰色的补齐位置没有对应槽位", 12,
          MUTED, align="right")
    for i in range(mask.shape[1]):
        label(ax, 190 + 99 * i, 50, f"i = {i}", 13, MUTED, mono=True)
    for b, (request, slots) in enumerate(zip("AB", histories)):
        top = 67 + b * 124
        label(ax, 38, top + 44, f"请求 {request}", 14)
        label(ax, 38, top + 70, f"b={b}", 12, MUTED, mono=True)
        for r, field in enumerate(("slot", "K", "V", "mask")):
            label(ax, 130, top + r * 28 + 13, field, 12, MUTED, align="right", mono=True)
        for i, valid in enumerate(mask[b].tolist()):
            x = 141 + i * 99
            slot = slots[i] if valid else None
            values = (slot if valid else "—", int(k[b, i, 0, 0]), int(v[b, i, 0, 0]), valid)
            for r, val in enumerate(values):
                bg, ink = GRAY, MUTED
                if valid:
                    block = slot // cache.block_size
                    bg, ink = (BLOCK[block], "white") if r == 0 else (LIGHT[block], INK)
                box(ax, x, top + r * 28, 97, 26, bg)
                label(ax, x + 48.5, top + r * 28 + 13, val, 13, ink, mono=True, bold=r in (0, 3))
    save(fig, "w4_paged_cache_batch.png")


if __name__ == "__main__":
    cache, mapping, histories = example()
    io_map(cache, mapping, histories)
    padded_batch(cache, histories)
