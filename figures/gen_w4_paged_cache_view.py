"""Week 4 第 3 章。用同一份 K 展示按块寻址和按槽位寻址。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import C_ORANGE, C_PURPLE, save
from figures.gen_w4_paged_cache import ACCENT, GRAY, INK, LIGHT, MUTED, box, canvas, label
from reference.cache.paged_cache import PagedKVCache


def cache_view():
    cache = PagedKVCache(num_layers=2, num_heads=4, head_dim=8, num_blocks=4, block_size=4)
    layer_k = cache.k_cache[0]
    flat_k = layer_k.view(-1, cache.num_heads, cache.head_dim)
    slot = 9
    block, offset = divmod(slot, cache.block_size)
    flat_k[slot, 0, 0] = 15
    token_k = layer_k[block, offset]
    assert token_k.data_ptr() == flat_k[slot].data_ptr()

    fig, ax = canvas(325)
    fills = [*LIGHT, GRAY]

    def address(x, y, width, s):
        selected = s == slot
        face = C_PURPLE if selected else fills[s // cache.block_size]
        box(ax, x, y, width, 32, face)
        if selected:
            box(ax, x, y, width, 32, "none", C_ORANGE, 2)
        label(ax, x + width / 2, y + 16, s, 14, "white" if selected else INK,
              mono=True, bold=selected)

    # 两种布局中，格内的数字都表示槽位号。仅右上角的表展示 K 的值。
    label(ax, 9, 20, f"layer_k[{block}, {offset}]", 16, align="left", mono=True, bold=True)
    label(ax, 315, 20, "格内是槽位号", 13, MUTED, align="right")
    label(ax, 39, 57, "偏移", 12, MUTED)
    for col in range(cache.block_size):
        label(ax, 102 + col * 61, 57, col, 13, MUTED, mono=True)
    for row in range(cache.num_blocks):
        label(ax, 39, 90 + row * 36, f"块 {row}", 13, MUTED)
        for col in range(cache.block_size):
            address(73 + col * 61, 74 + row * 36, 57, row * cache.block_size + col)

    ax.plot([345, 345], [8, 215], color=GRAY, lw=1.2)
    label(ax, 374, 20, f"槽位 {slot} 里的 K", 15, ACCENT, align="left")
    label(ax, 738, 20, "4 个头，每个头 8 个数", 13, MUTED, align="right")
    label(ax, 400, 57, "分量", 12, MUTED)
    for col in range(cache.head_dim):
        label(ax, 453 + col * 38, 57, col, 13, MUTED, mono=True)
    for head, values in enumerate(token_k.int().tolist()):
        label(ax, 400, 90 + head * 36, f"头 {head}", 13, MUTED)
        for col, value in enumerate(values):
            x, y = 436 + col * 38, 74 + head * 36
            box(ax, x, y, 34, 32, "#ffeed9" if value else LIGHT[block])
            label(ax, x + 17, y + 16, value, 13, ACCENT if value else MUTED,
                  mono=True, bold=bool(value))
    box(ax, 434, 72, 304, 144, "none", C_ORANGE, 1.6)

    ax.plot([9, 739], [233, 233], color=GRAY, lw=1.2)
    label(ax, 9, 258, f"flat_k[{slot}]", 16, align="left", mono=True, bold=True)
    label(ax, 321, 258, "view 合并前两维", 13, MUTED)
    shapes = f"{tuple(layer_k.shape)} → {tuple(flat_k.shape)}"
    label(ax, 738, 258, shapes, 13, MUTED, align="right", mono=True)
    for s in range(len(flat_k)):
        address(10 + s * 45 + (s // cache.block_size) * 4, 282, 41, s)

    save(fig, "w4_paged_cache_view.png")


if __name__ == "__main__":
    cache_view()
