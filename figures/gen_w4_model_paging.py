"""Week 4 第 4～6 章。用同一个 CPU 模型复现双请求、单请求对拍与块的复用。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch

from figures._common import C_BLUE, C_GREEN, C_ORANGE, C_PURPLE, arrow, save
from figures.gen_w4_paged_cache import ACCENT, GRAY, INK, LIGHT, MUTED, box, canvas, label
from reference.cache.block_pool import BlockPool
from reference.cache.block_table import BlockTable
from reference.cache.paged_cache import PagedKVCache
from reference.generate import generate_with_cache
from reference.model.transformer import MiniConfig, MiniTransformer


PROMPT = [3, 1, 4]
WARM = "#fff2df"
SOFT = "#f3f6f9"
TEAL = "#097d80"


def make_model():
    # 与 tests/conftest.py 的 mini_model 一致，CPU 上使用相同初始权重。
    torch.manual_seed(0)
    config = MiniConfig(vocab_size=64, hidden_size=32, num_layers=2,
                        num_heads=4, max_seq_len=64)
    return MiniTransformer(config).eval()


def cache_for(model, pool):
    c = model.config
    return PagedKVCache(c.num_layers, c.num_heads, c.head_dim,
                        pool.num_blocks, pool.block_size)


def batch_example(model):
    pool = BlockPool(num_blocks=4, block_size=4)
    cache = cache_for(model, pool)
    a, b = BlockTable(pool), BlockTable(pool)

    def start(bt, prompt):
        slots = [bt.append_slot() for _ in prompt]
        logits = model.prefill(torch.tensor(prompt), cache, slots, bt)
        return logits.argmax().item()

    def step(tables, tokens):
        slots = [t.append_slot() for t in tables]
        pos = [t.num_tokens - 1 for t in tables]
        logits = model.decode_batch(torch.tensor(tokens), torch.tensor(pos),
                                    cache, slots, tables)
        return logits.argmax(-1).tolist()

    a1 = start(a, PROMPT)
    a2, = step([a], [a1])
    b1 = start(b, [7])
    a3, = step([a], [a2])
    sampled = step([a, b], [a3, b1])
    tokens = [PROMPT + [a1, a2, a3], [7, b1]]
    slots = [a.physical_slots(), b.physical_slots()]
    _, _, mask = cache.gather_padded(0, slots)
    assert slots == [[0, 1, 2, 3, 8, 9], [4, 5]]
    assert tokens == [[3, 1, 4, 36, 56, 52], [7, 43]] and sampled == [57, 38]
    return a, b, tokens, slots, mask.tolist(), sampled


def model_batch(tokens, slots, mask, sampled):
    fig, ax = canvas(341)
    label(ax, 9, 17, "decode_batch", 17, align="left", mono=True, bold=True)
    label(ax, 738, 17, "同一行属于同一请求，橙框标出本轮写入的 K/V", 13, MUTED, align="right")
    for x, text in [(118, "模型输入"), (467, "每个 query 可读取的 K/V"), (699, "预测 ID")]:
        label(ax, x, 57, text, 14)
    for i in range(6):
        label(ax, 349 + i * 47, 86, f"i={i}", 12, MUTED, mono=True)
    label(ax, 699, 86, "argmax", 12, MUTED, mono=True)
    for j, (ids, row, valid, pred) in enumerate(zip(tokens, slots, mask, sampled)):
        y = 100 + j * 126
        face, ink = (LIGHT[2], C_PURPLE) if j == 0 else (LIGHT[1], C_GREEN)
        box(ax, 8, y, 44, 99, ink)
        label(ax, 30, y + 34, "AB"[j], 19, "white", mono=True, bold=True)
        label(ax, 30, y + 63, f"j={j}", 12, "white", mono=True)
        for r, (field, val) in enumerate(zip(("token_ids", "positions", "slot_mapping"),
                                             (ids[-1], len(ids) - 1, row[-1]))):
            yr = y + r * 34
            box(ax, 53, yr, 144, 31, SOFT)
            box(ax, 199, yr, 39, 31, face)
            label(ax, 61, yr + 16, f"{field}[{j}]", 12, align="left", mono=True)
            label(ax, 218, yr + 16, val, 15, mono=True, bold=True)
        arrow(ax, (239, y + 50), (267, y + 50), color=ink)
        for r, text in enumerate(("ID", "slot", "mask")):
            label(ax, 318, y + 16 + r * 34, text, 12, MUTED, align="right", mono=True)
        for i, ok in enumerate(valid):
            x = 326 + 47 * i
            bg = LIGHT[row[i] // 4] if ok else GRAY
            fields = (ids[i] if ok else "—", row[i] if ok else "—", ok)
            for r, val in enumerate(fields):
                box(ax, x, y + r * 34, 45, 31, bg)
                label(ax, x + 22, y + r * 34 + 16, val, 12 if r == 2 else 14,
                      INK if ok else MUTED, mono=True, bold=ok)
            if i == len(row) - 1:
                box(ax, x, y, 45, 99, "none", C_ORANGE, 2.2)
        arrow(ax, (614, y + 50), (652, y + 50), color=ink)
        box(ax, 657, y + 19, 83, 62, face)
        label(ax, 698, y + 50, pred, 24, mono=True, bold=True)
    save(fig, "w4_model_batch.png")


def generation_test(model):
    """单请求用 8 块池。记录每次前向结束时已写入的输入，和接着采样出的 ID。"""
    pool = BlockPool(num_blocks=8, block_size=4)
    cache = cache_for(model, pool)
    bt = BlockTable(pool)
    expected = generate_with_cache(model, torch.tensor([PROMPT]), 6)[0, len(PROMPT):]
    timeline = []
    ids = list(PROMPT)
    for step in range(6):
        if step == 0:
            written = [bt.append_slot() for _ in PROMPT]
            logits = model.prefill(torch.tensor(ids), cache, written, bt)
        else:
            written = [bt.append_slot()]
            logits = model.decode_batch(torch.tensor([ids[-1]]),
                                        torch.tensor([bt.num_tokens - 1]),
                                        cache, written, [bt])[0]
        pred = logits.argmax().item()
        assert pred == expected[step].item()
        timeline.append((dict(zip(bt.physical_slots(), ids)), written, pred))
        ids.append(pred)

    fig, ax = canvas(397)
    label(ax, 12, 16, "格内 ID 标明 K/V 的来源，橙框表示本次写入", 14, align="left")
    label(ax, 738, 16, "右侧两列对比刚选出的下一个 token ID", 13, MUTED, align="right")
    label(ax, 48, 62, "调用", 13, MUTED)
    for block, color in [(0, C_BLUE), (1, C_GREEN)]:
        x = 100 + block * 215
        box(ax, x, 43, 205, 28, color)
        label(ax, x + 102, 57, f"block_id = {block}", 13, "white", mono=True)
    label(ax, 48, 86, "slot", 12, MUTED, mono=True)
    for s in range(8):
        label(ax, 125 + 52 * s + 7 * (s // 4), 86, s, 12, MUTED, mono=True)
    for x, title, sub in [(564, "缓存长度", "KV"), (646, "连续缓存", "expected"), (714, "分页", "got")]:
        label(ax, x, 57, title, 13)
        label(ax, x, 86, sub, 12, MUTED, mono=True)
    for step, (cells, written, pred) in enumerate(timeline):
        y = 100 + 42 * step
        label(ax, 48, y + 18, f"decode {step}" if step else "prefill", 13,
              ACCENT if step == 2 else INK, mono=True, bold=step == 2)
        for s in range(8):
            x = 100 + 52 * s + 7 * (s // 4)
            box(ax, x, y, 49, 36, LIGHT[s // 4] if s in cells else SOFT)
            if s in cells:
                label(ax, x + 24, y + 18, cells[s], 14, mono=True, bold=True)
            if s in written:
                box(ax, x, y, 49, 36, "none", C_ORANGE, 2.1)
        label(ax, 564, y + 18, len(cells), 14, MUTED, mono=True)
        box(ax, 614, y, 66, 36, SOFT)
        box(ax, 682, y, 59, 36, LIGHT[2])
        label(ax, 647, y + 18, int(expected[step]), 15, mono=True, bold=True)
        label(ax, 712, y + 18, pred, 15, mono=True, bold=True)
    box(ax, 8, 361, 733, 31, WARM)
    label(ax, 375, 376, "decode 2 写入 56 的 K/V 时才需要块 1。最后选出 31 就停止，缓存中没有 31 的 K/V。", 13, ACCENT)
    save(fig, "w4_generation_test.png")

def budget(a, b):
    """相同的 16 槽预算。尾部斜线代表已分给某个请求、暂时未写入的容量。"""
    pool = a.pool
    fig, ax = canvas(365)
    label(ax, 10, 15, "固定预算  ·  16 个槽位", 16, align="left")
    for x, name, fc, edge, hatch in [(410, "有效 K/V", C_BLUE, "none", ""),
                                      (520, "请求独占的空位", LIGHT[1], C_GREEN, "///"),
                                      (675, "空闲", GRAY, "none", "")]:
        box(ax, x, 7, 24, 16, fc, edge, hatch=hatch)
        label(ax, x + 31, 15, name, 12, MUTED, align="left")

    def render(y, title, reserved, valid):
        label(ax, 9, y, title, 14, align="left")
        used = len(valid)
        tail = len(reserved) - used
        free = 16 - len(reserved)
        label(ax, 738, y, f"有效 {used}    独占空位 {tail}    空闲 {free}", 13, MUTED, align="right")
        for s in range(16):
            x = 9 + s * 44.5 + (s // 4) * 6
            label(ax, x + 21, y + 27, s, 12, MUTED, mono=True)
            if s in valid:
                name, pos = valid[s]
                color = {"A": C_BLUE if pos < 4 else C_PURPLE, "B": C_GREEN, "C": TEAL}[name]
                box(ax, x, y + 41, 43, 41, color)
                label(ax, x + 21, y + 62, f"{name}:{pos}", 13, "white", mono=True, bold=True)
            elif s in reserved:
                face, edge = {"A": (LIGHT[2], C_PURPLE), "B": (LIGHT[1], C_GREEN),
                              "C": ("#ddf5f2", TEAL)}[reserved[s]]
                box(ax, x, y + 41, 42, 41, face, edge, hatch="///")
            else:
                box(ax, x, y + 41, 43, 41, GRAY)

    def layout(tables):
        reserved = {block * 4 + off: name for name, bt in tables.items()
                    for block in bt.block_ids for off in range(4)}
        valid = {s: (name, pos) for name, bt in tables.items()
                 for pos, s in enumerate(bt.physical_slots())}
        return reserved, valid

    render(54, "各自预分配 8 个槽位",
           {s: "AB"[s // 8] for s in range(16)},
           {8 * i + p: (name, p) for i, (name, n)
            in enumerate([("A", a.num_tokens), ("B", b.num_tokens)]) for p in range(n)})
    render(164, "共享池，每块 4 个槽位", *layout({"A": a, "B": b}))
    assert not pool.can_fit(5)
    a.free()
    c = BlockTable(pool)
    new_slots = [c.append_slot() for _ in range(5)]
    assert new_slots == [12, 13, 14, 15, 0]
    render(274, "A 释放后，C 使用块 3 和块 0", *layout({"B": b, "C": c}))
    save(fig, "w4_kv_budget.png")


if __name__ == "__main__":
    model = make_model()
    a, b, tokens, slots, mask, sampled = batch_example(model)
    model_batch(tokens, slots, mask, sampled)
    generation_test(model)
    budget(a, b)
