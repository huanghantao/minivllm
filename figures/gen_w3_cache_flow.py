"""W3：统一的整数 Q/K/V 教学例子、缓存总览与 decode 数据流。

运行：.venv/bin/python figures/gen_w3_cache_flow.py
简化模型省略 LayerNorm、MLP，输出投影取恒等映射。两层输入通过注意力与残差接力，
Q/K/V 都由明确给定的整数参数计算；softmax 与缓存读写使用参考实现核对。
教学例子使用整数取值；真实模型的 K/V 仍以浮点张量存储。
"""

import json
import pathlib
import re
import sys
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from figures._common import C_BLUE, C_GRAY, C_ORANGE, C_PURPLE, arrow, box, canvas, save
from reference.cache.kv_cache import NaiveKVCache
from reference.model.attention import make_causal_mask, scaled_dot_product_attention

import torch


def output_labels(x, v, out, weights):
    """均分时用精确分数展示输出；其他结果明确标为近似值。"""
    attention, residual = [], []
    values = v.tolist()
    for x_row, out_row, row in zip(x.tolist(), out.tolist(), weights.tolist()):
        visible = [i for i, weight in enumerate(row) if weight > 0]
        if all(abs(row[i] - 1 / len(visible)) < 1e-12 for i in visible):
            exact = [Fraction(sum(values[i][d] for i in visible), len(visible))
                     for d in range(len(x_row))]
            torch.testing.assert_close(torch.tensor([float(n) for n in exact], dtype=out.dtype),
                                       torch.tensor(out_row, dtype=out.dtype))
            attention.append("[" + ", ".join(str(n) for n in exact) + "]")
            residual.append("[" + ", ".join(str(n + a) for n, a in zip(exact, x_row)) + "]")
        else:
            def approx(numbers):
                return "≈ [" + ", ".join(f"{n:.2f}".rstrip("0").rstrip(".") for n in numbers) + "]"
            attention.append(approx(out_row))
            residual.append(approx([n + a for n, a in zip(out_row, x_row)]))
    return attention, residual


def collect_trace(example=None):
    example = hand_example() if example is None else example
    cache = NaiveKVCache(2)
    x0 = torch.tensor(example["x"])
    params = [
        [torch.tensor(example[name]) for name in ["wq", "wk", "wv"]],
        [torch.tensor(w) for w in [
            [[-1, 1], [1, -1]], [[2, 1], [1, 0]], [[1, 1], [0, 2]],
        ]],
    ]
    projected0 = [x0 @ w.T for w in params[0]]
    # 第 0 层各 query 对可见 K 的分数相同，注意力是前缀均值。
    # 本例特意选取可整除的 V 前缀和，从而第 1 层输入也自然是整数。
    sums = projected0[2].cumsum(0)
    counts = torch.arange(1, len(x0) + 1).unsqueeze(1)
    assert torch.all(sums.remainder(counts) == 0)
    prefix_means = torch.div(sums, counts, rounding_mode="floor")
    inputs = [x0, x0 + prefix_means]  # 注意力输出 + 残差
    full = [[x @ w.T for w in layer] for x, layer in zip(inputs, params)]

    def attend(q, k, v):
        q4, k4, v4 = [t.to(torch.float64)[None, None] for t in [q, k, v]]
        mask = make_causal_mask(q.shape[0], k.shape[0])
        out, weights = scaled_dot_product_attention(q4, k4, v4, mask)
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights.sum(-1)))
        return out[0, 0], weights[0, 0]

    out0, _ = attend(*full[0])
    torch.testing.assert_close(out0, prefix_means.to(torch.float64))
    rounds = []
    for start, end, next_word in [(0, 3, "法"), (3, 4, "国")]:
        current = {"input": example["words"][start:end], "next": next_word, "layers": []}
        for layer, projections in enumerate(full):
            q, k_new, v_new = [t[start:end] for t in projections]
            k, v = cache.append_and_get(layer, k_new[None, None], v_new[None, None])
            k, v = k[0, 0], v[0, 0]
            out, weights = attend(q, k, v)
            full_out, _ = attend(*[t[:end] for t in projections])
            torch.testing.assert_close(out, full_out[start:end])
            x = inputs[layer][start:end]
            residual = out + x.to(out.dtype)
            if layer == 0:
                torch.testing.assert_close(residual, inputs[1][start:end].to(out.dtype))
            out_display, residual_display = output_labels(x, v, out, weights)
            assert q.dtype == k.dtype == v.dtype == torch.int64
            current["layers"].append({
                "x": x.tolist(), "q": q.tolist(),
                "k_new": k_new.tolist(), "v_new": v_new.tolist(),
                "k_all": k.tolist(), "v_all": v.tolist(),
                "weights": weights.tolist(), "out": out.tolist(),
                "residual": residual.tolist(), "out_display": out_display,
                "residual_display": residual_display,
            })
        rounds.append(current)
    for layer in range(2):
        for kind in ["k_all", "v_all"]:
            assert rounds[0]["layers"][layer][kind] == rounds[1]["layers"][layer][kind][:3]
    return {"words": example["words"], "heads": 1, "head_dim": 2, "rounds": rounds}


def hand_example():
    """入口算例：所有模型参数都显式给定，不用随机小数挡住计算来源。"""
    embedding = torch.tensor([[1, 2], [0, 2], [1, 1], [2, 1]])
    position = torch.tensor([[1, 1], [1, 2], [2, 1], [0, 2]])
    wq = torch.tensor([[1, 0], [-1, 0]])
    wk = torch.tensor([[1, 2], [0, 1]])
    wv = torch.tensor([[2, 0], [1, 1]])
    x = embedding + position
    q, k, v = [x @ w.T for w in [wq, wk, wv]]  # nn.Linear.weight 的行布局
    assert k[:2].tolist() == [[8, 3], [9, 4]]
    assert v[:2].tolist() == [[4, 5], [2, 5]]
    return {"words": ["巴", "黎", "是", "法"], "embedding": embedding.tolist(), "position": position.tolist(),
            "x": x.tolist(), "wq": wq.tolist(), "wk": wk.tolist(), "wv": wv.tolist(),
            "q": q.tolist(), "k": k.tolist(), "v": v.tolist()}


def fmt(vector):
    assert all(isinstance(n, int) for n in vector), "Q/K/V 教学例子必须由整数计算产生"
    return "[" + ", ".join(str(n) for n in vector) + "]"


def ratio_labels(weights):
    visible = [w for w in weights if w > 0]
    if all(abs(w - 1 / len(visible)) < 1e-12 for w in visible):
        unit = "1" if len(visible) == 1 else f"1/{len(visible)}"
        return [unit if w > 0 else "0" for w in weights]
    return [f"≈{w:.2f}" for w in weights]


def token(ax, word, x, y, color=C_BLUE):
    box(ax, (x, y), .65, .48, word, ec=color, fc="#eef4fb", fontsize=12)


def numbers_origin(example):
    fig, ax = canvas(w=11.5, h=7.5, xlim=(0, 12), ylim=(0, 8.7))
    ax.text(.25, 8.3, "先算出 K / V，再把同一份结果留下", fontsize=16)
    ax.text(.25, 7.86, "手算模型：参数人为给定 · 一层、一个头、两维 · 省略 LayerNorm", fontsize=10, color=C_GRAY)
    box(ax, (.35, 6.65), 2.6, .72, "“巴”查词嵌入表\n[1, 2]", ec=C_GRAY, fc="#f5f6f8", fontsize=11)
    ax.text(3.12, 6.98, "+", fontsize=20)
    box(ax, (3.55, 6.65), 2.6, .72, "位置 0 查位置表\n[1, 1]", ec=C_GRAY, fc="#f5f6f8", fontsize=11)
    arrow(ax, (6.3, 7.0), (7.1, 7.0))
    box(ax, (7.35, 6.65), 3.6, .72, "相加得到输入 x = [2, 3]", ec=C_ORANGE, fc="#fff3e6", fontsize=11)
    for j, (kind, matrix, expressions, result) in enumerate([
        ("K", example["wk"], ["2×1 + 3×2 = 8", "2×0 + 3×1 = 3"], "[8, 3]"),
        ("V", example["wv"], ["2×2 + 3×0 = 4", "2×1 + 3×1 = 5"], "[4, 5]"),
    ]):
        x = .45 + j * 5.95
        ax.text(x, 5.93, f"给定的 W_{kind}：每一行与 x 做点积", fontsize=11)
        for row, values in enumerate(matrix):
            for col, value in enumerate(values):
                box(ax, (x + col * .62, 4.98 - row * .64), .52, .5, str(int(value)),
                    ec=C_GRAY, fc="#f5f6f8", fontsize=12, lw=1)
            arrow(ax, (x + 1.3, 5.23 - row * .64), (x + 1.8, 5.23 - row * .64), color=C_BLUE)
            ax.text(x + 2.0, 5.18 - row * .64, expressions[row], fontsize=12)
        box(ax, (x + .4, 3.3), 4.0, .68, f"本次算出的 {kind} = {result}", ec=C_BLUE, fc="#eef4fb", fontsize=12)
        arrow(ax, (x + 2.4, 4.15), (x + 2.4, 4.02), color=C_BLUE)
        arrow(ax, (x + 2.4, 3.2), (x + 2.4, 2.67), color=C_BLUE, label="保存这个结果", label_offset=(1.0, 0))
    ax.text(.45, 2.4, "KV cache：保留到下次前向的内存", fontsize=12)
    for j, (kind, value) in enumerate([("K", "[8, 3]"), ("V", "[4, 5]")]):
        box(ax, (.6 + j * 5.95, 1.3), 4.8, .7, f"位置 0 · 巴 · {kind}  {value}",
            ec=C_BLUE, fc="#eef4fb", fontsize=12)
    ax.text(.45, .7, "下一位置“黎”的 x = [1, 4]，仍用同样的 W_K、W_V，算出 K = [9, 4]、V = [2, 5]。", fontsize=11)
    ax.text(.45, .22, "追加它的结果；旧的 [8, 3] 和 [4, 5] 直接保留。权重不变，缓存里的位置增加。", fontsize=11, color=C_BLUE)
    save(fig, "w3_cache_numbers_origin.png", dpi=180)


def storage(ax, layer, words, xy, width=5.6, new_start=0):
    """存储有内部记录：每列一个位置，每行一种投影结果。"""
    x, y = xy
    gap = .55
    cell = (width - .65) / len(words)
    ax.text(x, y + 1.58, "位置", fontsize=10, color=C_GRAY)
    for j, word in enumerate(words):
        cx = x + .75 + j * cell
        ax.text(cx + cell / 2, y + 1.58, f"{j} · {word}", ha="center", fontsize=10)
    for i, kind in enumerate(["K", "V"]):
        by = y + gap * (1 - i)
        ax.text(x + .2, by + .24, kind, fontsize=12, va="center", color=C_BLUE)
        for j in range(len(words)):
            color = C_BLUE if j >= new_start else C_GRAY
            box(ax, (x + .75 + j * cell, by), cell - .08, .48,
                fmt(layer[f"{kind.lower()}_all"][j]), fc="#eef4fb" if j >= new_start else "#f3f4f6",
                ec=color, fontsize=9, lw=1)


def overview(trace):
    fig, ax = canvas(w=12, h=8.8, xlim=(0, 13), ylim=(0, 10))
    ax.text(.3, 9.65, "缓存位置：每一层投影后，留下该层自己的 K / V", fontsize=16, weight="bold")
    ax.text(.3, 9.23, "整数教学模型 · 输出展开最后位置“是” · 省略 LayerNorm / MLP，输出投影取恒等", fontsize=10, color=C_GRAY)
    for j, word in enumerate(["巴", "黎", "是"]):
        token(ax, word, 1.9 + j * .86, 8.42)
    box(ax, (1.45, 7.38), 3.4, .58, "词嵌入 + 位置嵌入", ec=C_ORANGE, fc="#fff3e6")
    arrow(ax, (3.15, 8.35), (3.15, 8.02))
    for index, y in enumerate([4.6, 1.65]):
        box(ax, (.5, y), 5.2, 2.2, "", ec="#c9cfd6", fc="#fafbfc", lw=1)
        ax.text(.75, y + 1.85, f"第 {index} 层", fontsize=12, weight="bold")
        ax.text(3.1, y + 1.83, "本层输入 → 三套投影", ha="center", fontsize=10)
        for j, name in enumerate(["Q", "K", "V"]):
            box(ax, (1.15 + j * 1.45, y + .98), 1.1, .48, name,
                ec=C_PURPLE if name == "Q" else C_BLUE,
                fc="#f5effb" if name == "Q" else "#eef4fb")
            arrow(ax, (3.1, y + 1.7), (1.7 + j * 1.45, y + 1.52), lw=1)
        result = trace["rounds"][0]["layers"][index]
        ax.text(3.1, y + .58, f"注意力输出 {result['out_display'][-1]}", ha="center", fontsize=10)
        ax.text(3.1, y + .2, f"加残差后 {result['residual_display'][-1]}", ha="center", fontsize=10)
        ax.text(6.6, y + 1.85, f"第 {index} 层缓存 · 保存三个位置的 K / V", fontsize=11, color=C_BLUE)
        storage(ax, trace["rounds"][0]["layers"][index], ["巴", "黎", "是"], (6.65, y + .05))
        arrow(ax, (5.55, y + 1.2), (6.5, y + 1.2), color=C_BLUE, label="写入", label_offset=(0, .18))
        arrow(ax, (6.5, y + .6), (5.55, y + .6), color=C_BLUE, label="读取", label_offset=(0, -.23))
    arrow(ax, (3.1, 7.32), (3.1, 6.9))
    arrow(ax, (3.1, 4.5), (3.1, 3.95))
    arrow(ax, (3.1, 1.55), (3.1, 1.0))
    box(ax, (.65, .25), 5.0, .64, "输出头 → 选出“法”（生成顺序示意）", ec=C_ORANGE, fc="#fff3e6", fontsize=11)
    ax.text(6.65, .72, "“法”此时刚被选出，尚未经过模型。", fontsize=11)
    ax.text(6.65, .3, "所以这两个缓存里都还没有“法”的 K / V。", fontsize=11, color=C_BLUE)
    save(fig, "w3_cache_location.png", dpi=180)


def decode_flow(trace):
    layer = trace["rounds"][1]["layers"][0]
    fig, ax = canvas(w=12, h=8, xlim=(0, 13), ylim=(0, 9))
    ax.text(.3, 8.65, "第二次前向 · 第 0 层：新 Q 读取旧 K / V 与自己的 K / V", fontsize=15, weight="bold")
    ax.text(.3, 8.2, "本次只输入“法”（位置 3），为它计算 Q/K/V，再接入第 0 层的历史缓存。", fontsize=11, color=C_GRAY)
    box(ax, (.4, 6.9), 3.7, .72, "“法” → 查表相加 → x = [2, 3]", ec=C_ORANGE, fc="#fff3e6", fontsize=10)
    arrow(ax, (2.25, 6.8), (2.25, 6.2))
    for j, kind in enumerate(["Q", "K", "V"]):
        x = .4 + j * 1.45
        color = C_PURPLE if kind == "Q" else C_BLUE
        box(ax, (x, 5.0), 1.25, .95, f"新 {kind}\n{fmt(layer['q' if kind == 'Q' else kind.lower() + '_new'][-1])}",
            fc="#f5effb" if kind == "Q" else "#eef4fb", ec=color, fontsize=10)
        arrow(ax, (2.25, 6.2), (x + .625, 6.0), lw=1)
    ax.text(6.35, 7.55, "上次留下的第 0 层 K / V · 3 个旧位置", fontsize=11)
    storage(ax, trace["rounds"][0]["layers"][0], ["巴", "黎", "是"], (6.3, 5.55), new_start=3)
    ax.text(6.35, 4.65, "append_and_get：旧三个位置 + 新位置“法”", fontsize=11, color=C_BLUE)
    storage(ax, layer, trace["words"], (6.3, 2.65), new_start=3)
    arrow(ax, (9.25, 5.45), (9.25, 4.85), color=C_GRAY)
    arrow(ax, (4.72, 5.45), (5.95, 4.35), color=C_BLUE, label="存新 K / V", label_offset=(.05, .18))
    box(ax, (.4, 2.25), 4.35, 1.35, "注意力\n新 Q 与四个 K 打分 → softmax\n再用权重对四个 V 加权求和", ec=C_PURPLE, fc="#f5effb", fontsize=11)
    arrow(ax, (1.02, 4.9), (1.02, 3.7), color=C_PURPLE, label="只用新 Q", label_offset=(.65, 0))
    arrow(ax, (6.15, 3.2), (4.9, 3.2), color=C_BLUE, label="读完整 K / V", label_offset=(0, .23))
    weights = layer["weights"][-1]
    labels = ratio_labels(weights)
    for j, weight in enumerate(weights):
        x = .48 + j * 1.08
        ax.bar(x + .45, weight, width=.6, bottom=1.13, color=C_BLUE, alpha=.8)
        ax.text(x + .45, .82, f"{trace['words'][j]}\n{labels[j]}", ha="center", va="top", fontsize=10)
    ax.text(.45, 1.82, "本次 softmax 得到的注意力比例", fontsize=10)
    ax.text(6.35, 2.05, "三个旧位置的向量原样保留，只增加最后一列。", fontsize=10, color=C_GRAY)
    box(ax, (6.35, .8), 5.75, .83,
        f"注意力输出 {layer['out_display'][-1]}\n加上输入 x = [2, 3] → {layer['residual_display'][-1]}",
        ec=C_PURPLE, fc="#f5effb", fontsize=11)
    arrow(ax, (4.9, 2.6), (6.2, 1.3), color=C_PURPLE)
    ax.text(6.35, .2, "注意力输出 + 残差 → 第 1 层自己的缓存流程 → 输出头（示意预测“国”）", fontsize=10)
    save(fig, "w3_cache_decode.png", dpi=180)


def main():
    example = hand_example()
    trace = collect_trace(example)
    page = ROOT / "learning-guide/week3/interactive/kv-cache-lab.html"
    if page.exists():
        source = page.read_text()
        payload = json.dumps(trace, ensure_ascii=False, separators=(",", ":"))
        source, count = re.subn(r"/\* TRACE_START \*/.*?/\* TRACE_END \*/",
                                "/* TRACE_START */" + payload + "/* TRACE_END */", source, flags=re.S)
        assert count == 1, "交互页面必须有且只有一个 trace 数据位置"
        page.write_text(source)
    origin_page = ROOT / "learning-guide/week3/interactive/kv-cache-origin.html"
    if origin_page.exists():
        source = origin_page.read_text()
        payload = json.dumps(example, ensure_ascii=False, separators=(",", ":"))
        source, count = re.subn(r"/\* EXAMPLE_START \*/.*?/\* EXAMPLE_END \*/",
                                "/* EXAMPLE_START */" + payload + "/* EXAMPLE_END */", source, flags=re.S)
        assert count == 1
        origin_page.write_text(source)
    numbers_origin(example)
    overview(trace)
    decode_flow(trace)
    print("  checked: integer Q/K/V, unchanged history, cached/full attention agree")


if __name__ == "__main__":
    main()
