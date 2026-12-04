"""W3：缓存位置总览、decode 数据流，以及交互演示使用的真实投影结果。

运行：.venv/bin/python figures/gen_w3_cache_flow.py
数字取自固定种子的 reference 小模型，仅展示头 0。汉字与后续词是教学用标记；
为了观察同一输入序列，第二次前向固定输入 id=5，并非声称未训练模型会预测“法”。
"""

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from figures._common import C_BLUE, C_GRAY, C_ORANGE, C_PURPLE, arrow, box, canvas, save
from reference.cache.kv_cache import NaiveKVCache
from reference.model.attention import make_causal_mask, scaled_dot_product_attention
from reference.model.transformer import MiniConfig, MiniTransformer

import torch


def collect_trace():
    torch.manual_seed(0)
    model = MiniTransformer(MiniConfig(hidden_size=4, num_heads=2, num_layers=2)).eval()
    cache = NaiveKVCache(2)
    rounds = []
    current = None

    def capture(module, args, output):
        x = args[0]
        q = module._split_heads(module.q_proj(x))
        k = cache.k_list[module.layer_idx]
        v = cache.v_list[module.layer_idx]
        mask = make_causal_mask(q.shape[2], k.shape[2])
        out, weights = scaled_dot_product_attention(q, k, v, mask)
        count = q.shape[2]
        current["layers"].append({
            "q": q[0, 0].tolist(),
            "k_new": k[0, 0, -count:].tolist(),
            "v_new": v[0, 0, -count:].tolist(),
            "k_all": k[0, 0].tolist(),
            "v_all": v[0, 0].tolist(),
            "weights": weights[0, 0].tolist(),
            "out": out[0, 0].tolist(),
        })

    handles = [block.attn.register_forward_hook(capture) for block in model.blocks]
    try:
        with torch.no_grad():
            for ids, words, next_word in [([3, 1, 4], ["巴", "黎", "是"], "法"), ([5], ["法"], "国")]:
                current = {"input": words, "next": next_word, "layers": []}
                step, _ = model(torch.tensor([ids]), past_kv=cache, use_cache=True)
                full_ids = [3, 1, 4] if len(ids) == 3 else [3, 1, 4, 5]
                # 暂停 hooks，避免不带缓存的对照前向污染演示记录。
                for handle in handles:
                    handle.remove()
                full = model(torch.tensor([full_ids]))
                torch.testing.assert_close(step[:, -1], full[:, -1], rtol=1e-5, atol=1e-6)
                rounds.append(current)
                handles = [block.attn.register_forward_hook(capture) for block in model.blocks]
    finally:
        for handle in handles:
            handle.remove()
    for layer in range(2):
        for kind in ["k_all", "v_all"]:
            assert rounds[0]["layers"][layer][kind] == rounds[1]["layers"][layer][kind][:3]
    return {"words": ["巴", "黎", "是", "法"], "heads": 2, "head_dim": 2, "rounds": rounds}


def fmt(vector):
    return "[" + ", ".join(f"{n:.2f}" for n in vector) + "]"


def token(ax, word, x, y, color=C_BLUE):
    box(ax, (x, y), .65, .48, word, ec=color, fc="#eef4fb", fontsize=12)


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
    ax.text(.3, 9.23, "第一次前向 · 输入三个位置，预测下一个词；右侧展示头 0 的真实缓存数值", fontsize=10, color=C_GRAY)
    for j, word in enumerate(["巴", "黎", "是"]):
        token(ax, word, 1.9 + j * .86, 8.42)
    box(ax, (1.45, 7.38), 3.4, .58, "词嵌入 + 位置嵌入", ec=C_ORANGE, fc="#fff3e6")
    arrow(ax, (3.15, 8.35), (3.15, 8.02))
    for index, y in enumerate([4.6, 1.65]):
        box(ax, (.5, y), 5.2, 2.2, "", ec="#c9cfd6", fc="#fafbfc", lw=1)
        ax.text(.75, y + 1.85, f"第 {index} 层", fontsize=12, weight="bold")
        ax.text(3.1, y + 1.83, "LayerNorm", ha="center", fontsize=10)
        for j, name in enumerate(["Q", "K", "V"]):
            box(ax, (1.15 + j * 1.45, y + .98), 1.1, .48, name,
                ec=C_PURPLE if name == "Q" else C_BLUE,
                fc="#f5effb" if name == "Q" else "#eef4fb")
            arrow(ax, (3.1, y + 1.7), (1.7 + j * 1.45, y + 1.52), lw=1)
        ax.text(3.1, y + .58, "因果注意力 → 输出投影与残差", ha="center", fontsize=10)
        ax.text(3.1, y + .2, "LayerNorm → MLP 与残差", ha="center", fontsize=10)
        ax.text(6.6, y + 1.85, f"第 {index} 层缓存 · 保存三个位置的 K / V", fontsize=11, color=C_BLUE)
        storage(ax, trace["rounds"][0]["layers"][index], ["巴", "黎", "是"], (6.65, y + .05))
        arrow(ax, (5.55, y + 1.2), (6.5, y + 1.2), color=C_BLUE, label="写入", label_offset=(0, .18))
        arrow(ax, (6.5, y + .6), (5.55, y + .6), color=C_BLUE, label="读取", label_offset=(0, -.23))
    arrow(ax, (3.1, 7.32), (3.1, 6.9))
    arrow(ax, (3.1, 4.5), (3.1, 3.95))
    arrow(ax, (3.1, 1.55), (3.1, 1.0))
    box(ax, (.65, .25), 5.0, .64, "最终 LayerNorm + lm_head → 选出“法”", ec=C_ORANGE, fc="#fff3e6", fontsize=11)
    ax.text(6.65, .72, "“法”此时刚被选出，尚未经过模型。", fontsize=11)
    ax.text(6.65, .3, "所以这两个缓存里都还没有“法”的 K / V。", fontsize=11, color=C_BLUE)
    save(fig, "w3_cache_location.png", dpi=180)


def decode_flow(trace):
    layer = trace["rounds"][1]["layers"][0]
    fig, ax = canvas(w=12, h=8, xlim=(0, 13), ylim=(0, 9))
    ax.text(.3, 8.65, "第二次前向 · 第 0 层：新 Q 读取旧 K / V 与自己的 K / V", fontsize=15, weight="bold")
    ax.text(.3, 8.2, "本次只输入“法”（位置 3）。图中只展示头 0，每个向量两维。", fontsize=11, color=C_GRAY)
    box(ax, (.4, 6.9), 3.7, .72, "“法” → 嵌入 → 第 0 层 LayerNorm", ec=C_ORANGE, fc="#fff3e6", fontsize=10)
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
    for j, weight in enumerate(weights):
        x = .48 + j * 1.08
        ax.bar(x + .45, weight, width=.6, bottom=1.13, color=C_BLUE, alpha=.8)
        ax.text(x + .45, .82, f"{trace['words'][j]}\n{weight:.3f}", ha="center", va="top", fontsize=10)
    ax.text(.45, 1.82, "本次新算的四个权重", fontsize=10)
    ax.text(6.35, 2.05, "三个旧位置的浮点数保持不变，只增加最后一列。", fontsize=10, color=C_GRAY)
    box(ax, (6.35, .8), 5.75, .83, f"“法”的注意力输出：{fmt(layer['out'][-1])}", ec=C_PURPLE, fc="#f5effb", fontsize=11)
    arrow(ax, (4.9, 2.6), (6.2, 1.3), color=C_PURPLE)
    ax.text(6.35, .2, "继续输出投影、残差、MLP → 第 1 层自己的缓存流程 → logits 预测“国”", fontsize=10)
    save(fig, "w3_cache_decode.png", dpi=180)


def main():
    trace = collect_trace()
    page = ROOT / "learning-guide/week3/interactive/kv-cache-lab.html"
    if page.exists():
        source = page.read_text()
        payload = json.dumps(trace, ensure_ascii=False, separators=(",", ":"))
        source, count = re.subn(r"/\* TRACE_START \*/.*?/\* TRACE_END \*/",
                                "/* TRACE_START */" + payload + "/* TRACE_END */", source, flags=re.S)
        assert count == 1, "交互页面必须有且只有一个 trace 数据位置"
        page.write_text(source)
    overview(trace)
    decode_flow(trace)
    print("  trace checked: cached logits match full forward in both rounds")


if __name__ == "__main__":
    main()
