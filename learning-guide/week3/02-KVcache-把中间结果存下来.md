# 第 2 章：KV cache——把中间结果存下来

> 本章你将：
> 1. 先亲手算出一份 K/V，再沿“巴黎是 → 法 → 国”看清它们**何时存下、下一轮怎样使用**；
> 2. 逐行实现 `NaiveKVCache.append_and_get`——每层一对越攒越长的 K/V 张量；
> 3. 搞清楚 `torch.cat` 拼在哪个维度上，以及"拼接"暗藏的代价（Week 4 的伏笔）；
> 4. 跑绿 `pytest tests/test_w3.py -k naive_cache`。

---

## 2.1 先想清楚：要存什么？

**cache 在这里就是一块跨前向保留数据的内存。KV cache 保存的是已经算出来的 K、V
向量，后面的注意力计算会直接读取这些向量。**

但如果不知道 K/V 中的数从哪里来，“把它们缓存起来”仍然是空话。
我们先公开一组小模型的输入和权重，把 K/V 的每个数手算出来，再看两次完整前向。

### 2.1.1 数字从哪来：先亲手算出一份 K/V

先把范围缩到一层、一个头、两个维度。为了便于手算，这个例子省略 LayerNorm；
稍后再回到课程中会做 LayerNorm 的完整模型。

**模型提前保存着一些参数：词嵌入表、位置嵌入表，以及投影用的权重矩阵。**
训练会调整这些参数，使预测更准确；生成时，它们保持固定。汉字的 token id 负责选中
词嵌入表的某一行，那一行的向量才参与后面的计算。

本算例的参数人为给定，全部列在这里：

| 查哪一行 | 词嵌入表给出的向量 | 位置表给出的向量 | 两者相加后的输入 `x` |
|---|---|---|---|
| “巴”，位置 0 | `[1, 2]` | `[1, 1]` | `[2, 3]` |
| “黎”，位置 1 | `[0, 2]` | `[1, 2]` | `[1, 4]` |
| “是”，位置 2 | `[1, 1]` | `[2, 1]` | `[3, 2]` |
| “法”，位置 3 | `[2, 1]` | `[0, 2]` | `[2, 3]` |

第 0 层的 Q、K、V 各有一套固定的投影权重。下面按 `nn.Linear.weight` 的布局写：
**每一行权重与 `x` 做点积，算出输出的一个分量。**

$$
W_Q^{(0)}=\begin{bmatrix}1&0\\-1&0\end{bmatrix},\qquad
W_K^{(0)}=\begin{bmatrix}1&2\\0&1\end{bmatrix},\qquad
W_V^{(0)}=\begin{bmatrix}2&0\\1&1\end{bmatrix}
$$

![从“巴”的词嵌入和位置嵌入相加得到 x，逐项展开与 K/V 权重的乘加，再将同一份计算结果保存到缓存](../../figures/out/w3_cache_numbers_origin.png)

只看“巴”，输入已经由查表和相加得到 `x = [2, 3]`：

- K 的第 1 个数：`2×1 + 3×2 = 8`；第 2 个数：`2×0 + 3×1 = 3`，得到 **`K = [8, 3]`**。
- V 的第 1 个数：`2×2 + 3×0 = 4`；第 2 个数：`2×1 + 3×1 = 5`，得到 **`V = [4, 5]`**。

`k_proj(x)`、`v_proj(x)` 做的就是这样的乘加。这里的 `8`、`3`、`4`、`5` 都有明确的
输入和计算步骤。它们是输出向量的分量；每个分量通常没有预先指定的人类语义，
例如不能把 `8` 单独解释成“巴黎程度”。K 作为整体用于与 Q 打分，V 作为整体按注意力
权重加权求和。

**“缓存 K/V”就是把刚算出的 `[8, 3]` 和 `[4, 5]` 放进保留到下次的张量。**
保存这一步不再给它们做一次乘法。先用省略 batch、头维的列表视图表示：

```python
k_cache = [[8, 3]]   # 位置 0“巴”已经算出的 K
v_cache = [[4, 5]]   # 位置 0“巴”已经算出的 V
```

再送入位置 1 的“黎”。它的 `x = [1, 4]`，仍用同样的两套权重，算出：

- `K = [1×1 + 4×2, 1×0 + 4×1] = [9, 4]`；
- `V = [1×2 + 4×0, 1×1 + 4×1] = [2, 5]`。

把这两份新结果接在后面，缓存变成：

```python
k_cache = [[8, 3], [9, 4]]
v_cache = [[4, 5], [2, 5]]
```

旧位置“巴”的输入与可见前缀没有变，它的 K/V 仍然会算出 `[8, 3]`、`[4, 5]`。
既然已经保存，就直接读取。**模型参数保持固定，缓存中保存的位置逐步增加。**

下面的分步演示使用同一组数：先查表和相加，再逐个算出分量，最后保存、追加。

<div class="kv-origin-embed">
  <style>
    .kv-origin-embed { container-type: inline-size; }
    .kv-origin-embed iframe { width: 100%; height: 750px; border: 1px solid #d7dde5; border-radius: 8px; background: transparent; }
    @container (max-width: 650px) { .kv-origin-embed iframe { height: 1080px; } }
  </style>
  <iframe src="./interactive/kv-cache-origin.html" title="从查表、逐项乘加，到保存 K/V 的七步手算演示" loading="lazy" sandbox="allow-scripts"></iframe>
</div>

[单独打开：逐个算出 K/V 的数字](./interactive/kv-cache-origin.html)

Q 也由输入乘以前面给定的 $W_Q^{(0)}$ 得到。“巴”的输入 `[2, 3]` 得到
`Q = [2, -2]`；“是”的输入 `[3, 2]` 得到
`Q = [3, -3]`。后面的配图和动画沿用这组计算结果。

分头只是把投影结果重新分组、调整轴顺序，不会替这些分量再生成一套新数。

### 2.1.2 把缓存的位置标在整个模型里

我们沿用上一章的示意：提示词是“巴黎是”，假设接下来依次生成“法、国、首……”。
为了方便跟踪，假设每个字都是一个 token，模型只有两层，代码编号是第 0 层、第 1 层。
先把这两次模型前向走完，再总结该存什么。

理解上面的手算后，再看完整模型的分步动画。点“下一步”可以停在每个计算节点，也可以播放完整的两轮前向。
重点观察每层的 K/V 表：哪些列已经留下，什么时候补进“法”，以及 Q 怎样只参与本次计算。
每层的输出框会列出注意力输出和加残差后的结果；算完后保留在画面中，便于对照下一层输入。
数值来自同一组整数参数构成的简化两层模型：只画一个头，省略 LayerNorm、MLP，
输出投影取恒等映射。第 0 层的注意力输出加上残差，再作为第 1 层输入；
两层的 K/V 都实际计算并缓存。后续词“法、国”是用来说明时间顺序的假设。
后文接真实代码时，再恢复完整 MiniTransformer 的算子顺序。

<details>
<summary>核对第 1 层的整数：它的输入和投影权重是什么？</summary>

第 0 层本例的比例都是可见位置的均分。将注意力输出加回原输入（残差），得到第 1 层输入：

| 位置 | 第 0 层输入 `x` | 第 0 层注意力输出 | 相加后的第 1 层输入 `x` |
|---|---|---|---|
| 巴 | `[2, 3]` | `[4, 5]` | `[6, 8]` |
| 黎 | `[1, 4]` | `[3, 5]` | `[4, 9]` |
| 是 | `[3, 2]` | `[4, 5]` | `[7, 7]` |
| 法 | `[2, 3]` | `[4, 5]` | `[6, 8]` |

第 1 层使用自己给定的三套权重，仍按“每一行与输入做点积”计算：

$$
W_Q^{(1)}=\begin{bmatrix}-1&1\\1&-1\end{bmatrix},\qquad
W_K^{(1)}=\begin{bmatrix}2&1\\1&0\end{bmatrix},\qquad
W_V^{(1)}=\begin{bmatrix}1&1\\0&2\end{bmatrix}
$$

例如“巴”的第 1 层 K 为 `[6×2 + 8×1, 6×1 + 8×0] = [20, 6]`，
V 为 `[6×1 + 8×1, 6×0 + 8×2] = [14, 16]`。这些整数由上一层输出和本层权重实际算出。

对于“是”，第 1 层用相同的比例混合三个 V，注意力输出为
`[(14+13+14)/3, (16+18+14)/3] = [41/3, 16]`；再加上本层输入 `[7, 7]`，
得到本层输出 `[62/3, 23]`。动画的输出框也会显示这两份结果。

</details>

<div class="kv-cache-embed">
  <style>
    .kv-cache-embed { container-type: inline-size; }
    .kv-cache-embed iframe { width: 100%; height: 960px; border: 1px solid #d7dde5; border-radius: 8px; background: transparent; }
    @container (max-width: 650px) { .kv-cache-embed iframe { height: 1230px; } }
  </style>
  <iframe
    src="./interactive/kv-cache-lab.html"
    title="KV cache 的两轮生成：逐层计算、写入与复用 K/V，再根据 logits 选词"
    loading="lazy"
    sandbox="allow-scripts"
  ></iframe>
</div>

[单独打开动画，按自己的节奏查看](./interactive/kv-cache-lab.html)

下面的总览沿用整数教学模型，标出缓存的位置。一次前向从输入 token id 开始，
到输出头结束。实际 MiniTransformer 会恢复 LayerNorm、输出投影、MLP 等计算；
缓存的接入位置仍在 K/V 投影与注意力之间：

![缓存位置总览：两层模型各自在 K/V 投影后保存数值，注意力读取本层缓存，最终输出头预测下一个词](../../figures/out/w3_cache_location.png)

缓存的准确位置是：**在每一层里，K/V 投影并拆成多头之后、计算注意力之前，
把 K/V 存下来。** 注意力使用这些 K/V，继续算出本层输出，再交给下一层。

这里的 K/V 是**投影算出来的浮点数张量**。本课程代码中，若把该层 LayerNorm 后的
表示记作 `x`，它们就是：

```python
k_new = self._split_heads(self.k_proj(x))
v_new = self._split_heads(self.v_proj(x))
```

所以，缓存的对象已经可以精确定位到这两行的计算结果。接下来看看怎么存、怎么用。

### 2.1.3 第一次前向：输入“巴黎是”，建立每层缓存

这时缓存还是空的，三个输入位置都需要完整计算：

1. **先做嵌入。** 输入 `[巴, 黎, 是]`，位置编号 `[0, 1, 2]`，得到三个位置的初始表示。
2. **经过第 0 层。** 这三个表示经过 LayerNorm、Q/K/V 投影，得到三个 Q、三个 K、
   三个 V。把这层的三个 K、三个 V 写进第 0 层缓存，再做带因果掩码的注意力。
   “巴”只能看自己，“黎”能看“巴、黎”，“是”能看“巴、黎、是”。
   注意力之后还有输出投影、残差、MLP 等计算，得到第 0 层的三个输出表示。
3. **经过第 1 层。** 用第 0 层的输出作为输入，再做这一层自己的 LayerNorm、
   Q/K/V 投影。把新算出的三个 K、三个 V 写进第 1 层缓存，继续完成这一层。
4. **输出分数。** 两层都走完后，经过最终 LayerNorm 和 `lm_head`，得到三个位置的
   logits，这次模型前向完成。生成循环再取最后的“是”位置那一份，假设选出了“法”。

这次前向结束，缓存里具体有什么？用 `K⁰_巴` 表示“第 0 层、位置 0 的‘巴’算出的 K”，
其他符号同理。表里的每个符号都代表一份向量数据：

| 缓存属于哪层 | 保存的 K | 保存的 V |
|---|---|---|
| 第 0 层 | `[K⁰_巴, K⁰_黎, K⁰_是]` | `[V⁰_巴, V⁰_黎, V⁰_是]` |
| 第 1 层 | `[K¹_巴, K¹_黎, K¹_是]` | `[V¹_巴, V¹_黎, V¹_是]` |

**第 1 层的 K/V 是它自己算出来的。** 它的输入已经经过第 0 层处理，投影权重也是
这一层自己的，所以不能直接复制第 0 层的 K/V。这就是“**每层**都要存”的原因。

> ⚠️ **分清“处理了哪个词”和“预测出哪个词”：** 这次模型处理的是“巴、黎、是”，
> 因而缓存里只有这三个位置的 K/V。“法”刚从 logits 中选出来，**还没有作为输入
> 经过模型，因此此时还没有“法”的 K/V**。

第一次一起处理整段提示词（本例中的“巴黎是”），叫 **prefill**。名字先认识即可，第 3 章再接生成循环。

### 2.1.4 第二次前向：只输入“法”，读取旧 K/V

现在把刚选出的“法”作为下一次输入。**本次只输入 `[法]`，位置编号接着用 3。**
“巴、黎、是”不再输入模型，但它们在每一层的 K/V 已经保留在缓存中。

先看第 0 层。嵌入后的“法”经过这一层的 LayerNorm，得到本层注意力的输入 `x`。
真正存取缓存的代码是下面这段；位置在 `minivllm/model/transformer.py` 的
`MultiHeadAttention.forward` 中，这里把变量改成了便于区分“新”和“全部”的名字：

```python
# ① 只为本次输入的“法”计算 Q、K、V
q_new = self._split_heads(self.q_proj(x))
k_new = self._split_heads(self.k_proj(x))
v_new = self._split_heads(self.v_proj(x))

# ② 存下“法”的 K/V，拿回“巴、黎、是、法”的完整 K/V
k_all, v_all = past_kv.append_and_get(self.layer_idx, k_new, v_new)

# ③ 用“法”的 Q，读取包含自己在内的四个位置的 K/V
mask = make_causal_mask(q_new.shape[2], k_all.shape[2]).to(x.device)
out, _ = scaled_dot_product_attention(q_new, k_all, v_all, mask)

# ④ 合并各头的注意力输出，再做输出投影，交回 DecoderBlock 继续残差、MLP 等计算
return self.o_proj(self._merge_heads(out))
```

把第 ②、③ 步展开，缓存的作用就非常具体了：

![第二次前向的数据流：新 Q 单独用于注意力，新 K/V 接在三个旧位置后面，四个位置的 K/V 一起产生本次注意力输出](../../figures/out/w3_cache_decode.png)

图里每个格子都是投影得到的向量数值。灰色的三个旧位置来自上次缓存，蓝色的新位置
“法”来自本轮投影；紫色的 Q 直接参与本次注意力，不写进右侧的 K/V 表。

**旧 K/V 是上一次投影算出来、这一次直接取出来的数；新 Q/K/V 才是这一次投影算的。**
而且要先把“法”的 K/V 拼进去，再算注意力，因为当前位置也允许看自己。

数值图只画一个头；下面单独把头数扩展到两个，核对真实接口的形状。
假设 `B=1、H=2、D=2`，也就是一句话、两个头、每头向量两维：

| 这一步的对象 | 形状 | 含义 |
|---|---|---|
| `q_new`、`k_new`、`v_new` | 各为 `(1, 2, 1, 2)` | 每个头里，只有“法”这一个新位置 |
| 缓存中的旧 K、旧 V | 各为 `(1, 2, 3, 2)` | 每个头里，已经有“巴、黎、是”三个位置 |
| 拼接后的 `k_all`、`v_all` | 各为 `(1, 2, 4, 2)` | 三个旧位置加上“法” |
| 注意力分数、softmax 权重 | 各为 `(1, 2, 1, 4)` | 每个头里，“法”对四个位置的分数、权重 |
| 注意力输出 `out` | `(1, 2, 1, 2)` | 每个头里，只产生“法”这一个位置的输出 |

第 0 层完成输出投影、残差、MLP 等计算后，把“法”的新表示交给第 1 层。
**第 1 层再走同样的流程，但读取的是第 1 层自己的缓存**：
算出 `Q¹_法、K¹_法、V¹_法`，将这一层的 K/V 从三个位置扩展到四个位置，
再用 `Q¹_法` 对这一层的四份 K/V 做注意力。

两层都走完后，“法”的最终表示经过最终 LayerNorm 和 `lm_head`，得到一份 logits，
第二次模型前向到这里结束。生成循环再根据这份分数选词，假设选出“国”。

这时两层缓存都已经包含“巴、黎、是、法”，但还没有“国”的 K/V。
下一次输入“国”时，它们才会被计算出来。这种后续每次只处理一个新 token 的阶段，
叫 **decode**。

把时间顺序压缩成一张表，注意“本次输入”和“根据本次 logits 选出的新词”始终差一步：

| 哪次模型前向 | 本次真正输入模型的 token | 本次新算并保存哪些位置的 K/V | 前向结束后，每层缓存包含的位置 | 随后根据 logits 选出的词 |
|---|---|---|---|---|
| 第 1 次 | `[巴, 黎, 是]` | 巴、黎、是 | 巴、黎、是（3 个） | 法 |
| 第 2 次 | `[法]` | 法 | 巴、黎、是、法（4 个） | 国 |
| 第 3 次 | `[国]` | 国 | 巴、黎、是、法、国（5 个） | 首 |

### 2.1.5 走完流程，再回答：为什么存 K/V，不存 Q？

回看第二次前向，真正执行的是：

$$
\text{“法”的注意力输出}
= \text{softmax}\!\left(\frac{Q_{\text{法}} K_{\text{全部}}^\top}{\sqrt{d}}\right)
V_{\text{全部}}
$$

下一次输入“国”时，公式中的查询换成 `Q_国`。它要重新与各个 K 打分、再按新权重
汇总 V；这个计算会读取旧 K/V，**不需要再拿 `Q_巴、Q_黎、Q_是、Q_法` 来计算**。
因此旧 Q 不必跨前向保存，旧 K/V 却必须留下。

这里要补上原来那句“Q 只需要最新的一个”的适用范围：

- **第一次处理提示词时，三个位置的 Q 都会计算、使用。** 前面位置的注意力输出
  还要交给下一层，不能一开始就只算“是”的 Q。
- **之后每次只输入一个新 token 时，每层才只新算一个位置的 Q。** 这个 Q 用于
  本次注意力计算，后续 token 会产生自己的 Q，所以不把旧 Q 留到下一次。

注意力分数和 softmax 权重也要随新 Q 重新计算；各层旧位置的完整隐藏状态则不必
另外保存，因为新位置在每一层读取历史所需的 K/V 已经备齐。

现在可以准确地说：**每一层，为已经处理过的每个 token 位置，保存该层投影算出的
K 和 V；Q 在本次前向中使用，不放进跨前向复用的缓存。**

这句话里的“每个词”指的是**序列中的每个位置**。同一个字出现在另一位置时，要按
它的位置和上下文重新计算。多头模型里，一份 K 或 V 还包含该位置在**所有头**上的向量。
例如，沿用前面形状表中的两头配置，第二次前向结束后：

```python
cache.k_list[0]               # 第 0 层、四个位置、所有头的 K，形状 (1, 2, 4, 2)
cache.k_list[0][0, :, 3, :]   # 只取位置 3“法”的 K：两个头，每头两个浮点数
cache.v_list[0][0, :, 3, :]   # 同一位置的 V，也是两个头，每头两个浮点数
```

> 📌 **划重点：** 缓存的是“各层 K/V 投影并分头后的结果”。第一次为提示词建缓存，
> 以后每次补进新输入位置的 K/V，再让新位置的 Q 读取完整 K/V。

### 2.1.6 可选：用完整模型核对缓存形状与计算等价性

在仓库根目录运行下面的代码，可以直接观察两次前向。这里使用完整的 `reference`
实现，不要求你先填好本章的 TODO。输入 id 只用于观察张量，不对应上面的汉字；
随机初始化的模型也不保证生成“法、国”。

```python
import torch
from reference.model.transformer import MiniConfig, MiniTransformer

torch.manual_seed(0)
model = MiniTransformer(MiniConfig(
    hidden_size=4, num_heads=2, num_layers=2,
)).eval()
ids = torch.tensor([[3, 1, 4]])  # 三个提示 token

with torch.no_grad():
    logits, cache = model(ids, use_cache=True)
    old = [(k.clone(), v.clone()) for k, v in zip(cache.k_list, cache.v_list)]
    print("第一次前向后，第 0 层 K 的形状：", tuple(cache.k_list[0].shape))

    next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    step_logits, cache = model(next_id, past_kv=cache, use_cache=True)
    for layer_idx, (old_k, old_v) in enumerate(old):
        k, v = cache.k_list[layer_idx], cache.v_list[layer_idx]
        print(f"第二次前向后，第 {layer_idx} 层 K/V 形状：", tuple(k.shape), tuple(v.shape))
        assert torch.equal(k[:, :, :3, :], old_k)  # 旧 K 原样保留
        assert torch.equal(v[:, :, :3, :], old_v)  # 旧 V 原样保留

    # 对照：不用缓存，重算四个位置，最后位置的预测分数应一致。
    full_logits = model(torch.cat([ids, next_id], dim=1))
    torch.testing.assert_close(step_logits[:, -1, :], full_logits[:, -1, :],
                               rtol=1e-5, atol=1e-6)
```

你会看到 K 的形状从 `(1, 2, 3, 2)` 变为 `(1, 2, 4, 2)`；两层中，旧三个位置的
K/V 都原样保留。最后的断言则验证：只算新位置并读取
缓存，确实能得到与整段重算一致的最后位置 logits（允许浮点运算的微小误差）。

## 2.2 NaiveKVCache：每层一对 K/V

打开 `minivllm/cache/kv_cache.py`，骨架已经给你了：

```python
class NaiveKVCache:
    """每层一对 (K, V)，形状 (batch, heads, seq_len, head_dim)，逐 token 变长。"""

    def __init__(self, num_layers):
        self.num_layers = num_layers
        self.k_list = [None] * num_layers  # 每层一个 (B, H, S, D) 或 None
        self.v_list = [None] * num_layers
```

结构是**每层各有一对 K/V 张量**：`k_list[i]` 保存第 `i` 层的所有 K，
`v_list[i]` 保存该层的所有 V。每个张量的形状都是 `(B, H, S, D)`——batch、头数、
序列长度、每头维度。刚建好时全是 `None`，表示各层都还没有缓存 token。

三个方法里，`seq_len` 和 `reset` 已经帮你写好了：

```python
def seq_len(self, layer_idx=0):
    """该层已经缓存了多少个 token。"""
    k = self.k_list[layer_idx]
    return 0 if k is None else k.shape[2]   # S 在第 2 维

def reset(self):
    """清空全部缓存。"""
    self.k_list = [None] * self.num_layers
    self.v_list = [None] * self.num_layers
```

你的任务是核心的那个：`append_and_get`。

## 2.3 实现 append_and_get

这个方法的合同（docstring 里写着的）：

```python
def append_and_get(self, layer_idx, k, v):
    """把该层新算的 (k, v) 拼到历史后面，存起来，返回完整 (k, v)。

    k, v: (B, H, L_new, D)。返回 (B, H, L_old + L_new, D)。
    """
```

实现前，先看清楚里面最关键的操作：`torch.cat([old_k, k], dim=2)`。

### 2.3.1 torch.cat：dim 指定形状中的哪一项变长

**`torch.cat` 把几个张量按顺序拼起来；`dim` 是拼接轴的编号，从 0 开始。
拼接后，`shape[dim]` 的长度相加，其他轴的长度保持不变。**

先看两张二维表。它们的形状都是 `(2, 2)`，也就是两行、两列：

```python
import torch

a = torch.tensor([[1, 2],
                  [3, 4]])
b = torch.tensor([[5, 6],
                  [7, 8]])

by_rows = torch.cat([a, b], dim=0)  # shape: (4, 2)
by_cols = torch.cat([a, b], dim=1)  # shape: (2, 4)
```

![同样的 a 和 b，dim=0 将 b 的行接在 a 下方得到四行两列，dim=1 将 b 的列接在 a 右侧得到两行四列](../../figures/out/w3_cat_dim_2d.png)

二维表的 `shape = (行数, 列数)`：

- **`dim=0` 选中行轴。** `shape[0]` 从 `2` 变成 `2+2=4`，所以把 b 的两行接在 a 的两行下方。
- **`dim=1` 选中列轴。** `shape[1]` 从 `2` 变成 `2+2=4`，所以把 b 的两列接在 a 的两列右侧。

拼接沿着已有的轴进行，二维表拼完仍然是二维表。这里参与拼接的普通非空张量，
**除选中的拼接轴外，其他轴的长度必须相同**；这是它们能对齐拼起来的条件。
这一规则也见 [PyTorch 的 torch.cat 官方说明](https://docs.pytorch.org/docs/stable/generated/torch.cat.html)。

### 2.3.2 回到 K/V：为什么这里写 dim=2？

`dim` 要结合**当前张量的完整形状**来读。K/V 的形状是 `(B, H, S, D)`：

| 轴编号 | 含义 | 本例的历史 K | 本例的新 K | 拼接后的 K |
|---|---|---|---|---|
| `0` | `B`：句子数 | `1` | `1` | `1` |
| `1` | `H`：头数 | `1` | `1` | `1` |
| **`2`** | **`S`：token 数** | **`3`** | **`1`** | **`4`** |
| `3` | `D`：每个向量的分量数 | `2` | `2` | `2` |

我们要把“法”接在“巴、黎、是”后面，增加的是 token 数 `S`，因此选
**`dim=2`，也就是形状中从左数的第 3 项**。句子数、头数、每个向量的长度都保持原样。

![K/V 的完整形状中 dim=2 对应序列 S，历史三个词与一个新词沿此轴拼接，得到四个词；每个 K 向量保持原值](../../figures/out/w3_cat_dim_kv.png)

图里固定了 `batch=0、head=0`，所以只看到一张 `(S, D)` 小表。
**这张小表的行轴，对应完整四维张量的第 2 轴。** 因而图上看起来是“向下加一行”，
代码里写的是 `dim=2`。

下面这段可以直接运行。`reshape` 在这里只补上长度为 1 的 `B、H` 两条轴，数字顺序不变：

```python
import torch

old_k = torch.tensor([[8, 3],
                      [9, 4],
                      [7, 2]]).reshape(1, 1, 3, 2)
new_k = torch.tensor([[8, 3]]).reshape(1, 1, 1, 2)  # 位置 3“法”的 K

all_k = torch.cat([old_k, new_k], dim=2)

print(all_k.shape)  # torch.Size([1, 1, 4, 2])
print(all_k[0, 0])  # 固定 batch 和 head，查看四个位置的 K
```

最后一行会显示 `[[8, 3], [9, 4], [7, 2], [8, 3]]`：三个旧位置在前，“法”的新位置在后。
原来的 K 向量都没有改变。V 的布局相同，也沿 `dim=2` 拼接。

### 2.3.3 接回 append_and_get

拆成三步，一步都不能少：

1. **读取该层历史 K**：`old_k = self.k_list[layer_idx]`；
2. **如果有旧的，把新的拼在后面**：`torch.cat([old_k, k], dim=2)`。
   `dim=2` 选中序列轴 $S$，把新位置接在历史位置后面。V 同理；
3. **更新缓存，并返回完整的 K/V**——注意返回的是"旧 + 新"的**完整**版本，
   因为注意力要用全部历史来算。

参考答案的全部逻辑就这几行（先自己写！）：

```python
old_k = self.k_list[layer_idx]
if old_k is not None:
    k = torch.cat([old_k, k], dim=2)
    v = torch.cat([self.v_list[layer_idx], v], dim=2)
self.k_list[layer_idx] = k
self.v_list[layer_idx] = v
return k, v
```

> ⚠️ **易踩坑：** 三个高频错误——
> ① `dim` 写错：K 的形状是 `(B, H, S, D)`，追加 token 要选序列轴 `dim=2`。
> `dim=1` 选的是头轴；本例历史与新张量的 `S` 分别为 3 和 1，误选它会因序列轴无法对齐而报错；
> ② 忘了**存回** `self.k_list[layer_idx]`，下次来还是空的；
> ③ 只返回新算的 `k` 而不是拼接后的完整版——那注意力就只看得见新词一个词了。

## 2.4 用测试验证你的实现

`tests/test_w3.py` 里的 `test_naive_cache_append_and_len` 把上面的合同钉死了，
我们逐段读一遍（这也是你调试时的对照表）：

```python
cache = kv_mod.NaiveKVCache(num_layers=2)
assert cache.seq_len() == 0                    # 刚建好，空空如也

k1 = torch.ones(1, 2, 3, 4)                    # (B=1, H=2, S=3, D=4)：先来 3 个词
v1 = torch.zeros(1, 2, 3, 4)
k, v = cache.append_and_get(0, k1, v1)
assert k.shape == (1, 2, 3, 4)                 # 首次写入没有历史，返回本次输入的 K/V
assert cache.seq_len() == 3

k2 = torch.ones(1, 2, 1, 4) * 2                # 又来 1 个新词（S=1）
k, v = cache.append_and_get(0, k2, k2)
assert k.shape == (1, 2, 4, 4)                 # 3 + 1 = 4，拼上了
assert cache.seq_len() == 4
assert torch.equal(k[0, 0, :3], torch.ones(3, 4))   # 旧的在前
assert torch.equal(k[0, 0, 3], torch.full((4,), 2.0))  # 新的在后

assert cache.seq_len(1) == 0                   # 第 1 层没人动过，还是空的
cache.reset()
assert cache.seq_len() == 0                    # 清空归零
```

两个细节值得停下来看一眼：

- "**旧的在前、新的在后**"被显式断言了。顺序很重要：注意力分数矩阵的第 $i$
  列对应第 $i$ 个词，位置排错了，词和词就张冠李戴了；
- **各层独立**。第 0 层存了 4 个词，第 1 层还是 0——`layer_idx` 参数指定
  本次读写的是哪一层的缓存。

> 💡 **你可能会问：为什么方法名叫 append_and_get，append 完直接 return 不就行了，"get"在哪？**
>
> "get"就体现在返回值是**完整历史**而不是新增部分。调用方（注意力层）拿到返回值后
> 直接拿去算注意力，不需要再回头访问 cache。一个方法把"存"和"取完整版"合并了，
> 调用处就只用写一行。

## 2.5 一句话交代：cat 的代价

`torch.cat` 每次都要**新申请一块更大的内存，把旧数据整个拷过去**。序列 1000 个词时，
第 1001 个词到来，要把前 1000 个词的 K/V 全搬一次家；第 1002 个词再搬一次……
搬家总开销又是平方级的。

本周我们忍它——因为比起"重算整段前向"，搬家的开销小得多，3 倍加速照样到手
（第 4 章实测）。但请记住这根刺：**连续存放 + 反复搬运**，这正是 Week 4
"分页 KV cache"要拔掉的刺。

> 📌 **对标 vLLM：** 真实 vLLM 的 KV cache 不用 `cat` 搬家，而是预分配一大块显存、
> 按固定大小的"块"（block）写入，逻辑位置到物理块的映射记在块表里——对应
> `vllm/v1/core/kv_cache_manager.py` 和 `vllm/v1/core/block_pool.py`。
> 那就是 Week 4 的主角，本周先记住"naive 的思想是对的，实现是笨的"。

> 📌 **划重点：** KV cache = 每层一对越攒越长的 K/V 张量；`append_and_get` 负责
> "拼进去、存起来、返回完整版"。decode 时只用新输入位置的 Q 读取完整 K/V，
> 旧 Q 不需要跨前向保存。

---

## 动手练习

1. 在 `minivllm/cache/kv_cache.py` 里实现 `NaiveKVCache.append_and_get`
   （照 2.3 节的三步，先别看答案）；
2. 跑：

```bash
.venv/bin/pytest tests/test_w3.py -k naive_cache
```

3. （思考题，不写代码）如果序列有 1000 个词、`num_layers=2`、每层的 K 形状是
   `(1, 4, 1000, 16)`，这个 cache 一共存了多少个浮点数？提示：K 和 V 各一份，
   每层一份。

## 参考答案

`reference/cache/kv_cache.py` 里的 `NaiveKVCache` 是标准答案，整个类只有 30 行。
**卡住 20 分钟再看**，重点对照：你拼的维度是不是 `dim=2`，存回和返回的是不是
"拼接后的完整版"。

---

👉 下一章：[第 3 章：prefill 与 decode——一次吃饱与一口一口吃](./03-prefill与decode-一次吃饱与一口一口吃.md)
