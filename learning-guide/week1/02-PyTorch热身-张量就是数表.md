# 第 2 章：PyTorch 热身——张量就是数表

> 本章你将：
> 1. 建立对**张量**（tensor）的第一直觉：它就是一张数表，几维就是几层表格；
> 2. 学会四样生存技能：**创建、索引、矩阵乘、搬 device**；
> 3. 亲手实现 `minivllm/tensor_ops.py` 里的 10 个函数，点亮本周第一批绿灯；
> 4. 为第 3 章埋下关键一发：`last_token_logits`——从模型输出里取出最后位置对所有候选 token 的评分；
> 5. 学会用 `softmax` 把分数变成比例，理解 `dim` 怎样决定哪些数放在一组计算。

---

## 2.1 张量就是数表

PyTorch 没用过？没关系。整个 PyTorch 里你 90% 的时间只跟一样东西打交道：**张量**。
而张量的本质一句话说完：

> **张量就是一张装数字的表。一维是一行数，二维是一张表格，三维是一摞表格。**

| 维度 | 长什么样 | 生活里的对应 | LLM 里的对应 |
|---|---|---|---|
| 1 维 | `[3, 1, 4, 1, 5]` | 一排格子 | 一句话的 token id 序列 |
| 2 维 | 3 行 4 列的表格 | Excel 表 | 一个矩阵（比如一层网络的权重） |
| 3 维 | 一摞表格 | 一沓 Excel 表 | 模型的一次输出：(批次, 位置, 词表) |

四维五维也有，但直觉不变：**每多一维，就是多一层"摞起来"**。
本课程不玩高维花活，最高就用到四维（Week 2 的注意力），到时候会再给你配形状解说。

在 torch 里，每个张量有三样随身信息，先混个脸熟：

- `t.shape`：形状，几行几列。比如 `torch.Size([2, 3])` 表示 2 行 3 列；
- `t.dtype`：格子里装的数的类型，比如 `torch.float32`（32 位小数）；
- `t.device`：这张表住在哪——`cpu`（内存）还是 `mps`（Mac 的 GPU）。

下面我们把这三样全部练到。打开你的战场 `minivllm/tensor_ops.py`，
里面有 11 个函数，其中 `best_device` 已经给好了，剩下 10 个都是 `TODO`——今天全灭。

---

## 2.2 创建：把 Python 列表变成张量

第一个函数 `make_tensor`：把嵌套列表变成张量。参考答案的核心就一行：

```python
return torch.tensor(data, dtype=dtype)
```

`torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)` 会做两件事：数清形状（2 行 2 列），
把每个数转成 `dtype` 指定的类型（这里是 `torch.float32`，即浮点数）。
**默认用 `float32` 是我们给 `make_tensor` 定的规则。** 直接调用 `torch.tensor` 而不写
`dtype` 时，PyTorch 会从数据推断类型：上面这样的整数列表会得到 `torch.int64`。
后面的 token id 正好需要整数类型，因为它们是编号。

配套的两个小跟班：

```python
torch.zeros((2, 3))   # 2 行 3 列全 0
torch.ones((2, 3))    # 2 行 3 列全 1
```

你可能会想：全 0 全 1 有什么用？用处大了——**先造一张形状正确的空表，再往里填数**，
是写张量代码常见的起手式。Week 4 的分页 KV cache 会预分配存储；
Week 3 先用 `torch.cat` 逐步拼接，两个版本会让你看到分配内存的不同代价。

> 💡 你可能会问：为什么默认是 `float32` 小数，不是整数？
>
> 因为权重、概率、隐藏向量主要用浮点数表示，本课程的张量热身先用 `float32`。
> 后面还会见到 `bfloat16`（一半体积、精度略低，跑大模型省内存，第 3 章加载 Qwen3 就用它）
> 和 `int64`（token id 是整数编号）。现在只需记住：**dtype 决定每个格子占多少内存、能装什么样的数。**

---

## 2.3 索引：从表格里挖数

从表格里挖数据，只用两个语法：`t[i]` 取第 i 行，`t[:, j]` 取第 j 列。

```python
t = torch.tensor([[1., 2., 3.],
                  [4., 5., 6.]])

t[1]      # 第 1 行（从 0 数起）：tensor([4., 5., 6.])
t[:, 0]   # 第 0 列：tensor([1., 4.])
```

两个要点：

1. **下标从 0 开始**：`t[0]` 是第一行，`t[1]` 是第二行。Python 老规矩。
2. **冒号 `:` 表示"这一维全要"**：`t[:, 0]` 读作"所有行、第 0 列"，
   结果就是竖着的那一列。

还有一个马上就会用的技巧：**负数下标从尾巴数**。`t[-1]` 是最后一行。
2.7 节的 `last_token_logits` 全靠它。

对应的两个战场函数：

```python
def select_row(t, i):
    return t[i]

def select_column(t, j):
    return t[:, j]
```

---

## 2.4 沿着轴计算：sum、mean 和 softmax 的 dim 参数

接下来实现 `row_sums`（每行求和）和 `column_means`（每列求平均）。它们都会把一组数合并成一个数，这类操作叫作**聚合**。

先记住 `sum` 和 `mean` 的规则：

> **对于 `sum` 和 `mean`，`dim` 指定的是“合并哪一维”，不是“最后留下哪一维”。**

这句话为什么重要？因为初学者很容易想：既然是“每行求和”，是不是应该写行所在的 `dim=0`？恰恰相反：**“每行”表示每一行最后各留一个结果，所以真正被合并的是列，也就是 `dim=1`。**

我们用一张成绩表把它看明白：

```python
scores = torch.tensor([
    [80., 90., 100.],   # 小明的 3 门成绩
    [60., 70.,  80.],   # 小红的 3 门成绩
])

scores.shape             # torch.Size([2, 3])
```

它有 2 行、3 列，形状是 `(2, 3)`：

```text
                 第 1 维：3 门科目
                      ↓
                语文  数学  英语
第 0 维：小明     80    90   100
2 名学生：小红     60    70    80
```

- 第 0 维有 2 个位置，表示两名学生（两行）；
- 第 1 维有 3 个位置，表示三门科目（三列）。

### 每名学生的总分：保留行，合并列

先不用 `dim`，只用上一节学过的索引手算：

```python
scores[0, :].sum()   # 80 + 90 + 100 = 270
scores[1, :].sum()   # 60 + 70 +  80 = 210
```

我们在每一行内部，把 3 门成绩合成了 1 个总分：

```text
[80, 90, 100]  ──求和──> 270
[60, 70,  80]  ──求和──> 210
```

两名学生仍然保留，被合并掉的是“科目”这一维，也就是第 1 维：

```python
scores.sum(dim=1)
# tensor([270., 210.])
```

形状也跟着从 `(2, 3)` 变成 `(2,)`：2 名学生，每人留下 1 个总分。

> **每行求和：行要保留，列要合并，所以用 `dim=1`。**

### 每门科目的平均分：保留列，合并行

这次我们希望每门科目留下一个结果。还是先手算：

```python
scores[:, 0].mean()   # (80 + 60) / 2 = 70
scores[:, 1].mean()   # (90 + 70) / 2 = 80
scores[:, 2].mean()   # (100 + 80) / 2 = 90
```

现在是在每一列内部，把 2 名学生的成绩合成 1 个平均分：

```text
 80    90   100
 60    70    80
 ↓     ↓     ↓
 70    80    90
```

三门科目仍然保留，被合并掉的是“学生”这一维，也就是第 0 维：

```python
scores.mean(dim=0)
# tensor([70., 80., 90.])
```

形状从 `(2, 3)` 变成 `(3,)`：3 门科目，每门留下 1 个平均分。

> **每列平均：列要保留，行要合并，所以用 `dim=0`。**

下面把两种情况放在一张图里对照。看图时先看绿色的“留下”，再看橙色的“合并”；橙色标签中的维度，就是应该填写的 `dim`：

![dim 决定合并谁：每行求和保留学生、合并科目，每列平均保留科目、合并学生](../../figures/out/w1_tensor_dim_sum.png)

### 不要背方向，问自己两个问题

以后再遇到 `sum` 或 `mean`，不要背“`dim=0` 按列、`dim=1` 按行”。按顺序问：

1. **谁应该各自得到一个结果？** 它就是要保留的维度；
2. **哪些数需要合并？** 它所在的维度就是 `dim`。

| 需求 | 谁留下 | 谁被合并 | 写法 | `(2, 3)` 的结果形状 |
|---|---|---|---|---|
| 每行求和 | 行（第 0 维） | 列（第 1 维） | `t.sum(dim=1)` | `(2,)` |
| 每列求和 | 列（第 1 维） | 行（第 0 维） | `t.sum(dim=0)` | `(3,)` |
| 每行平均 | 行（第 0 维） | 列（第 1 维） | `t.mean(dim=1)` | `(2,)` |
| 每列平均 | 列（第 1 维） | 行（第 0 维） | `t.mean(dim=0)` | `(3,)` |

把 `sum`、`mean` 的规律再压缩成一句口诀：

> **“每行/每列”说的是谁留下，`dim` 说的是谁被合并。**

### 用 shape 检查有没有写反

默认情况下（没有设置 `keepdim=True`），`sum` 和 `mean` 会让被合并的那一维消失：

> **结果形状 = 从原形状中删掉第 `dim` 个数字。**

对于形状为 `(2, 3)` 的 `scores`：

```python
scores.sum(dim=1).shape    # (2,)：删掉第 1 维的 3
scores.mean(dim=0).shape   # (3,)：删掉第 0 维的 2
```

这里特意用了 2×3 而不是 2×2 的表。因为方表无论留下行还是列，结果长度都是 2，只看形状不容易发现方向写反；行数和列数不同，检查起来更直观。

### `dim` 决定分组，sum 和 mean 决定算法

对相同的 `dim`，`sum` 和 `mean` 的分组方式完全相同：

```python
scores.sum(dim=1)     # 每行是一组，然后求和
scores.mean(dim=1)    # 每行是一组，然后求平均
```

所以可以把一次聚合拆成两件事来想：

- `dim`：哪些数要归到同一组；
- `sum` 或 `mean`：一组数最后怎样变成一个数。

对应到战场上的两个函数：

```python
def row_sums(t):
    # 每行留一个结果：保留行，合并列（第 1 维）
    return t.sum(dim=1)


def column_means(t):
    # 每列留一个结果：保留列，合并行（第 0 维）
    return t.mean(dim=0)
```

最后提前看一眼高维张量。以后遇到：

```python
x.shape == (batch, sequence, hidden)
```

那么 `x.mean(dim=-1)` 中的 `-1` 表示最后一维，也就是 `hidden`。它把每个 token 的一组 hidden 数值求平均，留下 `(batch, sequence)`。维度变多了，判断方法仍然没变：**先看谁要留下，再找谁被合并。**

### softmax：把一组分数变成总和为 1 的比例

前面的 `sum` 和 `mean` 都把一组数合成一个数。接下来认识 `torch.softmax`：**它给组里的每个分数算出一个非负的比例，这些比例加起来等于 1，也就是 100%。** Week 2 的注意力会用它来分配“看谁多少”。

计算方法是：**每个分数先取指数，再除以同组所有指数值的总和。** 公式写成：

$$
\text{softmax}(s_i) = \frac{e^{s_i}}{\sum_j e^{s_j}}
$$

这里 $e \approx 2.718$，$\sum_j$ 就是“把同一组里的各项加起来”。例如 `[2, 1, 0]` 会变成大约 `[0.6652, 0.2447, 0.0900]`：分数越高，分到的比例越大；分数相同，分到的比例也相同。

一张表有很多数，哪些数算“同一组”？还是由 `dim` 决定。为了方便看清比例，这次换成一张小分数表：

```python
import torch

scores = torch.tensor([
    [2., 1., 0.],
    [0., 0., 0.],
])

scores.shape   # torch.Size([2, 3])：2 行、3 列
```

**`dim=1`：每一行里的 3 个数是一组，各行独立算比例。** 第 1 维是列，固定住行号，沿着这一维取出整排数：

```python
weights_by_row = torch.softmax(scores, dim=1)
# tensor([[0.6652, 0.2447, 0.0900],
#         [0.3333, 0.3333, 0.3333]])

weights_by_row.sum(dim=1)   # tensor([1., 1.])：每行的和都是 1
weights_by_row.shape        # torch.Size([2, 3])：形状不变
```

第一行把 100% 按分数高低分出去；第二行三个分数一样，所以各得三分之一。每行都有自己的一份 100%，行与行之间独立计算。

**`dim=0`：每一列里的 2 个数是一组，各列独立算比例。** 第 0 维是行，固定住列号，沿着这一维取出竖着的数：

```python
weights_by_column = torch.softmax(scores, dim=0)
# tensor([[0.8808, 0.7311, 0.5000],
#         [0.1192, 0.2689, 0.5000]])

weights_by_column.sum(dim=0)   # tensor([1., 1., 1.])：每列的和都是 1
weights_by_column.shape        # torch.Size([2, 3])：形状也不变
```

这次第一列的 `[2, 0]` 是一组，第二列的 `[1, 0]` 是一组，第三列的 `[0, 0]` 是一组。每列加起来等于 1，每行的和则不保证等于 1。代码注释里的小数都做了四舍五入，实际计算结果可能有微小的浮点误差。

把相同 `dim` 下的三种操作放在一起，就能看出区别：

| 写法 | 哪些数是一组 | 一组数怎样处理 | 输出形状 |
|---|---|---|---|
| `scores.sum(dim=1)` | 每一行的 3 个数 | 合成 1 个总和 | `(2,)` |
| `scores.mean(dim=1)` | 每一行的 3 个数 | 合成 1 个平均数 | `(2,)` |
| `torch.softmax(scores, dim=1)` | 每一行的 3 个数 | 得到 3 个比例，组内和为 1 | `(2, 3)` |

> **`dim` 决定沿哪一维把数放在一起计算；具体的操作决定结果是什么样。** `sum`、`mean` 默认让这一维消失，softmax 保留每个位置，所以形状不变。

### `dim=-1`：选择最后一维

维度也可以从后往前编号：**`-1` 是最后一维，`-2` 是倒数第二维。** 对刚才这张二维表：

```text
形状：          (2,  3)
从前往后编号：   0   1
从后往前编号：  -2  -1
```

所以，这里写 `dim=-1` 和 `dim=1` 完全一样：

```python
weights = torch.softmax(scores, dim=-1)   # 每行的 3 个数放在一起算比例
weights.sum(dim=-1)                       # tensor([1., 1.])
```

`dim=-1` 选的是最后一条轴，参与计算的是这条轴上的所有位置；索引 `scores[:, -1]` 则是取每一行最后一个数，得到最后一列。

到 [Week 2 第 1 章的注意力](../week2/01-注意力-每个词都回头看看.md)，分数表会变成 `(B, H, Lq, Lkv)`：B 句话、H 个注意力头，每个查询（query）给每个键（key）一个分数。先记住最后两维：**行对应 query，列对应 key。**

每个 query 都要把自己的一份 100% 注意力分给所有 key，因此要沿最后的 `Lkv` 维计算：

```python
attention_scores = torch.zeros((1, 1, 2, 3))   # 1 句话、1 个头、2 个 query、3 个 key
attention_weights = torch.softmax(attention_scores, dim=-1)
attention_weights.shape                      # torch.Size([1, 1, 2, 3])
attention_weights.sum(dim=-1)                 # tensor([[[1., 1.]]])：两个 query 各有一份 100%
```

这里的 `dim=-1` 对四维张量也可以写成 `dim=3`。以后遇到“softmax 必须用 `dim=-1`”，要结合形状理解：**需要一起分配比例的那些数放在最后一维，所以选最后一维。** softmax 应该用哪个 `dim`，取决于你希望哪些数放在同一组。

---

## 2.5 矩阵乘：对应相乘再相加

`matmul` 是神经网络的第一主力运算（模型里每一层都在做它），规则一句话：

> **结果的第 i 行第 j 列 = a 的第 i 行 与 b 的第 j 列，对应相乘再相加。**

用式子写就是：

$$
C_{ij} = \sum_{k} A_{ik} \cdot B_{kj}
$$

别被 $\sum$ 吓到，它就是"把 k 从 0 数到尾，每一项乘起来再加"的缩写。
手算一个例子（这正是测试 `test_matmul` 里的断言）：

$a = \begin{bmatrix}1&2\\3&4\end{bmatrix}$，$b = \begin{bmatrix}5&6\\7&8\end{bmatrix}$：

- 第 0 行第 0 列 = $1\times5 + 2\times7 = 19$；
- 第 0 行第 1 列 = $1\times6 + 2\times8 = 22$；
- 第 1 行第 0 列 = $3\times5 + 4\times7 = 43$；
- 第 1 行第 1 列 = $3\times6 + 4\times8 = 50$。

结果 $\begin{bmatrix}19&22\\43&50\end{bmatrix}$。

形状规则也只有一句：**a 是 (m, k)，b 是 (k, n)，结果 (m, n)**——
中间那个 k 必须一样（不然"对应相乘"配不上对），结果取 a 的行数、b 的列数。

torch 里矩阵乘的写法是 `@` 运算符：

```python
def matmul(a, b):
    return a @ b
```

> 📌 划重点：矩阵乘不用你写循环，`@` 一个符号搞定。但"对应相乘再相加"这个直觉
> 要留着——Week 2 的注意力打分，本质上就是一大堆矩阵乘。

### 查表：把每个 token id 换成一整行数

想象去储物柜取东西：拿到编号 2，就打开 2 号柜。编号用来**选哪一格**，
不用拿它与柜子里的东西相乘。模型把 token id 变成向量，做的就是这样的**查表**。

先分清两个名字：**词表**规定“哪个 token 对应哪个 id”；**嵌入权重表**
（embedding weight）为每个 id 保存一行浮点数。假设词表有 8 个 token，
每行向量有 4 个数，那么嵌入权重表的形状就是 `(8, 4)`。

下面故意用整齐的小数字，方便你核对行号；真实模型里的这些数是训练学出来的：

```python
import torch

ids = torch.tensor([[1, 2]], dtype=torch.long)  # (1, 2)：一句话，两个编号
embedding_weight = torch.tensor([
    [ 0.,  1.,  2.,  3.],   # token 0 的向量
    [ 4.,  5.,  6.,  7.],   # token 1 的向量
    [ 8.,  9., 10., 11.],   # token 2 的向量
    [12., 13., 14., 15.],
    [16., 17., 18., 19.],
    [20., 21., 22., 23.],
    [24., 25., 26., 27.],
    [28., 29., 30., 31.],
])

vectors = embedding_weight[ids]
print(vectors)
# tensor([[[ 4.,  5.,  6.,  7.],
#          [ 8.,  9., 10., 11.]]])
print(tuple(vectors.shape))
# (1, 2, 4)
```

`torch.long` 就是 `torch.int64`。`embedding_weight[ids]` 把 `ids` 中的每个整数
当作行号：位置 0 的编号是 1，就取第 1 行；位置 1 的编号是 2，就取第 2 行。
**原来的 1 句话、2 个位置都保留，每个位置从一个编号变成了 4 个数。**

这也是后面 [`nn.Embedding`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)
的核心用法：输入整数 id，取出相应的向量。

| 运算 | 输入里的数起什么作用 | 形状规则 |
|---|---|---|
| 二维矩阵乘 `a @ b` | 参与乘加；中间的 `k` 必须相等 | `(m, k) @ (k, n)` → `(m, n)` |
| 从二维表查行 `table[ids]` | 作为整数行号；token id 必须满足 `0 ≤ id < V` | 表为 `(V, E)` 时，`ids` 的形状后追加 `E` |

这里的 `E` 是每个向量有多少个数，也叫**嵌入维度**；后面的 MiniTransformer 用
`hidden_size` 指定它。本例 `E=4`，所以 `(1, 2)` 查表后得到 `(1, 2, 4)`。
`ids @ embedding_weight` 的两个形状 `(1, 2)` 和 `(8, 4)` 不满足矩阵乘规则；
即使碰巧输入了 8 个 token，拿编号直接做乘加，也不是按编号取行的操作。

<details>
<summary>可选：查表为什么又能写成 one-hot 的矩阵乘？</summary>

**one-hot** 是一种编号的表示法：用长度为 `V` 的向量表示一个 id，只有该 id 对应
的位置是 1，其余全是 0。比如 `V=8` 时，id 2 表示为 `[0, 0, 1, 0, 0, 0, 0, 0]`。
拿它与嵌入权重表相乘，只有第 2 行被乘以 1，其余行都乘以 0，结果就是取第 2 行。

接着上面的代码跑：

```python
import torch.nn.functional as F

one_hot = F.one_hot(ids, num_classes=8).to(dtype=embedding_weight.dtype)
print(tuple(one_hot.shape))
# (1, 2, 8)
torch.testing.assert_close(one_hot @ embedding_weight, vectors)
```

[`F.one_hot`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.one_hot.html)
返回整数张量，所以先用 `.to(dtype=...)` 转成与权重相同的浮点类型；
`torch.testing.assert_close` 检查两种写法的结果是否一致，不一致就报错。
这次矩阵乘是 `(1, 2, 8) @ (8, 4)`，对齐的是词表大小 `8`。

这个写法帮助理解数学上的等价关系。模型用嵌入层按编号取行，省去为每个输入位置
展开 `V` 个数的步骤；词表很大时，这能避免构造巨大的 one-hot 张量。

</details>

> 📌 划重点：**查表让每个位置得到一个向量，位置数不变。**
> 模型怎样把向量进一步变成词表分数，第 3 章再接上。

---

## 2.6 device：这张表住在哪、在哪算

张量不止有形状和类型，还有"住址"：**device**。

- `cpu`：住在内存里，用 CPU 算；
- `mps`：由 PyTorch 的 MPS 后端管理，用 Apple GPU 算。

Apple Silicon 使用统一内存，CPU 和 GPU 共享物理内存，不是各有一根互不相通的内存条。
但在 PyTorch 中，CPU 张量和 MPS 张量仍属于不同 device，计算时要遵守对应的设备规则。

为什么要把表搬到 GPU？因为 GPU 擅长把矩阵乘里的大量乘加并行执行，
而 LLM 的计算中有大量矩阵乘。实际能快多少，要看模型大小、输入长度和硬件；
小张量甚至可能在 CPU 上更快。选用 GPU 时，模型和输入都要搬到对应设备。

搬运用 `.to()`：

```python
def to_device(t, device):
    return t.to(device)     # device 是字符串："cpu" 或 "mps"
```

`best_device` 已经给你写好了（不用填），看一眼它的逻辑：

```python
def best_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
```

有 GPU 就用 GPU，没有就退回 CPU——后面所有章节要设备时都喊它。

> ⚠️ 易踩坑：**两个张量做运算时，必须住在同一个 device 上。**
> 一个 cpu 张量 @ 一个 mps 张量会直接报错（"Expected all tensors to be on the same device"）。
> 第 3 章加载真实模型时你会看到：模型 `.to(device)` 搬一次，输入 ids 也 `.to(device)` 搬一次，
> 就是为了让他俩住一起。

---

## 2.7 last_token_logits：从很多排预测中取出最后一排

最后一个函数，也是下一章生成文本时最关键的一次索引操作。
先不要急着记答案，我们先弄明白：模型到底输出了什么。

### 模型不是只预测一次，而是每个位置都预测一次

假设输入模型的 token 是：

```text
[我, 爱, 你]
```

输入长度是 3。模型会为三个位置分别算出一排分数：

```text
位置 0：看到“我”之后，下一个 token 可能是什么？
位置 1：看到“我 爱”之后，下一个 token 可能是什么？
位置 2：看到“我 爱 你”之后，下一个 token 可能是什么？
```

如果词表中有 `V` 个候选 token，那么每个位置都有 `V` 个分数。
模型输出的 `logits` 形状是：

```text
(batch, seq_len, vocab_size)
   │       │          └── 词表大小：每个候选 token 一个分数
   │       └───────────── 输入长度：每个位置一排预测
   └───────────────────── 批次大小：这次输入了几句话
```

本周一次只输入一句话，所以形状可以写成 `(1, L, V)`：

- `1`：一句话；
- `L`：这句话有多少个 token；
- `V`：词表里有多少个候选 token——它是模型的固定属性，输入多长都不变。

### 为什么只需要最后一个位置？

仍然看输入 `[我, 爱, 你]`：

- 位置 0 在预测“我”后面是什么，但答案已经在输入里了，就是“爱”；
- 位置 1 在预测“我 爱”后面是什么，答案也已经在输入里了，就是“你”；
- 位置 2 在预测完整的“我 爱 你”后面是什么，这才是尚未出现的新 token。

所以：

> **生成下一个 token 时，只需要最后一个位置的那一排分数。**

### 用具体数字看三维 logits

为了方便观察，假设一次输入 1 句话，输入有 3 个位置，词表只有 4 个候选 token：

```python
logits = torch.tensor([
    [
        [0.1, 0.2, 0.3, 0.4],   # 第 0 句话，位置 0
        [1.1, 1.2, 1.3, 1.4],   # 第 0 句话，位置 1
        [2.1, 2.2, 2.3, 2.4],   # 第 0 句话，位置 2
    ]
])

logits.shape
# torch.Size([1, 3, 4])
```

把最外层的“第几句话”暂时拿掉，它就像下面这张表：

```text
                    词表里的 4 个候选 token
                 token 0  token 1  token 2  token 3
位置 0             0.1      0.2      0.3      0.4
位置 1             1.1      1.2      1.3      1.4
位置 2（最后）     2.1      2.2      2.3      2.4
```

我们要的就是最后一行：

```text
[2.1, 2.2, 2.3, 2.4]
```

### 把 `[0, -1, :]` 拆成三步

不要把下面的索引当成需要死记的口诀：

```python
logits[0, -1, :]
```

它只是在三个维度上依次做选择。

第一步，取第 0 句话：

```python
one_sentence = logits[0]
one_sentence.shape
# torch.Size([3, 4])
```

第二步，取这句话的最后一个位置：

```python
last_position = one_sentence[-1]
last_position.shape
# torch.Size([4])
```

`-1` 是 Python 的负数下标，表示最后一个位置。

第三步，`:` 表示这一维全部都要：

```python
last_position[:]
# tensor([2.1000, 2.2000, 2.3000, 2.4000])
```

把三步合起来就是：

```text
logits[ 0,  -1,  : ]
        │    │   └── 所有候选 token 的分数都保留
        │    └────── 最后一个位置
        └─────────── 第 0 句话
```

形状也跟着一步步变化：

```text
(1, 3, 4)
    ↓ 取第 0 句话
   (3, 4)
    ↓ 取最后一个位置
     (4,)
```

因此函数可以写成：

```python
def last_token_logits(logits):
    return logits[0, -1, :]
```

### 注意：它返回的不是下一个 token

`last_token_logits` 返回的是所有候选 token 的**分数**：

```python
tensor([2.1, 2.2, 2.3, 2.4])
```

这些分数就叫作 **logits**，它们还不是最终选中的 token。
下一章会用 `argmax` 选出分数最大的下标：

```python
last_logits = last_token_logits(logits)
next_token = torch.argmax(last_logits)

next_token
# tensor(3)
```

结果是 `3`，因为下标 3 对应的分数 `2.4` 最大。这里的 `3` 才是选中的 token 编号。

完整流程是：

```text
模型输出 logits
形状 (1, L, V)
        ↓ last_token_logits：只取分数
最后位置的全部词表分数
形状 (V,)
        ↓ argmax 或采样：根据分数做选择
下一个 token 的编号
一个整数
```

现在再用一句话概括这个函数：

> **`last_token_logits` 从第 0 句话中，取出最后一个位置对全部候选 token 的评分。**

> 💡 当前函数假设 `batch=1`。同时处理多句话时，如果每句最后一列都是有效 token，
> 可以用 `logits[:, -1, :]` 得到 `(batch, vocab_size)`。若句长不同并在右侧补了 padding，
> 则要按每句的最后有效位置取分数，不能直接拿补齐后的最后一列。

> 📌 对标 vLLM：真实 vLLM 同样只保留每个请求最新位置的 logits，再把它们送去采样。
> Week 6 我们手写 `Sampler` 时，输入就是这一份 `(V,)` 的分数表。

---

## 2.8 点亮绿灯

10 个函数填完，跑本周测试。先看“张量热身”相关的那批：

```bash
.venv/bin/pytest tests/test_w1.py -k "not generate"
```

`-k "not generate"` 的意思是"跳过名字里带 generate 的测试"（那两条是第 3 章的活）。
剩下的 9 条——`test_make_tensor`、`test_zeros_ones`、`test_select_row_column`、
`test_row_sums_column_means`、`test_matmul`、`test_to_device_roundtrip`、
`test_best_device_is_valid`、`test_last_token_logits`、`test_count_params`——应该全绿。

| 测试 | 考你哪个函数 |
|---|---|
| `test_make_tensor` | `make_tensor` |
| `test_zeros_ones` | `zeros` / `ones` |
| `test_select_row_column` | `select_row` / `select_column` |
| `test_row_sums_column_means` | `row_sums` / `column_means` |
| `test_matmul` | `matmul`（就是 2.5 节手算的那组数） |
| `test_to_device_roundtrip` | `to_device` |
| `test_best_device_is_valid` | `best_device`（已给出，本来就绿） |
| `test_last_token_logits` | `last_token_logits` |
| `test_count_params` | `count_params`（已给出，本来就绿） |

`test_count_params` 只读取模型构造时已注册的参数，不调用 `forward`，
因此不需要提前填写 Week 2 的模型计算方法。

> 💡 你可能会问：CURRICULUM 里说的 `pytest tests/test_w1.py -k tensor` 呢？
>
> `-k tensor` 只会命中 `test_make_tensor` 一条（其他测试名字里没有 "tensor"）。
> 它适合当你填完第一个函数时的"第一盏灯"；全部填完，还是用 `-k "not generate"`
> 一次看 9 条才过瘾。

---

## 动手练习

1. 填完 `minivllm/tensor_ops.py` 里的 10 个 `TODO`（`best_device` 已给出，不用动）。
   每个函数都是一行，但**要求自己先想 30 秒再看教程提示**。
2. 先跑 `.venv/bin/pytest tests/test_w1.py -k tensor` 点亮第一盏灯，
   再跑 `.venv/bin/pytest tests/test_w1.py -k "not generate"` 确认 9 条全绿。
3. 手算挑战（不许跑代码）：$a = \begin{bmatrix}2&0\\1&3\end{bmatrix}$，
   $b = \begin{bmatrix}1&4\\2&5\end{bmatrix}$，求 `a @ b`。
   算完用 `.venv/bin/python` 交互模式验证。再顺手回答：结果的形状由谁决定？
4. 把 2.4 节 softmax 的小分数表复制到交互环境，分别把 `dim` 设为 `0`、`1`、`-1`。
   先预测哪一组的和等于 1，再用 `sum` 验证。三种写法中，哪两种结果相同？输出形状会变吗？

## 参考答案

`reference/tensor_ops.py` 是标准答案，每个函数就一行。**卡住 20 分钟再看**，
重点对比：你的 `dim` 参数方向、`[0, -1, :]` 的下标顺序。

---

👉 下一章：[第 3 章：自回归——一个词一个词蹦出来](./03-自回归-一个词一个词蹦出来.md)
