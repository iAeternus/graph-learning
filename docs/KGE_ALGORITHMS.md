# 知识图谱嵌入 (Knowledge Graph Embedding) 算法

> 基于 `graph-learning` 项目 `BaseKGE` 框架，覆盖 9 种经典 KGE 模型的完整数学推导、直观解释、应用场景与 Python 实现。

---

## 目录

1. [知识图谱嵌入概述](#1-知识图谱嵌入概述)
2. [符号约定与问题定义](#2-符号约定与问题定义)
3. [算法详解](#3-算法详解)
   - [3.1 TransE — 平移嵌入](#31-transe--平移嵌入)
   - [3.2 TransH — 超平面平移](#32-transh--超平面平移)
   - [3.3 TransR — 关系空间平移](#33-transr--关系空间平移)
   - [3.4 DistMult — 双线性对角模型](#34-distmult--双线性对角模型)
   - [3.5 ComplEx — 复数嵌入](#35-complex--复数嵌入)
   - [3.6 RotatE — 复数旋转](#36-rotate--复数旋转)
   - [3.7 PairRE — 成对关系向量](#37-pairre--成对关系向量)
   - [3.8 ConvE — 二维卷积模型](#38-conve--二维卷积模型)
   - [3.9 QuatE — 四元数嵌入](#39-quate--四元数嵌入)
4. [模型对比总表](#4-模型对比总表)
5. [训练与评估](#5-训练与评估)
6. [项目代码结构](#6-项目代码结构)
7. [参考文献](#7-参考文献)

---

## 1. 知识图谱嵌入概述

知识图谱 (Knowledge Graph, KG) 以三元组 $(h, r, t)$ 的形式组织事实，其中 $h$（head）和 $t$（tail）为实体，$r$（relation）为关系类型。例如 `(北京, 位于, 中国)`。

**知识图谱嵌入**（KGE）的核心思想是将离散的实体和关系映射到连续的低维向量空间，使得三元组的语义结构得以保留。形式上，每个实体 $e \in \mathcal{E}$ 对应向量 $\mathbf{e} \in \mathbb{R}^d$，每个关系 $r \in \mathcal{R}$ 对应向量 $\mathbf{r} \in \mathbb{R}^d$（或更复杂的张量结构）。

一个 KGE 模型由一个**得分函数**（scoring function）$s(h, r, t): \mathcal{E} \times \mathcal{R} \times \mathcal{E} \to \mathbb{R}$ 定义，$s$ 越大表示三元组越可能为真。

### 关键设计维度

| 维度 | 类别 | 代表模型 |
|------|------|----------|
| **得分函数形式** | 平移距离 | TransE, TransH, TransR |
| | 双线性/张量分解 | DistMult, ComplEx |
| | 旋转/变换 | RotatE, PairRE, QuatE |
| | 卷积神经网络 | ConvE |
| **向量空间** | 实数空间 $\mathbb{R}^d$ | TransE, TransH, TransR, DistMult, PairRE, ConvE |
| | 复数空间 $\mathbb{C}^d$ | ComplEx, RotatE |
| | 四元数空间 $\mathbb{H}^d$ | QuatE |

### 关系模式建模能力

KGE 模型的核心评价维度之一是对以下关系模式（relational patterns）的建模能力：

- **对称性** (Symmetry)：$r(h, t) \implies r(t, h)$，如 `is_similar_to`
- **反对称性** (Antisymmetry)：$r(h, t) \implies \neg r(t, h)$，如 `parent_of`
- **逆关系** (Inversion)：$r_1(h, t) \iff r_2(t, h)$，如 `parent_of` ↔ `child_of`
- **组合性** (Composition)：$r_1(h, x) \land r_2(x, t) \implies r_3(h, t)$，如 `born_in` + `located_in` → `nationality`

---

## 2. 符号约定与问题定义

### 2.1 基本符号

| 符号 | 含义 |
|------|------|
| $\mathcal{E}$ | 实体集合，$|\mathcal{E}| = n_e$ |
| $\mathcal{R}$ | 关系集合，$|\mathcal{R}| = n_r$ |
| $\mathcal{T} = \{(h, r, t)\}$ | 训练三元组集合 |
| $\mathbf{h}, \mathbf{t} \in \mathbb{R}^d$ | 头/尾实体嵌入向量 |
| $\mathbf{r} \in \mathbb{R}^d$ | 关系嵌入向量 |
| $d$ | 嵌入维度 |
| $\|\cdot\|_p$ | $L_p$ 范数 |
| $\circ$ | Hadamard 积（逐元素乘积） |
| $\langle\cdot,\cdot\rangle$ | 向量内积 |

### 2.2 训练目标

给定训练集 $\mathcal{T}$，KGE 模型通常通过**负采样**（negative sampling）学习。对于每个正例三元组 $(h, r, t)$，随机替换头实体或尾实体生成 $k$ 个负例 $(h', r, t)$ 或 $(h, r, t')$。

**Margin Ranking Loss**（平移模型常用）：

$$\mathcal{L} = \sum_{(h,r,t) \in \mathcal{T}} \sum_{(h',r,t') \in \mathcal{T}^-} \max\left(0, \gamma - s(h,r,t) + s(h',r,t')\right)$$

其中 $\gamma > 0$ 为边际超参数，$\mathcal{T}^-$ 为负例集合。

**Binary Cross Entropy Loss**（双线性/卷积模型常用）：

$$\mathcal{L} = -\frac{1}{N}\sum_{i} \left[y_i \log \sigma(s_i) + (1-y_i) \log(1 - \sigma(s_i))\right]$$

其中 $y_i = 1$ 表示正例，$y_i = 0$ 表示负例，$\sigma(\cdot)$ 为 sigmoid 函数。

---

## 3. 算法详解

### 3.1 TransE — 平移嵌入

> **论文**: Bordes et al., *Translating Embeddings for Modeling Multi-relational Data*, NeurIPS 2013
>
> **核心思想**: 关系 = 头实体到尾实体在向量空间中的**平移向量**。

#### 3.1.1 数学推导

TransE 假设：若三元组 $(h, r, t)$ 成立，则应有：

$$\mathbf{h} + \mathbf{r} \approx \mathbf{t}$$

得分函数定义为负距离：

$$s(h, r, t) = -\|\mathbf{h} + \mathbf{r} - \mathbf{t}\|_p$$

其中 $p = 1$ 或 $p = 2$。实践中通常取 $p=1$（L1 范数）以获得更稀疏的梯度。

Lp范数定义为
$$
||x||_p = \left( \sum_{i = 1}^n |x_i|^p \right)^{\frac1{p}}
$$
**能量函数视角**：定义能量 $E(h,r,t) = \|\mathbf{h} + \mathbf{r} - \mathbf{t}\|$，能量越低表示三元组越合理。训练目标是最小化正例的能量并最大化负例的能量。

**约束条件**：

$$\|\mathbf{h}\|_2 = 1,\quad \|\mathbf{r}\|_2 = 1,\quad \|\mathbf{t}\|_2 = 1$$

嵌入被归一化到单位超球面上，防止训练过程中向量范数无限增长，并使 margin loss 的 $\gamma$ 具有实际意义。

#### 3.1.2 直观解释

可以将 TransE 想象为：将知识图谱中的实体放在一个空间中，关系就是 "从 A 到 B 的箭头"。若 `北京 --位于--> 中国` 成立，则 $\mathbf{v}_{\text{北京}} + \mathbf{v}_{\text{位于}} \approx \mathbf{v}_{\text{中国}}$。

`北京` 在空间中从自己的位置出发，沿着 `位于` 这个方向移动，应该落在 `中国` 附近。

#### 3.1.3 优缺点

| 优点 | 缺点 |
|------|------|
| 参数少（$O(n_e d + n_r d)$），训练快 | 无法建模 1-N、N-1、N-N 复杂关系 |
| 模型简洁，易于理解和实现 | 无法建模对称关系（$r(h,t) \land r(t,h)$） |
| 在大规模稀疏 KG 上表现良好 | 无法建模组合关系模式 |

**为何无法建模 1-N 关系？** 假设关系 `student_of` 连接多个学生到同一个老师。对于 $(s_1, \text{student\_of}, T)$ 和 $(s_2, \text{student\_of}, T)$，TransE 要求 $\mathbf{s}_1 + \mathbf{r} = \mathbf{T}$ 且 $\mathbf{s}_2 + \mathbf{r} = \mathbf{T}$，则必有 $\mathbf{s}_1 = \mathbf{s}_2$。这意味着所有该老师的学生会得到相同的嵌入，丢失了个体差异。

#### 3.1.4 应用场景

- **大规模稀疏 KG**（如 Freebase, Wikidata 子集）的初步嵌入
- **1-to-1 关系**为主的领域知识图谱（如药物-靶点关系）
- 需快速迭代的实验场景
- 作为基线模型评估更复杂方法的效果提升

#### 3.1.5 Python 实现

```python
# src/graph_learning/models/kg/trans_e.py

class TransE(BaseKGE):
    """得分 = gamma - ||h + r - t||_p"""

    def __init__(self, num_entities, num_relations, embedding_dim=100,
                 gamma=12.0, p_norm=1):
        self.p_norm = p_norm
        super().__init__(num_entities, num_relations, embedding_dim, gamma=gamma)

    def reset_parameters(self):
        bound = 6.0 / (self.embedding_dim ** 0.5)
        nn.init.uniform_(self.entity_embedding.weight, -bound, bound)
        F.normalize(self.entity_embedding.weight.data, p=2, dim=-1)
        nn.init.uniform_(self.relation_embedding.weight, -bound, bound)

    def score(self, h, r, t):
        return self.gamma - torch.norm(h + r - t, p=self.p_norm, dim=-1)
```

---

### 3.2 TransH — 超平面平移

> **论文**: Wang et al., *Knowledge Graph Embedding by Translating on Hyperplanes*, AAAI 2014
>
> **核心思想**: 每个关系定义一个**超平面**，实体投影到该超平面后再做平移，使同一实体在不同关系中扮演不同角色。

#### 3.2.1 数学推导

TransH 为每个关系 $r$ 引入两个向量：

- **平移向量** $\mathbf{r} \in \mathbb{R}^d$：在关系超平面上的平移
- **法向量** $\mathbf{w}_r \in \mathbb{R}^d$：定义关系超平面的方向（$\|\mathbf{w}_r\|_2 = 1$）

实体在关系 $r$ 的超平面上的投影：

$$\mathbf{h}_\perp = \mathbf{h} - \mathbf{w}_r^\top \mathbf{h} \cdot \mathbf{w}_r$$

$$\mathbf{t}_\perp = \mathbf{t} - \mathbf{w}_r^\top \mathbf{t} \cdot \mathbf{w}_r$$

> **几何意义**：$\mathbf{w}_r^\top \mathbf{h}$ 是 $\mathbf{h}$ 在法向量方向的投影长度（标量），乘以 $\mathbf{w}_r$ 得到法向量方向的分量。从 $\mathbf{h}$ 中减去该分量，得到 $\mathbf{h}$ 在超平面上的投影。

得分函数：

$$s(h, r, t) = -\|\mathbf{h}_\perp + \mathbf{r} - \mathbf{t}_\perp\|_p$$

**推导过程**：

1. 设超平面 $P_r = \{\mathbf{x} \in \mathbb{R}^d \mid \mathbf{w}_r^\top \mathbf{x} = 0\}$
2. 任意向量 $\mathbf{v}$ 在该超平面上的正交投影为 $\mathbf{v}_\perp = \mathbf{v} - \frac{\mathbf{w}_r^\top \mathbf{v}}{\|\mathbf{w}_r\|^2}\mathbf{w}_r$
3. 由 $\|\mathbf{w}_r\| = 1$ 得 $\mathbf{v}_\perp = \mathbf{v} - (\mathbf{w}_r^\top \mathbf{v})\mathbf{w}_r$
4. 在投影后的超平面上使用 TransE 假设：$\mathbf{h}_\perp + \mathbf{r} \approx \mathbf{t}_\perp$

**约束与正则化**：

- $\|\mathbf{h}\|_2 \leq 1$，$\|\mathbf{t}\|_2 \leq 1$
- $|(\mathbf{w}_r^\top \mathbf{r})| / \|\mathbf{r}\|_2 \leq \epsilon$（确保 $\mathbf{r}$ 在超平面内）
- 软约束：$\sum_r \left[\frac{(\mathbf{w}_r^\top \mathbf{r})^2}{\|\mathbf{r}\|_2^2} - \epsilon^2\right]_+ = 0$

#### 3.2.2 直观解释

TransH 将每个关系视为一个切面（超平面）。同一实体在不同关系中，会被投影到不同的切面上。例如，实体 `北京` 在关系 `位于` 中可能需要表达其地理位置属性，而在关系 `是首都` 中需要表达其政治地位属性——两次投影捕捉了不同侧面的语义。

#### 3.2.3 优缺点

| 优点 | 缺点 |
|------|------|
| 缓解了 TransE 对 1-N/N-1/N-N 的建模困难 | 仍假设实体和关系在同一空间 |
| 参数仅增加 $O(n_r d)$ | 投影是线性的，表达能力有限 |
| 训练效率与 TransE 接近 | 超平面假设不能处理所有关系类型 |

#### 3.2.4 应用场景

- 关系类型多样的**通用知识图谱**
- 实体在不同关系下有**多义性**的场景（如人物同时是作者、编辑、审稿人）
- 需要比 TransE 更好表达能力但计算预算有限的场景

#### 3.2.5 Python 实现

```python
# src/graph_learning/models/kg/trans_h.py

class TransH(BaseKGE):
    """得分 = gamma - ||h_proj + r - t_proj||_p"""

    def _build_relation_embedding(self):
        return nn.ModuleDict({
            "r": self._make_embedding(self.num_relations, self.embedding_dim),
            "w": self._make_embedding(self.num_relations, self.embedding_dim),
        })

    @staticmethod
    def _project(e, w):
        """e_proj = e - (w^T e) w"""
        dot = torch.sum(e * w, dim=-1, keepdim=True)
        return e - dot * w

    def score(self, h, rel, t):
        r, w = rel["r"], F.normalize(rel["w"], p=2, dim=-1)
        return self.gamma - torch.norm(
            self._project(h, w) + r - self._project(t, w),
            p=self.p_norm, dim=-1,
        )
```

---

### 3.3 TransR — 关系空间平移

> **论文**: Lin et al., *Learning Entity and Relation Embeddings for Knowledge Graph Completion*, AAAI 2015
>
> **核心思想**: 实体和关系应位于**不同的向量空间**。通过关系特定的投影矩阵将实体从"实体空间"映射到"关系空间"。

#### 3.3.1 数学推导

TransR 定义两个不同的空间：

- **实体空间** $\mathbb{R}^k$：$\mathbf{h}, \mathbf{t} \in \mathbb{R}^k$
- **关系空间** $\mathbb{R}^d$：$\mathbf{r} \in \mathbb{R}^d$（通常 $k \neq d$）

每个关系 $r$ 关联一个投影矩阵 $\mathbf{M}_r \in \mathbb{R}^{d \times k}$：

$$\mathbf{h}_r = \mathbf{M}_r \mathbf{h}, \quad \mathbf{t}_r = \mathbf{M}_r \mathbf{t}$$

得分函数：

$$s(h, r, t) = -\|\mathbf{h}_r + \mathbf{r} - \mathbf{t}_r\|_p = -\|\mathbf{M}_r \mathbf{h} + \mathbf{r} - \mathbf{M}_r \mathbf{t}\|_p$$

**约束条件**：

$$\|\mathbf{h}\|_2 \leq 1,\quad \|\mathbf{t}\|_2 \leq 1,\quad \|\mathbf{r}\|_2 \leq 1,\quad \|\mathbf{h}_r\|_2 \leq 1,\quad \|\mathbf{t}_r\|_2 \leq 1$$

**初始化策略**：$\mathbf{M}_r$ 初始化为单位矩阵 $\mathbf{I}_{d \times k}$（或当 $d \neq k$ 时截断 / 填充）。

#### 3.3.2 直观解释

想象每个关系是一个"翻译任务"，需要不同语言之间的词典。实体空间是"源语言"，关系空间是"目标语言"，$\mathbf{M}_r$ 就是词典（投影矩阵）。`北京` 在"空间关系"下表达为地理坐标，在"政治关系"下表达为首都属性。

#### 3.3.3 优缺点

| 优点 | 缺点 |
|------|------|
| 最强的平移模型表达能力 | 参数量大（$O(n_e k + n_r(dk + d))$） |
| 实体空间 $\neq$ 关系空间，语义分离 | 每个关系一个矩阵，空间复杂度高 |
| 可处理多种复杂关系模式 | 训练速度慢，容易过拟合 |

#### 3.3.4 应用场景

- **关系异质性高**的知识图谱（不同关系需要的语义空间完全不同）
- 训练数据充足的场景（可支撑大参数量）
- CTransR（TransR 变体）：对关系进行聚类，同一类关系共享投影矩阵，平衡表达能力与参数量

#### 3.3.5 Python 实现

```python
# src/graph_learning/models/kg/trans_r.py

class TransR(BaseKGE):
    """得分 = gamma - ||M_r·h + r - M_r·t||_p"""

    def _build_relation_embedding(self):
        return nn.ModuleDict({
            "r": self._make_embedding(self.num_relations, self.relation_dim),
            "M": self._make_embedding(
                self.num_relations,
                self.relation_dim * self.embedding_dim,  # 展平存储
            ),
        })

    def _project(self, e, proj_weight):
        """e_r = M_r @ e"""
        B = e.size(0)
        M = proj_weight.view(B, self.relation_dim, self.embedding_dim)
        return torch.bmm(M, e.unsqueeze(-1)).squeeze(-1)

    def score(self, h, rel, t):
        r, M = rel["r"], rel["M"]
        return self.gamma - torch.norm(
            self._project(h, M) + r - self._project(t, M),
            p=self.p_norm, dim=-1,
        )
```

---

### 3.4 DistMult — 双线性对角模型

> **论文**: Yang et al., *Embedding Entities and Relations for Learning and Inference in Knowledge Bases*, ICLR 2015
>
> **核心思想**: 将关系编码为**对角矩阵**，三元组得分为三线性乘积。

#### 3.4.1 数学推导

DistMult 的得分函数是一个三线性乘积，其中关系被限制为对角张量：

$$s(h, r, t) = \sum_{i=1}^{d} h_i \cdot r_i \cdot t_i = \mathbf{h}^\top \operatorname{diag}(\mathbf{r}) \;\mathbf{t}$$

**张量分解视角**：

知识图谱的三元组可以看作一个三阶张量 $\mathcal{X} \in \{0,1\}^{n_e \times n_r \times n_e}$，其中 $\mathcal{X}_{hrt} = 1$ 表示三元组成立。

DistMult 等价于该张量的 **CP 分解** 的特例——关系的因子矩阵被限制为对角形式。更准确地说，DistMult 对应于 RESCAL 模型中关系矩阵 $\mathbf{W}_r$ 被限制为对角矩阵的特殊情况。

在 RESCAL 中，$s(h,r,t) = \mathbf{h}^\top \mathbf{W}_r \mathbf{t}$，其中 $\mathbf{W}_r \in \mathbb{R}^{d \times d}$ 是满矩阵。DistMult 令 $\mathbf{W}_r = \operatorname{diag}(\mathbf{r})$，从而将参数量从 $O(d^2)$ 降至 $O(d)$。

**得分函数的对称性**：

$$s(h, r, t) = \mathbf{h}^\top \operatorname{diag}(\mathbf{r}) \;\mathbf{t} = \mathbf{t}^\top \operatorname{diag}(\mathbf{r}) \;\mathbf{h} = s(t, r, h)$$

因此 DistMult 天然只能建模**对称关系**。

#### 3.4.2 直观解释

将三元组得分看作：取头实体和尾实体在每个维度上的值，分别乘以关系的权重，然后求和。"关系"就像是对每个特征维度的重要性打分——某个维度上关系强则乘积大。

#### 3.4.3 优缺点

| 优点 | 缺点 |
|------|------|
| 计算高效（$O(d)$），可规模化 | **只能建模对称关系** |
| 参数量少 | 无法处理反对称、逆关系 |
| 与 CP 分解直接关联，理论清晰 | 在有向图上表现不如复数模型 |

#### 3.4.4 应用场景

- **对称关系**为主的知识图谱（如 `is_friend_of`, `is_similar_to`, `co_occur`）
- 推荐系统中的用户-物品交互矩阵分解
- 作为其他复杂模型的对比基线
- 与 ComplEx 配合使用：对称关系用 DistMult，非对称用 ComplEx

#### 3.4.5 Python 实现

```python
# src/graph_learning/models/kg/dist_mult.py

class DistMult(BaseKGE):
    """得分 = sum(h_i * r_i * t_i) = h^T diag(r) t"""

    def score(self, h, r, t):
        return torch.sum(h * r * t, dim=-1)
```

---

### 3.5 ComplEx — 复数嵌入

> **论文**: Trouillon et al., *Complex Embeddings for Simple Link Prediction*, ICML 2016
>
> **核心思想**: 将 DistMult 推广到**复数空间**，利用复数的共轭对称性解决 DistMult 只能建模对称关系的问题。

#### 3.5.1 数学推导

在 ComplEx 中，实体和关系嵌入均为复数向量：

$$\mathbf{h}, \mathbf{r}, \mathbf{t} \in \mathbb{C}^d$$

得分函数是 Hermitian 乘积的实部（等价于 DistMult 在复数空间的推广）：

$$s(h, r, t) = \operatorname{Re}\left(\sum_{i=1}^{d} h_i \cdot r_i \cdot \overline{t}_i\right) = \operatorname{Re}\left(\langle \mathbf{h}, \mathbf{r}, \overline{\mathbf{t}} \rangle\right)$$

其中 $\overline{t}_i$ 为 $t_i$ 的复共轭。

**为什么需要共轭？** 使用尾实体共轭是关键设计：

- 对于**对称关系** $r$：若 $s(h,r,t) = s(t,r,h)$，则要求 $\operatorname{Re}(\langle\mathbf{h},\mathbf{r},\overline{\mathbf{t}}\rangle) = \operatorname{Re}(\langle\mathbf{t},\mathbf{r},\overline{\mathbf{h}}\rangle)$——这对于纯实数 $\mathbf{r}$ 是成立的（此时 ComplEx 退化为 DistMult）
- 对于**反对称关系** $r$：若 $s(h,r,t) = -s(t,r,h)$，则要求 $\mathbf{r}$ 有非零虚部

**实数展开**：设 $\mathbf{h} = \mathbf{h}_{\text{re}} + i\mathbf{h}_{\text{im}}$，同理于 $\mathbf{r}, \mathbf{t}$：

$$\begin{aligned}
s(h,r,t) &= \operatorname{Re}\left(\sum_j (h_{\text{re},j} + i h_{\text{im},j})(r_{\text{re},j} + i r_{\text{im},j})(t_{\text{re},j} - i t_{\text{im},j})\right) \\[4pt]
&= \sum_j \Big[(h_{\text{re},j} r_{\text{re},j} - h_{\text{im},j} r_{\text{im},j}) t_{\text{re},j} \\
&\qquad\quad + (h_{\text{re},j} r_{\text{im},j} + h_{\text{im},j} r_{\text{re},j}) t_{\text{im},j}\Big]
\end{aligned}$$

实际实现时，将实部和虚部拼接存储在 $2d$ 维向量中：`[re_part | im_part]`。

**关系模式分析**：

设 $\mathbf{r}$ 的相位角为 $\theta_r$（即每个分量 $r_j = |r_j| e^{i\theta_j}$）：

- 若所有 $\theta_j = 0$ 或 $\pi$（即 $\mathbf{r}$ 为纯实数），则 $s(h,r,t) = s(t,r,h)$ → **对称**
- 若存在 $\theta_j \neq 0, \pi$，则 $s(h,r,t) \neq s(t,r,h)$ → **非对称**
- 逆关系 $r_1$ 和 $r_2$ 可通过 $\mathbf{r}_1 = \overline{\mathbf{r}_2}$ 建模

#### 3.5.2 直观解释

复数可以理解为带有"方向"和"相位"的二维向量。关系嵌入的实部控制对称程度，虚部控制方向性。如果关系是纯实数的（如 `is_similar_to`），则 $h$ 和 $t$ 互换不影响得分；如果关系有虚部（如 `parent_of`），则交换 $h$ 和 $t$ 会改变得分符号。

#### 3.5.3 优缺点

| 优点 | 缺点 |
|------|------|
| 可建模对称与反对称关系 | 无法建模组合模式（composition） |
| 参数效率高（$O(n_e d + n_r d)$） | 仅支持 Hermitian 内积形式的交互 |
| 理论基础坚实（谱定理、Hermitian 形式） | 对层次关系的建模能力有限 |

#### 3.5.4 应用场景

- **通用知识图谱补全**（WN18RR, FB15k-237 等基准数据集上表现优秀）
- 既有对称关系又有反对称关系的混合知识图谱
- 推荐系统中建模用户-物品的双向交互
- 需快速推理的工业场景

#### 3.5.5 Python 实现

```python
# src/graph_learning/models/kg/compl_ex.py

class ComplEx(BaseKGE):
    """得分 = Re(Σ h_i * r_i * conj(t_i))"""

    def __init__(self, num_entities, num_relations, embedding_dim=100, gamma=12.0):
        super().__init__(num_entities, num_relations, embedding_dim * 2, gamma=gamma)

    @property
    def real_dim(self):
        return self.embedding_dim // 2

    def score(self, h, r, t):
        d = self.real_dim
        h_re, h_im = h[:, :d], h[:, d:]
        r_re, r_im = r[:, :d], r[:, d:]
        t_re, t_im = t[:, :d], t[:, d:]
        # Re(h * r * conj(t))
        return torch.sum(
            (h_re * r_re - h_im * r_im) * t_re +
            (h_re * r_im + h_im * r_re) * t_im,
            dim=-1,
        )
```

---

### 3.6 RotatE — 复数旋转

> **论文**: Sun et al., *RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space*, ICLR 2019
>
> **核心思想**: 将关系建模为复数空间中从**头实体到尾实体的旋转**，灵感来源于欧拉恒等式 $e^{i\theta} = \cos\theta + i\sin\theta$。

#### 3.6.1 数学推导

RotatE 定义实体嵌入为复数向量 $\mathbf{h}, \mathbf{t} \in \mathbb{C}^d$，关系嵌入为单位模长的复数向量 $\mathbf{r} \in \mathbb{C}^d$，满足 $|r_j| = 1$（即 $\mathbf{r}$ 的每个分量都在复平面单位圆上）：

$$r_j = e^{i\theta_{r,j}} = \cos\theta_{r,j} + i\sin\theta_{r,j}$$

得分函数为：

$$s(h, r, t) = -\|\mathbf{h} \circ \mathbf{r} - \mathbf{t}\|_2$$

其中 $\circ$ 表示逐元素的复数乘法（Hadamard 积在复数空间的推广）。

**复数乘法即旋转**：对于单个维度 $j$：

$$h_j \cdot r_j = |h_j| e^{i\phi_{h,j}} \cdot e^{i\theta_{r,j}} = |h_j| e^{i(\phi_{h,j} + \theta_{r,j})}$$

因此 $h_j \cdot r_j$ 的效果是将 $h_j$ 的相位旋转 $\theta_{r,j}$ 度，保持模长不变（因 $|r_j|=1$）。

**距离计算**（实数展开）：

$$\begin{aligned}
\|\mathbf{h} \circ \mathbf{r} - \mathbf{t}\| &= \sqrt{\sum_j \left|h_j r_j - t_j\right|^2} \\
&= \sqrt{\sum_j \left[(h_{\text{re},j}r_{\text{re},j} - h_{\text{im},j}r_{\text{im},j} - t_{\text{re},j})^2 + (h_{\text{re},j}r_{\text{im},j} + h_{\text{im},j}r_{\text{re},j} - t_{\text{im},j})^2\right]}
\end{aligned}$$

其中 $r_{\text{re},j} = \cos\theta_{r,j}$，$r_{\text{im},j} = \sin\theta_{r,j}$。

**关系模式建模能力**：

- **对称关系**：要求 $\mathbf{r} \circ \mathbf{r} = \mathbf{1}$，即 $r_j = \pm 1$（$\theta_j = 0$ 或 $\pi$）
- **反对称关系**：$r_j \neq \pm 1$
- **逆关系**：$\mathbf{r}_2 = \overline{\mathbf{r}_1}$（取共轭即反转旋转方向）
- **组合关系**：$\mathbf{r}_3 \approx \mathbf{r}_1 \circ \mathbf{r}_2$（旋转的合成）

RotatE 是首个同时支持对称、反对称、逆和组合四种关系模式的模型。

#### 3.6.2 直观解释

将每个实体想象为复平面上的一个点（由其相位角决定方向，模长决定强度），每个关系定义了在复平面上的旋转操作。`北京 --位于--> 中国` 解释为：`北京` 在空间中旋转一个"位于"角度后，靠近 `中国`。

"旋转"比 TransE 的"平移"更适合建模循环/层次结构（如 `子公司 → 母公司 → 集团公司` 的旋转累积即组合性）。

#### 3.6.3 优缺点

| 优点 | 缺点 |
|------|------|
| 可建模所有四种基本关系模式 | 仅支持 2D 旋转（复数 = 二维） |
| 理论优美（群论：单位圆上的旋转群 U(1)） | 每个维度独立旋转，无跨维度交互 |
| 在多个基准数据集上达到 SOTA | 负采样损失函数设计较为关键 |
| 自对抗负采样提升训练效率 | 嵌入维度需为偶数 |

#### 3.6.4 应用场景

- **层次关系丰富的知识图谱**（如 WordNet 的 hyponym/hypernym）
- 需要建模**关系组合推理**的场景（如多跳推理）
- 链接预测任务（在 FB15k-237, WN18RR 上表现优异）
- 时序知识图谱中建模时间演化（旋转角度可表示时间推进）

#### 3.6.5 Python 实现

```python
# src/graph_learning/models/kg/rotat_e.py

class RotatE(BaseKGE):
    """得分 = gamma - ||h ∘ r - t||"""

    def _build_relation_embedding(self):
        # 关系仅存储相位角 θ，forward 时转换为 cosθ + i·sinθ
        return self._make_embedding(self.num_relations, self.real_dim)

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.uniform_(self.relation_embedding.weight, 0, 2 * math.pi)

    def score(self, h, r_theta, t):
        d = self.real_dim
        h_re, h_im = h[:, :d], h[:, d:]
        t_re, t_im = t[:, :d], t[:, d:]
        r_re, r_im = torch.cos(r_theta), torch.sin(r_theta)

        h_rot_re = h_re * r_re - h_im * r_im
        h_rot_im = h_re * r_im + h_im * r_re

        return self.gamma - torch.sqrt(
            (h_rot_re - t_re)**2 + (h_rot_im - t_im)**2 + self.epsilon
        ).sum(dim=-1)
```

---

### 3.7 PairRE — 成对关系向量

> **论文**: Chao et al., *PairRE: Knowledge Graph Embeddings via Paired Relation Vectors*, ACL 2021
>
> **核心思想**: 每个关系关联**两个向量** $(\mathbf{r}^H, \mathbf{r}^T)$，分别缩放头实体和尾实体。以极简的设计达到与 RotatE 相当的表达能力。

#### 3.7.1 数学推导

PairRE 为每个关系 $r$ 定义一对向量 $\mathbf{r}^H, \mathbf{r}^T \in \mathbb{R}^d$：

$$s(h, r, t) = -\|\mathbf{h} \circ \mathbf{r}^H - \mathbf{t} \circ \mathbf{r}^T\|_p$$

其中 $\circ$ 为 Hadamard 积（逐元素乘积）。

**关系模式分析**：

- **对称关系**：若 $s(h,r,t) = s(t,r,h)$，需要 $\mathbf{r}^H \approx \mathbf{r}^T$（即两个向量相等）
- **反对称关系**：$\mathbf{r}^H \neq \mathbf{r}^T$
- **逆关系**：若 $r_1$ 的逆是 $r_2$，则 $\mathbf{r}_1^H \approx \mathbf{r}_2^T$ 且 $\mathbf{r}_1^T \approx \mathbf{r}_2^H$
- **组合关系**：若 $r_3 = r_1 \circ r_2$（组合），则 $\mathbf{r}_3^H \approx \mathbf{r}_1^H \circ \mathbf{r}_2^H$ 且 $\mathbf{r}_3^T \approx \mathbf{r}_1^T \circ \mathbf{r}_2^T$

**初始化策略**：$\mathbf{r}^H$ 和 $\mathbf{r}^T$ 初始化为全 1 向量（即恒等变换：$\mathbf{h} \circ \mathbf{1} = \mathbf{h}$）。

#### 3.7.2 直观解释

PairRE 的核心思想可以用一个类比来理解：如果把头实体和尾实体的每个维度看作"特征"，那么 $r^H$ 和 $r^T$ 分别对这些特征进行"缩放"。同一个关系，对头实体可以放大某些维度而缩尾实体的相应维度，从而产生不对称性。

#### 3.7.3 优缺点

| 优点 | 缺点 |
|------|------|
| 纯实数运算，计算快 | 表达能力弱于 RotatE（乘法 vs 旋转） |
| 实现极简单 | 可能不适合需要严格旋转对称的场景 |
| 参数仅 $2n_r d$ | 关系向量初始化需精心设计 |
| 实验上与 RotatE 相当甚至更优 | 对超参数较敏感 |

#### 3.7.4 应用场景

- **大规模生产环境**（实数运算、推理快）
- 算力有限但需要高质量嵌入的工业场景
- 作为 RotatE 的轻量替代方案
- 推荐系统中的知识增强协同过滤

#### 3.7.5 Python 实现

```python
# src/graph_learning/models/kg/pair_re.py

class PairRE(BaseKGE):
    """得分 = gamma - ||h ∘ r^H - t ∘ r^T||_p"""

    def _build_relation_embedding(self):
        return nn.ModuleDict({
            "rh": self._make_embedding(self.num_relations, self.embedding_dim),
            "rt": self._make_embedding(self.num_relations, self.embedding_dim),
        })

    def score(self, h, rel, t):
        return self.gamma - torch.norm(
            h * rel["rh"] - t * rel["rt"],
            p=self.p_norm, dim=-1,
        )
```

---

### 3.8 ConvE — 二维卷积模型

> **论文**: Dettmers et al., *Convolutional 2D Knowledge Graph Embeddings*, AAAI 2018
>
> **核心思想**: 使用 **2D 卷积神经网络** 学习实体和关系之间的非线性交互，将 KGE 从浅层模型推进到深度模型时代。

#### 3.8.1 数学推导

ConvE 的得分函数由以下步骤组成：

**步骤 1 — 嵌入重塑**：将头实体 $\mathbf{h} \in \mathbb{R}^d$ 和关系 $\mathbf{r} \in \mathbb{R}^d$ 分别重塑为 2D 矩阵，并堆叠为双通道输入：

$$\bar{\mathbf{h}}, \bar{\mathbf{r}} \in \mathbb{R}^{h \times w} \quad (h \times w = d)$$

$$\mathbf{X} = [\bar{\mathbf{h}}; \bar{\mathbf{r}}] \in \mathbb{R}^{2 \times h \times w}$$

**步骤 2 — 2D 卷积**：

$$\mathbf{F} = \operatorname{ReLU}(\operatorname{BN}(\mathbf{X} * \boldsymbol{\omega})) \in \mathbb{R}^{C \times h' \times w'}$$

其中 $\boldsymbol{\omega}$ 是 $C$ 个 $k \times k$ 卷积核，BN 为 Batch Normalization。

**步骤 3 — 全连接投影**：

$$\mathbf{v} = \operatorname{ReLU}(\mathbf{W} \cdot \operatorname{vec}(\mathbf{F}) + \mathbf{b}) \in \mathbb{R}^d$$

**步骤 4 — 尾实体匹配**：

$$s(h, r, t) = \mathbf{v}^\top \mathbf{t} = \sum_i v_i t_i$$

**训练中使用 1-N 评分**：对于每个 $(h, r)$ 对，一次性计算所有候选尾实体的得分，实现高效批量评估：

$$\mathbf{s} = \mathbf{v}^\top \mathbf{T} \in \mathbb{R}^{n_e}$$

其中 $\mathbf{T} \in \mathbb{R}^{n_e \times d}$ 为所有实体嵌入矩阵。

**参数量分析**：

- 卷积层：$C \cdot k^2 + C$（权重 + bias）
- 全连接层：$(C \cdot h' \cdot w') \cdot d + d$
- 嵌入层：$(n_e + n_r) \cdot d$

ConvE 的参数量主要集中在嵌入层和全连接层。

#### 3.8.2 直观解释

ConvE 就像一个图像分类器，但输入不是照片，而是由头实体和关系"编织"成的二维特征图。卷积核在特征图上滑动，学习局部模式（如"头实体的第 3 维高 + 关系的第 5 维低 → 重要特征"），然后通过全连接网络综合所有局部特征，生成一个"查询向量"，最后与所有尾实体做内积匹配。

#### 3.8.3 优缺点

| 优点 | 缺点 |
|------|------|
| 深度非线性表达能力强 | 参数量大（尤其全连接层） |
| 通过卷积学习局部交互模式 | 训练时间远长于浅层模型 |
| 1-N 评分使评估效率高 | 超参数多，调参复杂 |
| 可与预训练嵌入结合（如使用 DistMult 嵌入初始化） | 解释性差 |

#### 3.8.4 应用场景

- 需要**深层非线性特征交互**的复杂知识图谱
- 链接预测中**候选实体数量庞大**（1-N 评分优势明显）
- 与预训练浅层模型嵌入结合（作为 fine-tuning 阶段）
- 探索深度架构在 KGE 任务中的潜力的研究场景

#### 3.8.5 Python 实现

```python
# src/graph_learning/models/kg/conv_e.py

class ConvE(BaseKGE):
    """2D 卷积 + FC + 内积匹配"""

    def _build_conv_layers(self):
        return nn.Sequential(
            nn.BatchNorm2d(1), nn.Dropout(self.input_dropout_rate),
            nn.Conv2d(1, self.conv_out_channels, (self.kernel_size, self.kernel_size)),
            nn.BatchNorm2d(self.conv_out_channels), nn.Dropout(self.feature_map_dropout_rate),
            nn.ReLU(),
        )

    def score(self, h, r, t):
        B = h.size(0)
        x = torch.cat([h, r], dim=-1).view(B, 1, 2 * self.embedding_height, self.embedding_width)
        x = self._conv_layer(x).view(B, -1)
        x = F.dropout(F.relu(self._fc(x)), p=self.hidden_dropout_rate, training=self.training)
        return torch.sum(x * t, dim=-1)
```

---

### 3.9 QuatE — 四元数嵌入

> **论文**: Zhang et al., *Quaternion Knowledge Graph Embeddings*, NeurIPS 2019
>
> **核心思想**: 将实体和关系嵌入到**四元数空间** $\mathbb{H}$，利用 Hamilton 积做 4D 旋转变换，获得比复数模型更强的表达能力。

#### 3.9.1 数学推导

**四元数的定义**：

四元数 $q = a + b\mathbf{i} + c\mathbf{j} + d\mathbf{k}$，其中 $a,b,c,d \in \mathbb{R}$，虚单位满足：

$$\mathbf{i}^2 = \mathbf{j}^2 = \mathbf{k}^2 = \mathbf{i}\mathbf{j}\mathbf{k} = -1$$

这推出：$\mathbf{i}\mathbf{j} = \mathbf{k} = -\mathbf{j}\mathbf{i}$，$\mathbf{j}\mathbf{k} = \mathbf{i} = -\mathbf{k}\mathbf{j}$，$\mathbf{k}\mathbf{i} = \mathbf{j} = -\mathbf{i}\mathbf{k}$

**Hamilton 积**（四元数乘法）：

对于 $q_1 = a_1 + b_1\mathbf{i} + c_1\mathbf{j} + d_1\mathbf{k}$ 和 $q_2 = a_2 + b_2\mathbf{i} + c_2\mathbf{j} + d_2\mathbf{k}$：

$$q_1 \otimes q_2 = \begin{bmatrix}
a_1a_2 - b_1b_2 - c_1c_2 - d_1d_2 \\
a_1b_2 + b_1a_2 + c_1d_2 - d_1c_2 \\
a_1c_2 - b_1d_2 + c_1a_2 + d_1b_2 \\
a_1d_2 + b_1c_2 - c_1b_2 + d_1a_2
\end{bmatrix}$$

注意 Hamilton 积**不可交换**（$q_1 \otimes q_2 \neq q_2 \otimes q_1$ 一般成立），这一性质赋予 QuatE 建模非对称关系的能力。

**得分函数**：

将嵌入维度均分为 4 段：$d = 4k$，每段对应一个四元数分量：

$$\mathbf{h} = [\mathbf{a}_h; \mathbf{b}_h; \mathbf{c}_h; \mathbf{d}_h]$$

关系四元数归一化为单位四元数（$\|\mathbf{r}\| = 1$，即 $\sum_i a_{r,i}^2 + b_{r,i}^2 + c_{r,i}^2 + d_{r,i}^2 = 1$），确保纯旋转无缩放：

$$\mathbf{r}^\triangleleft = \frac{\mathbf{r}}{\|\mathbf{r}\|}$$

得分函数是 Hamilton 积与四元数内积的组合：

$$s(h, r, t) = (\mathbf{h} \otimes \mathbf{r}^\triangleleft) \cdot \mathbf{t}$$

其中 $\cdot$ 为四元数内积（各分量逐元素乘积之和）：

$$\mathbf{q}_1 \cdot \mathbf{q}_2 = \mathbf{a}_1^\top\mathbf{a}_2 + \mathbf{b}_1^\top\mathbf{b}_2 + \mathbf{c}_1^\top\mathbf{c}_2 + \mathbf{d}_1^\top\mathbf{d}_2$$

**为什么是四元数？**

复数旋转（RotatE）仅能在每个独立的 2D 平面上旋转（$U(1)$ 对称性），而四元数旋转可以在 4D 空间中表达更丰富的相变。四元数可表示 $S^3$（四维单位超球面）上的旋转，对应 $SU(2)$ 群。每个四元数分量维度组合了两个复数维度的交互——这是一种"纠缠"，使 QuatE 能够捕获比 RotatE 更复杂的语义结构。

**关系模式建模**：

- **对称**：$\mathbf{b}_r = \mathbf{c}_r = \mathbf{d}_r = 0$（纯实四元数）
- **反对称**：存在非零虚部分量
- **逆关系**：$r_{\text{inv}} = \overline{r}$（四元数共轭：$a \to a, b \to -b, c \to -c, d \to -d$）
- **组合**：$\mathbf{r}_3 = \mathbf{r}_1 \otimes \mathbf{r}_2$（四元数乘法的封闭性）

#### 3.9.2 直观解释

如果 RotatE 是在每个维度上独立地做的 2D 旋转（像大平原上的风车），那么 QuatE 是在 4D 空间中做的超球面旋转（像一个四维的陀螺）。这种更丰富的旋转自由度使 QuatE 能表达复数模型无法表达的对称结构。

#### 3.9.3 优缺点

| 优点 | 缺点 |
|------|------|
| 四元数旋转比复数旋转表达力更强 | 计算复杂（Hamilton 积 $O(16d)$ 运算） |
| 可建模四种基本关系模式 | 嵌入维度必须为 4 的倍数 |
| 在多个基准上超越 RotatE | 参数数量与 RotatE 相同但每参数有 4 个分量 |
| 可解释性强（四元数的几何意义） | 训练收敛较慢 |

#### 3.9.4 应用场景

- **高精度链接预测任务**
- 多层次、多粒度语义的知识图谱（四元数的多层次旋转可对应不同的语义层次）
- 时序知识图谱（四元数的旋转蕴含时间演化）
- 对表达力有**极强要求**的研究场景

#### 3.9.5 Python 实现

```python
# src/graph_learning/models/kg/quat_e.py

class QuatE(BaseKGE):
    """得分 = (h ⊗ r^◁) · t"""

    def _split_quat(self, x):
        d = self.quat_dim
        return x[:, :d], x[:, d:2*d], x[:, 2*d:3*d], x[:, 3*d:]

    @staticmethod
    def _hamilton_product(q1, q2):
        a1, b1, c1, d1 = q1
        a2, b2, c2, d2 = q2
        return (
            a1*a2 - b1*b2 - c1*c2 - d1*d2,
            a1*b2 + b1*a2 + c1*d2 - d1*c2,
            a1*c2 - b1*d2 + c1*a2 + d1*b2,
            a1*d2 + b1*c2 - c1*b2 + d1*a2,
        )

    def score(self, h, r, t):
        h_q = self._split_quat(h)
        r_q = self._normalize_quat(self._split_quat(r))
        h_rot = self._hamilton_product(h_q, r_q)
        return sum((hr * t_q for hr, t_q in zip(h_rot, self._split_quat(t))), dim=-1)
```

---

## 4. 模型对比总表

| 模型 | 得分函数 | 空间 | 参数量 | 对称 | 反对称 | 逆 | 组合 | 最佳场景 |
|------|----------|------|--------|------|--------|-----|------|----------|
| **TransE** | $-\|h+r-t\|$ | $\mathbb{R}^d$ | $(n_e+n_r)d$ | ✗ | ✓ | ✗ | ✗ | 快速基线 |
| **TransH** | $-\|h_\perp+r-t_\perp\|$ | $\mathbb{R}^d$ | $(n_e+2n_r)d$ | ✗ | ✓ | ✗ | ✗ | 关系多义 |
| **TransR** | $-\|M_rh+r-M_rt\|$ | $\mathbb{R}^k,\mathbb{R}^d$ | $n_ek+n_r(dk+d)$ | ✗ | ✓ | ✗ | ✗ | 异构关系 |
| **DistMult** | $\langle h,r,t\rangle$ | $\mathbb{R}^d$ | $(n_e+n_r)d$ | ✓ | ✗ | ✗ | ✗ | 对称KG |
| **ComplEx** | $\operatorname{Re}\langle h,r,\bar{t}\rangle$ | $\mathbb{C}^d$ | $2(n_e+n_r)d$ | ✓ | ✓ | ✓ | ✗ | 通用KG |
| **RotatE** | $-\|h\circ r-t\|$ | $\mathbb{C}^d$ | $(2n_e+n_r)d$ | ✓ | ✓ | ✓ | ✓ | 层次KG |
| **PairRE** | $-\|h\circ r^H-t\circ r^T\|$ | $\mathbb{R}^d$ | $(n_e+2n_r)d$ | ✓ | ✓ | ✓ | ✓ | 工业部署 |
| **ConvE** | $f(\text{CNN}(h,r))\cdot t$ | $\mathbb{R}^d$ | 大 | ✓ | ✓ | ✓ | △ | 大规模候选 |
| **QuatE** | $(h\otimes r^\triangleleft)\cdot t$ | $\mathbb{H}^d$ | $(n_e+n_r)d$ | ✓ | ✓ | ✓ | ✓ | 高精度 |

> △ ConvE 理论上可以学习到组合模式，但因其黑箱性质，缺少显式的代数保证。

### 复杂度直观对比

```
表达能力:  TransE < TransH < TransR < DistMult < ComplEx < PairRE ≈ RotatE < QuatE < ConvE
参数量:    TransE < DistMult < TransH < PairRE < ComplEx < RotatE < QuatE < TransR < ConvE
训练速度:  TransE > DistMult > PairRE > TransH > ComplEx > RotatE > QuatE > TransR > ConvE
```

---

## 5. 训练与评估

### 5.1 训练策略

**负采样**是所有 KGE 模型的核心训练技术。三种常见策略：

| 策略 | 描述 | 适用模型 |
|------|------|----------|
| Uniform 负采样 | 随机替换 h 或 t | TransE/H/R |
| 伯努利负采样 | 按关系类型（1-N 或 N-1）决定替换 h 还是 t | TransE/H/R |
| 自对抗负采样 | 用当前模型得分作为负样本权重 | RotatE |

### 5.2 损失函数

```
Margin Ranking Loss:  L = max(0, γ - s_pos + s_neg)       (平移系列)
Binary Cross Entropy: L = -Σ[y·log σ(s) + (1-y)·log(1-σ(s))]  (双线性/卷积系列)
```

### 5.3 评估指标

| 指标 | 含义 |
|------|------|
| MRR (Mean Reciprocal Rank) | 所有测试三元组的倒数排名的均值 |
| Hits@K (K=1,3,10) | 正确实体排在前 K 的比例 |
| MR (Mean Rank) | 正确实体的平均排名（越低越好） |

在 `filtered` 设置下评估（过滤掉除当前测试三元组外所有已知的三元组）。

### 5.4 常用基准数据集

| 数据集 | 实体数 | 关系数 | 训练三元组 | 特点 |
|--------|--------|--------|------------|------|
| **WN18RR** | 40,943 | 11 | 86,835 | WordNet 层次结构，对称/反对称关系多 |
| **FB15k-237** | 14,541 | 237 | 272,115 | Freebase，关系类型多样 |
| **YAGO3-10** | 123,182 | 37 | 1,079,040 | 大规模，有实体描述文本 |

---

## 6. 项目代码结构

```
src/graph_learning/models/kg/
├── __init__.py          # 自动发现 + KGE_MODELS 字典
├── base_kge.py          # BaseKGE 抽象基类（实体/关系嵌入, score(), regularize()）
├── trans_e.py           # TransE
├── trans_h.py           # TransH
├── trans_r.py           # TransR
├── dist_mult.py         # DistMult
├── compl_ex.py          # ComplEx
├── rotat_e.py           # RotatE
├── pair_re.py           # PairRE
├── conv_e.py            # ConvE
└── quat_e.py            # QuatE
```

### 使用示例

```python
from graph_learning.models.kg import KGE_MODELS
from graph_learning.models.kg.trans_e import TransE
import torch

# 方式一：直接导入
model = TransE(num_entities=1000, num_relations=50, embedding_dim=128)

# 方式二：通过 KGE_MODELS 字典按名称检索
model = KGE_MODELS["rotat-e"](
    num_entities=1000,
    num_relations=50,
    embedding_dim=128,
)

# 前向传播
head = torch.tensor([1, 2, 3])
relation = torch.tensor([0, 1, 2])
tail = torch.tensor([5, 6, 7])
scores = model(head, relation, tail)  # shape: (3,)
```

### 添加自定义 KGE 模型

```python
from graph_learning.models.kg.base_kge import BaseKGE
import torch

class MyKGE(BaseKGE):
    """自定义 KGE 模型"""

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.sum(h * r * t, dim=-1)  # 自定义得分函数
```

将文件放入 `src/graph_learning/models/kg/` 即会被自动发现；
如需加入 ``KGE_MODELS`` 字典，在 ``__init__.py`` 中显式导入并添加条目。

---

## 7. 参考文献

1. **TransE**: Bordes, A., et al. "Translating Embeddings for Modeling Multi-relational Data." *NeurIPS*, 2013.
2. **TransH**: Wang, Z., et al. "Knowledge Graph Embedding by Translating on Hyperplanes." *AAAI*, 2014.
3. **TransR**: Lin, Y., et al. "Learning Entity and Relation Embeddings for Knowledge Graph Completion." *AAAI*, 2015.
4. **DistMult**: Yang, B., et al. "Embedding Entities and Relations for Learning and Inference in Knowledge Bases." *ICLR*, 2015.
5. **ComplEx**: Trouillon, T., et al. "Complex Embeddings for Simple Link Prediction." *ICML*, 2016.
6. **RotatE**: Sun, Z., et al. "RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space." *ICLR*, 2019.
7. **PairRE**: Chao, L., et al. "PairRE: Knowledge Graph Embeddings via Paired Relation Vectors." *ACL*, 2021.
8. **ConvE**: Dettmers, T., et al. "Convolutional 2D Knowledge Graph Embeddings." *AAAI*, 2018.
9. **QuatE**: Zhang, S., et al. "Quaternion Knowledge Graph Embeddings." *NeurIPS*, 2019.

---

> 📁 完整实现见 `src/graph_learning/models/kg/`。KGE 模型目前作为独立类直接使用（详见 ``KGE_MODELS`` 字典），待 KG 训练管线就绪后将恢复 ``ModelRegistry`` 注册。
