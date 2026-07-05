# Graph Learning — 迭代路线图

> 将当前节点分类框架扩展为完整的图学习代码库，覆盖知识图谱推荐、自监督学习和基于 Transformer 的现代模型。

---

## 当前状态

已完成的功能：

| 模块 | 内容 |
|------|------|
| 节点分类数据集 | Cora / Citeseer / PubMed（Planetoid） |
| GNN 模型 | GCN / GAT / GraphSAGE / GIN（`BaseGNN` 统一抽象） |
| 训练管线 | 早停 / 检查点 / AMP / Cosine LR Scheduler |
| 实验管理 | 自动时间戳目录 / 配置序列化 / 训练曲线绘图 |
| CLI 入口 | `uv run python -m graph_learning.main` |
| 工具集 | 随机种子 / 设备自适应 / 日志 / 指标 / 检查点管理 |

---

## 未来目录结构

```
graph-learning/
├── pyproject.toml
├── README.md
├── PLAN.md                              # 本文档
├── data/
│   └── raw/                             # 数据集原始缓存
├── configs/                             # YAML 实验配置
│   ├── baseline/                        # 节点分类基线
│   ├── recommendation/                  # 推荐模型配置
│   └── self-supervised/                 # 自监督配置
│
├── src/
│   └── graph_learning/
│       ├── __init__.py
│       ├── main.py                      # CLI 入口（扩展）
│       │
│       ├── config.py                    # 配置（扩展任务类型 / 推荐参数）
│       │
│       ├── datasets/                    # ———— 数据集层 ————
│       │   ├── base.py                  #   BaseGraphDataset
│       │   ├── registry.py              #   注册中心
│       │   ├── data_module.py           #   GraphDataModule
│       │   ├── planetoid.py             #   Cora / Citeseer / PubMed
│       │   ├── kg/                      # ★ 知识图谱数据集
│       │   │   ├── base_kgg.py          #     BaseKnowledgeGraph
│       │   │   ├── fb15k_237.py
│       │   │   └── wn18rr.py
│       │   ├── rec/                     # ★ 推荐数据集
│       │   │   ├── base_rec.py          #     BaseRecommendationDataset
│       │   │   ├── amazon_book.py
│       │   │   └── yelp2018.py
│       │   └── ssl/                     # ★ 自监督增强
│       │       ├── augment.py           #     图增强（edge dropout, feature mask）
│       │       └── contrastive.py       #     对比学习采样器
│       │
│       ├── models/                      # ———— 模型层 ————
│       │   ├── base.py                  # BaseGNN（现有）
│       │   ├── registry.py              # 注册中心
│       │   ├── gcn.py / gat.py / gin.py / graph_sage.py
│       │   ├── kg/                      # ★ 知识图谱嵌入
│       │   │   ├── base_kge.py
│       │   │   ├── transe.py
│       │   │   ├── distmult.py
│       │   │   └── compl_ex.py
│       │   └── rec/                     # ★ 推荐模型
│       │       ├── base_rec.py          #    推荐模型基类
│       │       ├── kgat.py              #    知识图谱注意力网络
│       │       ├── kgin.py              #    知识图谱意图网络
│       │       ├── cfkg.py              #    协同知识图谱
│       │       ├── kgcn.py              #    KGCN / KGNN-LS
│       │       ├── ripplenet.py         #    RippleNet
│       │       └── ssl/                 # ★ 自监督推荐
│       │           ├── sgl.py           #    自监督图学习
│       │           ├── simgcl.py        #    简化对比学习
│       │           ├── lightgcl.py      #    高效对比学习
│       │           ├── ncl.py           #    原型对比学习
│       │           └── hccf.py          #    超图对比协同过滤
│       │
│       ├── trainer/                     # ———— 训练器层 ————
│       │   ├── trainer.py              # 节点分类训练器（现有）
│       │   ├── rec_trainer.py          # ★ 推荐训练器（BPR Loss + 指标）
│       │   ├── kg_trainer.py           # ★ 知识图谱嵌入训练器
│       │   └── ssl_trainer.py          # ★ 自监督训练器
│       │
│       ├── rec/                         # ———— 推荐系统封装 ————
│       │   ├── interface.py            # ★ RecSysInterface（统一 predict / recommend）
│       │   ├── evaluator.py            # ★ 评估指标（Recall@K, NDCG@K, AUC, F1）
│       │   ├── sampler.py              # ★ 负采样（随机 / 流行度 / 对抗）
│       │   └── metrics.py              # 推荐指标实现细节
│       │
│       ├── layers/                      # ★ 共享层组件
│       │   ├── attention.py            #   注意力机制
│       │   ├── message_passing.py      #   消息传递变体
│       │   ├── mlp.py                  #   MLP 模块
│       │   └── transformer.py          #   Transformer 编码器
│       │
│       ├── utils/                       # 工具层（扩展）
│       │   ├── seed.py / device.py / logging.py / ...
│       │   ├── checkpoint.py / early_stopping.py
│       │   └── kg_utils.py             # ★ KG 批次采样
│       │
│       └── experiments/                # 实验管理器（现有 + 扩展示例）
│
├── tests/
│   ├── test_datasets.py / test_models.py / test_trainer.py
│   ├── rec/                            # ★ 推荐模块测试
│   │   ├── test_kgat.py
│   │   └── test_evaluator.py
│   └── ssl/                            # ★ 自监督模块测试
│       └── test_augment.py
│
├── experiments/                        # 运行时产物（自动生成，.gitignore）
```

---

## 迭代阶段

### Phase 0 — 基础设施增强

**目标**：扩展配置系统、添加共享层、搭建 YAML 实验入口。

| 任务 | 文件 | 说明 |
|------|------|------|
| 扩展 `Config` | `config.py` | 新增 `TaskType`, `RecConfig`, `SSLConfig` 子配置 |
| YAML 配置支持 | `config.py` + `configs/` | 从 `--config configs/xxx.yaml` 加载完整实验配置 |
| 抽象 `layers/` | `layers/attention.py`, `mlp.py` | 提取共享模块，供后续推荐模型复用 |
| 扩展注册中心 | `models/registry.py` | 按模型类别分组（node / rec / kg / ssl） |

**验收标准**：
- [ ] 通过 `--config configs/baseline/gcn-cora.yaml` 运行与 `main.py` 等效的训练
- [ ] 共享层模块通过现有单元测试

---

### Phase 1 — 推荐评估基础设施

**目标**：构建推荐任务的评估闭环，独立于具体模型。

| 任务 | 文件 | 说明 |
|------|------|------|
| 评估指标 | `rec/metrics.py`, `rec/evaluator.py` | `recall_at_k`, `ndcg_at_k`, `hit_rate`, `precision`, `auc`, `f1` |
| 负采样器 | `rec/sampler.py` | `RandomNegSampler`, `PopularityNegSampler` |
| 训练器 | `trainer/rec_trainer.py` | BPR Loss / BCE Loss + 每轮评估 |
| 统一接口 | `rec/interface.py` | `RecSysInterface.predict(user, item)`, `recommend(user, k)` |

**验收标准**：
- [ ] `evaluator.py` 在 toy 数据上输出正确的 Recall@K / NDCG@K
- [ ] `RecTrainer` 完成模拟训练循环
- [ ] `RecSysInterface` 输出 top-K 推荐列表

---

### Phase 2 — 知识图谱嵌入与数据集

**目标**：提供 KG 嵌入基础，为 KGAT / KGIN 提供预训练实体/关系嵌入。

| 任务 | 文件 | 说明 |
|------|------|------|
| KG 数据集 | `datasets/kg/fb15k_237.py`, `wn18rr.py` | `BaseKnowledgeGraph` + 三元组加载 + 过滤 |
| TransE | `models/kg/transe.py` | 平移距离模型 |
| DistMult | `models/kg/distmult.py` | 双线性对角模型 |
| ComplEx | `models/kg/compl_ex.py` | 复数域双线性模型 |
| KG 训练器 | `trainer/kg_trainer.py` | 负采样 + margin ranking loss |

**验收标准**：
- [ ] TransE / DistMult / ComplEx 在 FB15k-237 上完成训练
- [ ] 存出实体嵌入供 Phase 3 使用

---

### Phase 3 — KG 推荐模型（核心）

**目标**：实现 4 个主流的基于知识图谱的推荐模型。

| 模型 | 文件 | 核心思想 |
|------|------|----------|
| **KGAT** | `models/rec/kgat.py` | 协同图 + KG → 注意力传播（CKG 联合嵌入） |
| **KGIN** | `models/rec/kgin.py` | 细粒度意图聚合 + 关系感知注意力 |
| **KGCN** | `models/rec/kgcn.py` | 在 KG 上做邻居聚合 |
| **RippleNet** | `models/rec/ripplenet.py` | 偏好沿 KG 路径传播 |
| **CFKG** | `models/rec/cfkg.py` | 用户 + 物品 + 实体统一嵌入的单图 |

**验收标准**：
- [ ] KGAT 在 Amazon-Book 上 Recall@20 达到论文基线
- [ ] KGIN 在 Yelp2018 上达到论文基线
- [ ] 各模型通过 `uv run python -m graph_learning.main --model kgat --config ...` 运行

---

### Phase 4 — 自监督学习模型

**目标**：将对比学习引入推荐，缓解数据稀疏。

| 模型 | 文件 | 核心思想 |
|------|------|----------|
| **SGL** | `models/rec/ssl/sgl.py` | 图增强 + 对比学习（2021 SIGIR） |
| **SimGCL** | `models/rec/ssl/simgcl.py` | 简化对比学习 + 均匀性增强（2022 SIGIR） |
| **LightGCL** | `models/rec/ssl/lightgcl.py` | SVD 增强 + 单层对比（2023 WWW） |
| **NCL** | `models/rec/ssl/ncl.py` | 原型对比 + 结构对比双通道 |

| 辅助任务 | 文件 | 说明 |
|----------|------|------|
| 图增强 | `datasets/ssl/augment.py` | Edge dropout, feature mask, random walk |
| 对比采样 | `datasets/ssl/contrastive.py` | 正负对构造 + InfoNCE loss |
| SSL 训练器 | `trainer/ssl_trainer.py` | 主任务 + 对比损失的联合优化 |

**验收标准**：
- [ ] SGL / SimGCL 在 Amazon-Book 上超越 LightGCN 基线
- [ ] 增强模块输出正确的增强视图

---

### Phase 5 — Transformer 与现代架构

**目标**：引入 Transformer / 超图等更强大的架构能力。

| 模型 / 组件 | 文件 | 说明 |
|-------------|------|------|
| Transformer 层 | `layers/transformer.py` | 多头注意力 + FFN + LayerNorm |
| **HCCF** | `models/rec/ssl/hccf.py` | 超图结构 + 超边对比学习 |
| **Graphormer 风格** | `models/rec/` | 图 Transformer（degree encoding, spatial encoding） |
| **基于序列的图** | `models/rec/` | SASRec 风格与图结构的结合 |

**验收标准**：
- [ ] HCCF 在 Yelp2018 上达到论文基线
- [ ] Transformer 层单元测试通过

---

### Phase 6 — 工业化与实验管理

| 任务 | 说明 |
|------|------|
| Optuna 超参搜索 | `utils/hpo.py` — 自动搜索 lr / hidden_dim / dropout 等 |
| YAML 批量实验 | 配置矩阵 → 自动启动多组实验 |
| MLflow / W&B 追踪 | 自动记录指标、配置、检查点 |
| 分布式训练 | DDP 多卡支持（`torchrun`） |
| 推理 API | Flask / FastAPI 封装 `RecSysInterface` |
| 模型导出 | TorchScript / ONNX 导出 |

---

## 模型实现优先级（建议）

| 优先级 | 模型 | 阶段 |
|--------|------|------|
| **P0** | BPR Loss + Evaluator + Sampler | Phase 1 |
| **P0** | **KGAT** | Phase 3 |
| **P0** | **KGIN** | Phase 3 |
| **P1** | LightGCL | Phase 4 |
| **P1** | SimGCL | Phase 4 |
| **P2** | SGL | Phase 4 |
| **P2** | NCL | Phase 4 |
| **P2** | KGCN / RippleNet | Phase 3 |
| **P3** | HCCF | Phase 5 |
| **P3** | Transformer 变体 | Phase 5 |

---

## 核心架构决策

### 推荐模型基类

```python
class BaseRecommender(nn.Module):
    def __init__(self, n_users: int, n_items: int, ...): ...
    def forward(self, users, items) -> torch.Tensor:
        """返回用户对物品的预测得分"""
    def bpr_loss(self, users, pos_items, neg_items) -> torch.Tensor: ...
    def predict(self, user_id: int) -> torch.Tensor:
        """全物品预测得分"""
    def recommend(self, user_id: int, k: int) -> list[int]:
        """返回 top-k 物品 ID"""
```

### 评估接口

```python
evaluator = RecEvaluator(Ks=[5, 10, 20])
results = evaluator.evaluate(model, test_data)
# {"Recall@5": 0.12, "NDCG@10": 0.08, ...}
```

### 训练器解耦

`RecTrainer` 不关心具体模型结构，只依赖：
- `model.bpr_loss()` 计算损失
- `sampler` 提供负采样
- `evaluator` 评估指标

### KG 集成方式

- KGAT: 构建 **CKG**（协同知识图谱）单图，GNN 传播
- KGIN: 引入**意图**隐变量，关系感知注意力
- 预训练策略: Phase 2 的实体嵌入可初始化 Phase 3 模型

---

## 环境依赖扩展（建议）

```toml
# pyproject.toml 新增依赖
dependencies = [
    "pandas>=2.0",          # 推荐数据集处理
    "numpy>=1.26",          # 指标计算
    "wandb>=0.16",          # 实验追踪（Phase 6）
    "optuna>=3.5",          # 超参搜索（Phase 6）
    "fastapi>=0.110",       # 推理 API（Phase 6）
]
```

---

## 测试策略

| 层 | 测试文件 | 覆盖内容 |
|----|----------|----------|
| 数据集 | `tests/rec/` | 数据 shape, 划分比例 |
| 模型 | `tests/rec/` | 前向通过, 参数初始化 |
| 训练器 | `tests/rec/` | BPR loss 下降, checkpoint 保存/加载 |
| 评估器 | `tests/rec/test_evaluator.py` | 手动构造的 ground truth → 指标值校验 |
| 自监督 | `tests/ssl/` | 增强后图性质不变, InfoNCE 下降 |

每条命令：`uv run pytest`
