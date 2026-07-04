# Graph Learning

基于 **Python 3.13+**、**PyTorch 2.x** 和 **PyTorch Geometric** 构建的图学习实验框架，提供模块化、可扩展的实验管线。

## 项目简介

本框架将 GNN 训练拆分为一组松耦合的组件——数据集、模型、训练器、实验管理——通过注册中心和配置数据类自由组合。主要特性：

- **注册机制**：通过装饰器注册数据集和模型，无需修改框架核心代码即可扩展
- **实验管理**：自动创建带时间戳的运行目录，保存配置、日志、检查点和训练曲线
- **早停与恢复**：内置早停机制，支持从检查点恢复训练
- **混合精度**：在 CUDA 设备上自动启用 AMP 混合精度训练
- **设备自适应**：优先使用 CUDA，其次 MPS，最后回退 CPU

## 快速开始

### 环境要求

- Python ≥ 3.13
- [uv](https://docs.astral.sh/uv/) 包管理器

### 安装

```bash
uv sync
```

### 训练

使用默认配置（GCN 在 Cora 上训练）：

```bash
uv run python -m graph_learning.main
```

指定数据集、模型或超参数：

```bash
uv run python -m graph_learning.main --dataset citeseer --epochs 100 --lr 0.005
```

从检查点恢复训练：

```bash
uv run python -m graph_learning.main --resume experiments/cora/gcn/20250101_120000/checkpoints/latest.pt
```

### 可用的 CLI 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--dataset` | cora | 数据集（cora, citeseer, pubmed） |
| `--model` | gcn | 模型（gcn） |
| `--epochs` | 100 | 训练轮数 |
| `--lr` | 0.01 | 初始学习率 |
| `--hidden-dim` | 16 | 隐藏层维度 |
| `--dropout` | 0.5 | Dropout 概率 |
| `--seed` | 42 | 随机种子 |
| `--no-compile` | — | 禁用 torch.compile |
| `--resume` | — | 检查点路径，用于恢复训练 |

### 运行测试

```bash
uv run pytest
```

带覆盖率：

```bash
uv run pytest --cov=graph_learning
```

## 项目结构

```
graph-learning/
├── pyproject.toml
├── src/
│   └── graph_learning/
│       ├── __init__.py
│       ├── main.py            # CLI 入口
│       ├── config.py          # 集中式配置数据类
│       ├── datasets/          # BaseGraphDataset, 注册中心, Planetoid 封装
│       ├── models/            # BaseModel, 注册中心, GCN
│       ├── trainer/           # 模型无关的训练器
│       ├── utils/             # 随机种子, 设备选择, 日志, 指标, 检查点, 早停
│       └── experiments/       # 实验目录与产物管理
└── tests/
```

每次运行会生成如下目录结构：

```
experiments/{dataset}/{model}/{timestamp}/
├── config.json                # 本次运行的完整配置
├── train.log                  # 训练日志
├── checkpoints/
│   ├── latest.pt              # 最新检查点
│   └── best.pt                # 最佳验证准确率检查点
└── plots/
    └── loss_accuracy.png      # 训练曲线
```

## 后续扩展

### 添加新数据集

继承 `BaseGraphDataset`，用 `@DatasetRegistry.register("名称")` 注册即可：

```python
from torch_geometric.data import Data
from graph_learning.datasets.base import BaseGraphDataset
from graph_learning.datasets.registry import DatasetRegistry

@DatasetRegistry.register("my_dataset")
class MyDataset(BaseGraphDataset):
    name = "my_dataset"

    @property
    def num_features(self) -> int: ...
    @property
    def num_classes(self) -> int: ...
    @property
    def data(self) -> Data: ...
```

### 添加新模型

继承 `BaseModel`，用 `@ModelRegistry.register("名称")` 注册即可：

```python
from graph_learning.models.base import BaseModel
from graph_learning.models.registry import ModelRegistry

@ModelRegistry.register("my_model")
class MyModel(BaseModel):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout):
        ...
    def forward(self, x, edge_index):
        ...
```

两者均可通过 `--dataset` / `--model` 命令行参数直接使用，无需任何其他改动。

### 计划中的扩展方向

- **更多 GNN 架构**：GAT、GraphSAGE、GIN、ChebNet 等
- **图分类与链路预测**：扩展到整图级别和边级别任务
- **小批量训练**：支持大规模图的邻居采样
- **超参数搜索**：集成 Optuna 或 Ray Tune 进行自动调参
- **实验追踪**：集成 MLflow 或 Weights & Biases
- **配置驱动实验**：通过 YAML 文件批量运行实验组合
- **分布式训练**：多 GPU / 多节点支持
