"""集中式配置数据类

所有实验参数均定义于此。子配置组合为单个 ``Config`` 根对象，可序列化为 JSON 或从 JSON 反序列化
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any


MODEL_DEFAULTS: dict[str, dict[str, Any]] = {
    "gcn": {
        "hidden_dim": 16,
        "dropout": 0.5,
        "lr": 0.01,
        "weight_decay": 5e-4,
    },
    "gat": {
        "hidden_dim": 8,
        "dropout": 0.6,
        "lr": 0.005,
        "weight_decay": 5e-4,
    },
    "graph-sage": {
        "hidden_dim": 16,
        "dropout": 0.5,
        "lr": 0.01,
        "weight_decay": 5e-4,
    },
    "gin": {
        "hidden_dim": 16,
        "dropout": 0.5,
        "lr": 0.01,
        "weight_decay": 5e-4,
    },
}


def model_defaults(model_name: str) -> dict[str, Any]:
    """返回指定模型的论文推荐默认超参数"""
    return MODEL_DEFAULTS.get(model_name, MODEL_DEFAULTS["gcn"])


@dataclass(slots=True, frozen=True)
class DatasetConfig:
    """数据集相关设置

    Attributes:
        name: 数据集名称 (cora, citeseer, pubmed)
        root: 包含原始数据集文件的根目录
    """

    name: str = "cora"
    root: str = "data"


@dataclass(slots=True, frozen=True)
class ModelConfig:
    """模型架构设置

    Attributes:
        name: 模型名称 (gcn)
        hidden_dim: 隐藏层维度
        dropout: Dropout 概率
        compile: 是否使用 ``torch.compile``。
            ``None`` 表示自动检测（Windows 上禁用）
    """

    name: str = "gcn"
    hidden_dim: int = 16
    dropout: float = 0.5
    compile: bool | None = None


@dataclass(slots=True, frozen=True)
class TrainingConfig:
    """训练超参数

    Attributes:
        epochs: 最大训练轮数
        lr: 初始学习率
        weight_decay: L2 正则化系数
        patience: 早停耐心值
        seed: 随机种子，用于可复现性
        use_scheduler: 是否使用余弦退火学习率调度
    """

    epochs: int = 100
    lr: float = 0.01
    weight_decay: float = 5e-4
    patience: int = 10
    seed: int = 42
    use_scheduler: bool = False


@dataclass(slots=True, frozen=True)
class ExperimentConfig:
    """实验目录与检查点设置

    Attributes:
        save_dir: 实验运行的父目录
        resume_from: 用于恢复训练的检查点文件路径，``None`` 表示从头开始
    """

    save_dir: str = "experiments"
    resume_from: str | None = None


@dataclass(slots=True, frozen=True)
class Config:
    """顶层配置，组合所有子配置

    Args:
        dataset: 数据集配置
        model: 模型配置
        training: 训练超参数
        experiment: 实验 / 检查点设置
    """

    dataset: DatasetConfig = DatasetConfig()
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    experiment: ExperimentConfig = ExperimentConfig()

    def resolve_compile(self) -> bool:
        """根据平台解析 ``compile`` 标志

        除非平台为 Windows（``torch.compile`` 支持有限）或用户显式设置，否则返回 ``True``
        """
        if self.model.compile is not None:
            return self.model.compile
        return not sys.platform.startswith("win")

    def to_dict(self) -> dict[str, Any]:
        """序列化为扁平字典

        Returns:
            可 JSON 序列化的字典
        """
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        """将配置写入 JSON 文件

        Args:
            path: 目标文件路径
        """
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> Config:
        """从（可能嵌套的）字典创建 ``Config``

        Args:
            data: 键与配置字段匹配的字典

        Returns:
            填充后的 ``Config`` 实例
        """
        return Config(
            dataset=DatasetConfig(**data.get("dataset", {})),
            model=ModelConfig(**data.get("model", {})),
            training=TrainingConfig(**data.get("training", {})),
            experiment=ExperimentConfig(**data.get("experiment", {})),
        )

    @staticmethod
    def from_json(path: str | Path) -> Config:
        """从 JSON 文件加载配置

        Args:
            path: 源文件路径

        Returns:
            填充后的 ``Config`` 实例
        """
        with open(path) as f:
            data = json.load(f)
        return Config.from_dict(data)
