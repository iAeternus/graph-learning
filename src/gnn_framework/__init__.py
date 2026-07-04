"""GNN 框架 — 模块化、研究级的图神经网络框架"""

from gnn_framework.config import (
    Config,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    TrainingConfig,
)
from gnn_framework.datasets import DatasetRegistry, GraphDataModule
from gnn_framework.models import ModelRegistry
from gnn_framework.trainer import Trainer
from gnn_framework.utils import accuracy, get_device, seed_everything, setup_logging

__all__ = [
    "Config",
    "DatasetConfig",
    "ModelConfig",
    "TrainingConfig",
    "ExperimentConfig",
    "GraphDataModule",
    "DatasetRegistry",
    "ModelRegistry",
    "Trainer",
    "seed_everything",
    "get_device",
    "setup_logging",
    "accuracy",
]
