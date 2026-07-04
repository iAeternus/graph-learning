"""数据集包"""

from gnn_framework.datasets.base import BaseGraphDataset
from gnn_framework.datasets.data_module import GraphDataModule
from gnn_framework.datasets.planetoid import CiteseerDataset, CoraDataset, PubMedDataset
from gnn_framework.datasets.registry import DatasetRegistry

__all__ = [
    "BaseGraphDataset",
    "DatasetRegistry",
    "CoraDataset",
    "CiteseerDataset",
    "PubMedDataset",
    "GraphDataModule",
]
