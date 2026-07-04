"""数据集包"""

from graph_learning.datasets.base import BaseGraphDataset
from graph_learning.datasets.data_module import GraphDataModule
from graph_learning.datasets.planetoid import CiteseerDataset, CoraDataset, PubMedDataset
from graph_learning.datasets.registry import DatasetRegistry

__all__ = [
    "BaseGraphDataset",
    "DatasetRegistry",
    "CoraDataset",
    "CiteseerDataset",
    "PubMedDataset",
    "GraphDataModule",
]
