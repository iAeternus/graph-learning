"""Planetoid 数据集封装（Cora, Citeseer, PubMed）"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, override

from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid

from graph_learning.datasets.base import BaseGraphDataset
from graph_learning.datasets.registry import DatasetRegistry


class _PlanetoidDataset(BaseGraphDataset):
    """PyG ``Planetoid`` 数据集的基类封装

    Args:
        root: 包含（或用于下载）数据集文件的目录
    """

    _pyg_name: ClassVar[str] = ""

    @override
    def __init__(self, root: str = "data") -> None:
        self._root = Path(root)
        self._dataset = Planetoid(
            root=str(self._root),
            name=self._pyg_name,
        )
        self._data: Data = self._dataset[0]

    @property
    @override
    def num_features(self) -> int:
        return self._dataset.num_features

    @property
    @override
    def num_classes(self) -> int:
        return self._dataset.num_classes

    @property
    @override
    def data(self) -> Data:
        return self._data


@DatasetRegistry.register("cora")
class CoraDataset(_PlanetoidDataset):
    """Cora 引文网络数据集"""

    _pyg_name = "Cora"


@DatasetRegistry.register("citeseer")
class CiteseerDataset(_PlanetoidDataset):
    """Citeseer 引文网络数据集"""

    _pyg_name = "CiteSeer"


@DatasetRegistry.register("pubmed")
class PubMedDataset(_PlanetoidDataset):
    """PubMed 引文网络数据集"""

    _pyg_name = "PubMed"
