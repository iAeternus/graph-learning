"""数据集层测试"""

from __future__ import annotations

import pytest
from torch_geometric.data import Data

from graph_learning.datasets import (
    BaseGraphDataset,
    CiteseerDataset,
    CoraDataset,
    DatasetRegistry,
    GraphDataModule,
    PubMedDataset,
)
from graph_learning.datasets.registry import DatasetRegistryError


class TestDatasetRegistry:
    """数据集注册中心测试"""

    def test_register_and_get(self) -> None:
        cls = DatasetRegistry.get("cora")
        assert cls is CoraDataset

    def test_get_unknown(self) -> None:
        with pytest.raises(DatasetRegistryError, match="unknown_dataset"):
            DatasetRegistry.get("unknown_dataset")

    def test_available(self) -> None:
        available = DatasetRegistry.available()
        assert "cora" in available
        assert "citeseer" in available
        assert "pubmed" in available

    def test_consistency(self) -> None:
        for name in DatasetRegistry.available():
            cls = DatasetRegistry.get(name)
            assert issubclass(cls, BaseGraphDataset)


class TestCoraDataset:
    """Cora 数据集测试"""

    def test_load(self) -> None:
        dataset = CoraDataset(root="data")
        assert dataset.num_features == 1433
        assert dataset.num_classes == 7
        assert isinstance(dataset.data, Data)

    def test_data_shapes(self) -> None:
        dataset = CoraDataset(root="data")
        data = dataset.data
        assert data.x.shape == (2708, 1433)
        assert data.y.shape == (2708,)
        assert data.edge_index.shape[0] == 2
        assert data.train_mask.sum().item() == 140
        assert data.val_mask.sum().item() == 500
        assert data.test_mask.sum().item() == 1000


class TestCiteseerDataset:
    """Citeseer 数据集测试"""

    def test_load(self) -> None:
        dataset = CiteseerDataset(root="data")
        assert dataset.num_features == 3703
        assert dataset.num_classes == 6
        assert isinstance(dataset.data, Data)


class TestPubMedDataset:
    """PubMed 数据集测试"""

    def test_load(self) -> None:
        dataset = PubMedDataset(root="data")
        assert dataset.num_features == 500
        assert dataset.num_classes == 3
        assert isinstance(dataset.data, Data)


class TestGraphDataModule:
    """数据模块测试"""

    def test_wraps_dataset(self) -> None:
        dataset = CoraDataset(root="data")
        dm = GraphDataModule(dataset)
        assert dm.num_features == dataset.num_features
        assert dm.num_classes == dataset.num_classes
        assert dm.data is dataset.data

    def test_splits(self) -> None:
        dataset = CoraDataset(root="data")
        dm = GraphDataModule(dataset)
        assert dm.train_data() is dm.data
        assert dm.val_data() is dm.data
        assert dm.test_data() is dm.data

    def test_node_counts(self) -> None:
        dataset = CoraDataset(root="data")
        dm = GraphDataModule(dataset)
        assert dm.num_train_nodes() == 140
        assert dm.num_val_nodes() == 500
        assert dm.num_test_nodes() == 1000
