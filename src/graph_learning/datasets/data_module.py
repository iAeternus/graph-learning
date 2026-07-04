"""GraphDataModule — 数据集访问的统一接口

``GraphDataModule`` 封装 ``BaseGraphDataset`` 并暴露底层 ``Data`` 对象。
对于直推式（全批量）学习，所有划分共享同一个 ``Data`` 实例；掩码决定哪些节点属于训练 / 验证 / 测试集
"""

from __future__ import annotations

from torch_geometric.data import Data

from graph_learning.datasets.base import BaseGraphDataset


class GraphDataModule:
    """与具体数据集无关的统一数据接口

    Args:
        dataset: ``BaseGraphDataset`` 实例
    """

    def __init__(self, dataset: BaseGraphDataset) -> None:
        self._dataset = dataset
        self._data = dataset.data

    @property
    def num_features(self) -> int:
        """每个节点的输入特征数"""
        return self._dataset.num_features

    @property
    def num_classes(self) -> int:
        """目标类别数"""
        return self._dataset.num_classes

    @property
    def data(self) -> Data:
        """完整 ``Data`` 对象（所有划分）"""
        return self._data

    def train_data(self) -> Data:
        """返回训练集划分的数据

        返回同一个 ``Data`` 对象；``train_mask`` 用于选择训练节点
        """
        return self._data

    def val_data(self) -> Data:
        """返回验证集划分的数据"""
        return self._data

    def test_data(self) -> Data:
        """返回测试集划分的数据"""
        return self._data

    def num_train_nodes(self) -> int:
        """训练节点数"""
        return int(self._data.train_mask.sum().item())

    def num_val_nodes(self) -> int:
        """验证节点数"""
        return int(self._data.val_mask.sum().item())

    def num_test_nodes(self) -> int:
        """测试节点数"""
        return int(self._data.test_mask.sum().item())
