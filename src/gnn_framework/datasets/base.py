"""图数据集抽象基类"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from torch_geometric.data import Data


class BaseGraphDataset(ABC):
    """所有图数据集的抽象基类

    子类必须提供数据集 ``name``、特征数和类别数，以及返回 ``Data`` 对象的 ``data`` 属性
    """

    name: ClassVar[str] = ""

    @property
    @abstractmethod
    def num_features(self) -> int:
        """输入节点特征数"""

    @property
    @abstractmethod
    def num_classes(self) -> int:
        """目标类别数"""

    @property
    @abstractmethod
    def data(self) -> Data:
        """完整 ``Data`` 对象（直推式设置）"""
