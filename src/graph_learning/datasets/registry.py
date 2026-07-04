"""数据集注册中心

通过 ``@DatasetRegistry.register(...)`` 装饰器注册数据集，按名称检索
"""

from __future__ import annotations

from collections.abc import Callable

from graph_learning.datasets.base import BaseGraphDataset


class DatasetRegistryError(Exception):
    """在注册中心中未找到数据集时抛出"""


class DatasetRegistry:
    """数据集名称到数据集类的映射"""

    _registry: dict[str, type[BaseGraphDataset]] = {}

    @classmethod
    def register(
        cls,
        name: str,
    ) -> Callable[[type[BaseGraphDataset]], type[BaseGraphDataset]]:
        """用于注册数据集类的装饰器

        Args:
            name: 在配置中用于查找数据集的名称

        Returns:
            原封不动的类
        """

        def decorator(dataset_cls: type[BaseGraphDataset]) -> type[BaseGraphDataset]:
            cls._registry[name] = dataset_cls
            return dataset_cls

        return decorator

    @classmethod
    def get(cls, name: str) -> type[BaseGraphDataset]:
        """按名称检索数据集类

        Args:
            name: 已注册的数据集名称

        Returns:
            数据集类

        Raises:
            DatasetRegistryError: 若名称未注册
        """
        if name not in cls._registry:
            raise DatasetRegistryError(
                f"未知数据集 '{name}'。可用: {list(cls._registry)}"
            )
        return cls._registry[name]

    @classmethod
    def available(cls) -> list[str]:
        """返回已注册数据集名称列表

        Returns:
            排序后的数据集名称列表
        """
        return sorted(cls._registry)
