"""模型注册中心

通过 ``@ModelRegistry.register(...)`` 装饰器注册模型，按名称检索
"""

from __future__ import annotations

from collections.abc import Callable

from graph_learning.models.base import BaseModel


class ModelRegistryError(Exception):
    """在注册中心中未找到模型时抛出"""


class ModelRegistry:
    """模型名称到模型类的映射"""

    _registry: dict[str, type[BaseModel]] = {}

    @classmethod
    def register(
        cls,
        name: str,
    ) -> Callable[[type[BaseModel]], type[BaseModel]]:
        """用于注册模型类的装饰器

        Args:
            name: 在配置中用于查找模型的名称

        Returns:
            原封不动的类
        """

        def decorator(model_cls: type[BaseModel]) -> type[BaseModel]:
            cls._registry[name] = model_cls
            return model_cls

        return decorator

    @classmethod
    def get(cls, name: str) -> type[BaseModel]:
        """按名称检索模型类

        Args:
            name: 已注册的模型名称

        Returns:
            模型类

        Raises:
            ModelRegistryError: 若名称未注册
        """
        if name not in cls._registry:
            raise ModelRegistryError(f"未知模型 '{name}'。可用: {list(cls._registry)}")
        return cls._registry[name]

    @classmethod
    def available(cls) -> list[str]:
        """返回已注册模型名称列表

        Returns:
            排序后的模型名称列表
        """
        return sorted(cls._registry)
