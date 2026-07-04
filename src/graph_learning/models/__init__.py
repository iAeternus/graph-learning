"""模型包"""

import importlib
import pkgutil

from graph_learning.models.base import BaseModel
from graph_learning.models.gcn import GCN
from graph_learning.models.registry import ModelRegistry

# 自动发现所有模型模块，确保 @ModelRegistry.register 装饰器在新文件中也能执行
__model_modules: list[str] = []
for _finder, _name, _ispkg in pkgutil.iter_modules(__path__):
    if _name not in ("__init__", "base", "registry", "gcn"):
        importlib.import_module(f"graph_learning.models.{_name}")
        __model_modules.append(_name)

__all__ = [
    "BaseModel",
    "ModelRegistry",
    "GCN",
]
