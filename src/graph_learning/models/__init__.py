"""模型包"""

from graph_learning.models.base import BaseModel
from graph_learning.models.gcn import GCN
from graph_learning.models.registry import ModelRegistry

__all__ = [
    "BaseModel",
    "ModelRegistry",
    "GCN",
]
