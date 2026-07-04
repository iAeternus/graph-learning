"""模型包"""

from gnn_framework.models.base import BaseModel
from gnn_framework.models.gcn import GCN
from gnn_framework.models.registry import ModelRegistry

__all__ = [
    "BaseModel",
    "ModelRegistry",
    "GCN",
]
