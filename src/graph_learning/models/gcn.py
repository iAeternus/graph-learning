"""用于节点分类的 GCN 模型"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from graph_learning.models.base import BaseModel
from graph_learning.models.registry import ModelRegistry


@ModelRegistry.register("gcn")
class GCN(BaseModel):
    """两层图卷积网络

    架构: Input → Dropout → GCNConv → ReLU → Dropout → GCNConv → LogSoftmax

    Args:
        in_channels: 输入特征数
        hidden_channels: 隐藏单元数
        out_channels: 输出类别数
        dropout: Dropout 概率
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.dropout = dropout

        self._conv1 = GCNConv(in_channels, hidden_channels)
        self._conv2 = GCNConv(hidden_channels, out_channels)

    def reset_parameters(self) -> None:
        """重置两层 GCNConv 的参数"""
        self._conv1.reset_parameters()
        self._conv2.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """前向传播

        Args:
            x: 节点特征矩阵 ``(N, in_channels)``
            edge_index: 边索引 ``(2, E)``

        Returns:
            对数概率 ``(N, out_channels)``
        """
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self._conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self._conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

    def extra_repr(self) -> str:
        """模型关键参数描述"""
        return (
            f"in_channels={self.in_channels}, "
            f"hidden_channels={self.hidden_channels}, "
            f"out_channels={self.out_channels}, "
            f"dropout={self.dropout}"
        )
