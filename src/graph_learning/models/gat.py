"""GAT 模型"""

from __future__ import annotations

import torch.nn as nn
from torch_geometric.nn import GATConv

from graph_learning.models.base import BaseGNN
from graph_learning.models.registry import ModelRegistry


@ModelRegistry.register("gat")
class GAT(BaseGNN):
    def _build_conv(
        self,
        in_channels,
        out_channels,
        *,
        layer,
        is_last,
    ) -> nn.Module:
        return GATConv(in_channels, out_channels)
