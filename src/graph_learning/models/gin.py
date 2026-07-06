"""GIN 模型"""

from __future__ import annotations

from typing import override

import torch.nn as nn
from torch_geometric.nn import GINConv

from graph_learning.models.base import BaseGNN
from graph_learning.models.registry import ModelRegistry


@ModelRegistry.register("gin")
class GIN(BaseGNN):
    @override
    def _build_conv(
        self,
        in_channels,
        out_channels,
        *,
        layer,
        is_last,
    ) -> nn.Module:
        if is_last:
            mlp = nn.Sequential(
                nn.Linear(in_channels, out_channels),
                nn.ReLU(),
                nn.Linear(out_channels, out_channels),
            )
        else:
            mlp = nn.Sequential(
                nn.Linear(in_channels, out_channels),
                nn.ReLU(),
                nn.Dropout(self.dropout * 0.4),
                nn.Linear(out_channels, out_channels),
            )
        return GINConv(mlp)
