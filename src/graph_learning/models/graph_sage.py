"""GraphSAGE 模型"""

from __future__ import annotations

from typing import override

import torch.nn as nn
from torch_geometric.nn import SAGEConv

from graph_learning.models.base import BaseGNN
from graph_learning.models.registry import ModelRegistry


@ModelRegistry.register("graph-sage")
class GraphSAGE(BaseGNN):
    @override
    def _build_conv(
        self,
        in_channels,
        out_channels,
        *,
        layer,
        is_last,
    ) -> nn.Module:
        return SAGEConv(in_channels, out_channels)
