"""GAT 模型"""

from __future__ import annotations

from typing import override

import torch.nn as nn
from torch_geometric.nn import GATConv

from graph_learning.models.base import BaseGNN
from graph_learning.models.registry import ModelRegistry


@ModelRegistry.register("gat")
class GAT(BaseGNN):
    @override
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        heads: int = 8,
        attn_dropout: float = 0.6,
    ) -> None:
        self._heads = heads
        self._attn_dropout = attn_dropout
        super().__init__(in_channels, hidden_channels, out_channels, num_layers=num_layers, dropout=dropout)

    @override
    def _conv_output_channels(
        self,
        out_channels: int,
        *,
        layer: int,
        is_last: bool,
    ) -> int:
        if is_last:
            return out_channels
        return out_channels * self._heads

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
            return GATConv(in_channels, out_channels, heads=1, concat=False, dropout=self._attn_dropout)
        return GATConv(in_channels, out_channels, heads=self._heads, concat=True, dropout=self._attn_dropout)
