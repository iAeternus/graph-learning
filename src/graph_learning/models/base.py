"""GNN 模型基类"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import override

import torch
import torch.nn.functional as F
import torch.nn as nn


class BaseModel(nn.Module):
    """所有图神经网络模型的基类"""

    @property
    def model_name(self) -> str:
        """模型类名"""
        return self.__class__.__name__

    @property
    def device(self) -> torch.device:
        """模型参数所在设备，无参数时回退到 CPU"""
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def num_parameters(self, trainable_only: bool = True) -> int:
        """统计模型参数量

        Args:
            trainable_only: 若为 ``True``，仅统计 ``requires_grad=True`` 的参数

        Returns:
            参数总数
        """
        params = self.parameters()
        if trainable_only:
            params = (p for p in params if p.requires_grad)
        return sum(p.numel() for p in params)

    def reset_parameters(self) -> None:
        """重置所有可学习参数

        默认遍历所有子模块，调用各自的 ``reset_parameters()``（如果存在）。
        子类可按需覆盖此方法
        """
        for module in self.children():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

    @override
    def forward(self, *args, **kwargs):
        """前向传播，子类应覆盖此方法"""
        return args[0] if args else None

    @override
    def extra_repr(self) -> str:
        """额外的模型描述信息，子类可覆盖以增强 ``print(model)`` 输出"""
        return ""


class BaseGNN(BaseModel, ABC):
    """所有消息传递 GNN 的基类

    实现了绝大多数GNN共用的前向传播流程
    Input -> Conv -> ReLU -> Dropout -> ... -> Conv -> LogSoftmax

    子类仅需实现_build_conv()
    """

    @override
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        if num_layers < 2:
            raise ValueError("num_layers must >= 2")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout = dropout

        self._convs = nn.ModuleList()

        current_in = in_channels

        # 第一层
        self._convs.append(
            self._build_conv(
                current_in,
                hidden_channels,
                layer=0,
                is_last=False,
            )
        )
        current_in = self._conv_output_channels(hidden_channels, layer=0, is_last=False)

        # 中间层
        for layer in range(1, num_layers - 1):
            self._convs.append(
                self._build_conv(
                    current_in,
                    hidden_channels,
                    layer=layer,
                    is_last=False,
                )
            )
            current_in = self._conv_output_channels(hidden_channels, layer=layer, is_last=False)

        # 输出层
        self._convs.append(
            self._build_conv(
                current_in,
                out_channels,
                layer=num_layers - 1,
                is_last=True,
            )
        )

    @abstractmethod
    def _build_conv(
        self,
        in_channels: int,
        out_channels: int,
        *,
        layer: int,
        is_last: bool,
    ) -> nn.Module:
        """构建一层图卷积

        Args:
            in_channels: 输入维度
            out_channels: 输出维度
            layer: 当前层编号
            is_last: 是否为最后一层
        """

    def _conv_output_channels(
        self,
        out_channels: int,
        *,
        layer: int,
        is_last: bool,
    ) -> int:
        """返回 ``_build_conv`` 的实际输出维度

        默认返回 ``out_channels``。子类如 GAT（multi-head）可覆盖此方法

        Args:
            out_channels: 传入 ``_build_conv`` 的 ``out_channels``
            layer: 当前层编号
            is_last: 是否为最后一层

        Returns:
            该层 conv 的实际输出通道数
        """
        return out_channels

    @override
    def reset_parameters(self) -> None:
        for conv in self._convs:
            conv.reset_parameters()

    @override
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv in self._convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self._convs[-1](x, edge_index)

        return F.log_softmax(x, dim=1)

    @override
    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, "
            f"hidden_channels={self.hidden_channels}, "
            f"out_channels={self.out_channels}, "
            f"num_layers={self.num_layers}, "
            f"dropout={self.dropout}"
        )
