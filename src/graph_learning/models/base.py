"""GNN 模型基类"""

from __future__ import annotations

import torch
import torch.nn as nn


class BaseModel(nn.Module):
    """所有图神经网络模型的基类

    提供模型名、设备、参数量统计等通用接口，子类覆盖 ``forward()`` 即可使用
    """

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

    def forward(self, *args, **kwargs):
        """前向传播，子类应覆盖此方法"""
        return args[0] if args else None

    def extra_repr(self) -> str:
        """额外的模型描述信息，子类可覆盖以增强 ``print(model)`` 输出"""
        return ""
