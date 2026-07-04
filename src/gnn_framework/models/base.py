"""GNN 模型抽象基类"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch.nn as nn


class BaseModel(nn.Module, ABC):
    """所有 GNN 模型的抽象基类

    子类必须实现 ``forward()``
    """

    @abstractmethod
    def forward(self, *args, **kwargs):
        """模型前向传播"""
