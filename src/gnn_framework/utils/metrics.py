"""评估指标"""

from __future__ import annotations

import torch


def accuracy(output: torch.Tensor, target: torch.Tensor) -> float:
    """计算分类准确率

    Args:
        output: 模型 logits，形状 ``(N, C)``
        target: 真实标签，形状 ``(N,)``

    Returns:
        [0, 1] 范围内的准确率
    """
    pred = output.argmax(dim=1)
    correct = (pred == target).sum().item()
    return correct / target.size(0)
