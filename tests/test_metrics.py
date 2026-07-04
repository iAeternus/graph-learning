"""指标工具测试"""

from __future__ import annotations

import pytest
import torch

from gnn_framework.utils.metrics import accuracy


class TestAccuracy:
    """准确率计算测试"""

    def test_perfect_accuracy(self) -> None:
        output = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
        target = torch.tensor([1, 0, 1])
        assert accuracy(output, target) == 1.0

    def test_half_accuracy(self) -> None:
        output = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
        target = torch.tensor([1, 1, 1])
        assert accuracy(output, target) == pytest.approx(2.0 / 3.0)

    def test_zero_accuracy(self) -> None:
        output = torch.tensor([[0.9, 0.1], [0.7, 0.3]])
        target = torch.tensor([1, 1])
        assert accuracy(output, target) == 0.0

    def test_single_element(self) -> None:
        output = torch.tensor([[0.2, 0.8]])
        target = torch.tensor([1])
        assert accuracy(output, target) == 1.0

    def test_batched(self) -> None:
        output = torch.randn(100, 10)
        target = torch.randint(0, 10, (100,))
        acc = accuracy(output, target)
        assert 0.0 <= acc <= 1.0
