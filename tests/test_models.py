"""模型层测试"""

from __future__ import annotations

import pytest
import torch

from gnn_framework.models import GCN, BaseModel, ModelRegistry
from gnn_framework.models.registry import ModelRegistryError


class TestModelRegistry:
    """模型注册中心测试"""

    def test_register_and_get(self) -> None:
        cls = ModelRegistry.get("gcn")
        assert cls is GCN

    def test_get_unknown(self) -> None:
        with pytest.raises(ModelRegistryError, match="unknown_model"):
            ModelRegistry.get("unknown_model")

    def test_available(self) -> None:
        available = ModelRegistry.available()
        assert "gcn" in available

    def test_base_model_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            BaseModel()  # type: ignore[abstract]


class TestGCN:
    """GCN 模型测试"""

    def test_forward_shape(self) -> None:
        model = GCN(
            in_channels=100,
            hidden_channels=64,
            out_channels=7,
            dropout=0.5,
        )
        x = torch.randn(10, 100)
        edge_index = torch.randint(0, 10, (2, 40))

        output = model(x, edge_index)
        assert output.shape == (10, 7)

    def test_output_is_log_prob(self) -> None:
        model = GCN(
            in_channels=100,
            hidden_channels=64,
            out_channels=7,
            dropout=0.0,
        )
        model.eval()
        x = torch.randn(10, 100)
        edge_index = torch.randint(0, 10, (2, 40))

        output = model(x, edge_index)
        assert torch.allclose(output.exp().sum(dim=1), torch.ones(10))

    def test_gradient_flow(self) -> None:
        model = GCN(
            in_channels=100,
            hidden_channels=16,
            out_channels=3,
            dropout=0.0,
        )
        x = torch.randn(5, 100)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]])
        target = torch.tensor([0, 1, 2, 1, 0])

        output = model(x, edge_index)
        loss = torch.nn.functional.nll_loss(output, target)
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"{name} 无梯度"
            assert param.grad.abs().sum().item() > 0, f"{name} 梯度为零"

    def test_dropout_training_vs_eval(self) -> None:
        model = GCN(
            in_channels=10,
            hidden_channels=16,
            out_channels=3,
            dropout=0.5,
        )
        x = torch.randn(10, 10)
        edge_index = torch.randint(0, 10, (2, 30))

        model.train()
        train_output = model(x, edge_index)

        model.eval()
        eval_output = model(x, edge_index)

        assert not torch.allclose(train_output, eval_output)
