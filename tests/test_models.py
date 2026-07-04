"""模型层测试"""

from __future__ import annotations

import pytest
import torch

from graph_learning.models import GCN, BaseModel, ModelRegistry
from graph_learning.models.registry import ModelRegistryError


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


class TestBaseModel:
    """BaseModel 基础功能测试"""

    def test_instantiate(self) -> None:
        model = BaseModel()
        assert isinstance(model, BaseModel)

    def test_model_name(self) -> None:
        model = BaseModel()
        assert model.model_name == "BaseModel"

    def test_device_no_params(self) -> None:
        model = BaseModel()
        assert model.device.type == "cpu"

    def test_num_parameters_empty(self) -> None:
        model = BaseModel()
        assert model.num_parameters() == 0
        assert model.num_parameters(trainable_only=False) == 0

    def test_forward_passthrough(self) -> None:
        model = BaseModel()
        x = torch.randn(3, 5)
        assert torch.equal(model(x), x)

    def test_extra_repr_empty(self) -> None:
        model = BaseModel()
        assert model.extra_repr() == ""


class TestGCN:
    """GCN 模型测试"""

    @staticmethod
    def _make_model(**kwargs) -> GCN:
        defaults = dict(
            in_channels=100,
            hidden_channels=16,
            out_channels=7,
            dropout=0.5,
        )
        defaults.update(kwargs)
        return GCN(**defaults)

    def test_forward_shape(self) -> None:
        model = self._make_model()
        x = torch.randn(10, 100)
        edge_index = torch.randint(0, 10, (2, 40))

        output = model(x, edge_index)
        assert output.shape == (10, 7)

    def test_output_is_log_prob(self) -> None:
        model = self._make_model(dropout=0.0)
        model.eval()
        x = torch.randn(10, 100)
        edge_index = torch.randint(0, 10, (2, 40))

        output = model(x, edge_index)
        assert torch.allclose(output.exp().sum(dim=1), torch.ones(10))

    def test_gradient_flow(self) -> None:
        model = self._make_model(hidden_channels=16, out_channels=3, dropout=0.0)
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
        model = self._make_model(in_channels=10, hidden_channels=16, out_channels=3)
        x = torch.randn(10, 10)
        edge_index = torch.randint(0, 10, (2, 30))

        model.train()
        train_output = model(x, edge_index)

        model.eval()
        eval_output = model(x, edge_index)

        assert not torch.allclose(train_output, eval_output)


class TestGCNBaseFeatures:
    """GCN 继承自 BaseModel 的通用功能测试"""

    @staticmethod
    def _make_model(**kwargs) -> GCN:
        defaults = dict(
            in_channels=100,
            hidden_channels=16,
            out_channels=7,
            dropout=0.5,
        )
        defaults.update(kwargs)
        return GCN(**defaults)

    def test_model_name(self) -> None:
        model = self._make_model()
        assert model.model_name == "GCN"

    def test_device(self) -> None:
        model = self._make_model()
        assert model.device.type == "cpu"

    def test_num_parameters_trainable(self) -> None:
        model = self._make_model()
        n = model.num_parameters(trainable_only=True)
        assert n > 0

    def test_num_parameters_all(self) -> None:
        model = self._make_model()
        trainable = model.num_parameters(trainable_only=True)
        total = model.num_parameters(trainable_only=False)
        assert total == trainable  # GCN 没有冻结参数
        assert total > 0

    def test_reset_parameters_changes_values(self) -> None:
        model = self._make_model()
        # 获取第一层卷积权重副本
        w_before = model._convs[0].lin.weight.clone()
        model.reset_parameters()
        w_after = model._convs[0].lin.weight
        assert not torch.allclose(w_before, w_after)

    def test_extra_repr(self) -> None:
        model = self._make_model()
        s = model.extra_repr()
        assert "in_channels=100" in s
        assert "hidden_channels=16" in s
        assert "out_channels=7" in s
        assert "dropout=0.5" in s
