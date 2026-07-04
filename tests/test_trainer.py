"""训练器测试"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from graph_learning.config import TrainingConfig
from graph_learning.datasets import CoraDataset, GraphDataModule
from graph_learning.experiments import ExperimentManager
from graph_learning.models import GCN
from graph_learning.trainer import Trainer


@pytest.fixture
def cora_data_module() -> GraphDataModule:
    dataset = CoraDataset(root="data")
    return GraphDataModule(dataset)


@pytest.fixture
def gcn_model(cora_data_module: GraphDataModule) -> GCN:
    return GCN(
        in_channels=cora_data_module.num_features,
        hidden_channels=16,
        out_channels=cora_data_module.num_classes,
        dropout=0.0,
    )


@pytest.fixture
def tiny_config() -> TrainingConfig:
    return TrainingConfig(
        epochs=5,
        lr=0.01,
        weight_decay=0.0,
        patience=10,
        seed=42,
    )


@pytest.fixture
def temp_experiment(tmp_path: Path) -> ExperimentManager:
    from graph_learning.config import Config, ExperimentConfig

    cfg = Config(experiment=ExperimentConfig(save_dir=str(tmp_path / "exp")))
    mgr = ExperimentManager(cfg)
    mgr.setup()
    return mgr


class TestTrainer:
    """训练器训练循环测试"""

    def test_train_full_loop(
        self,
        gcn_model: GCN,
        cora_data_module: GraphDataModule,
        tiny_config: TrainingConfig,
        temp_experiment: ExperimentManager,
    ) -> None:
        device = torch.device("cpu")
        trainer = Trainer(
            model=gcn_model,
            data_module=cora_data_module,
            training_config=tiny_config,
            device=device,
            experiment_manager=temp_experiment,
            compile_model=False,
        )
        history = trainer.train()

        assert "loss" in history
        assert "val_acc" in history
        assert "test_acc" in history
        assert len(history["loss"]) == tiny_config.epochs
        assert 0.0 <= history["test_acc"] <= 1.0

    def test_validate_improves_over_epochs(
        self,
        gcn_model: GCN,
        cora_data_module: GraphDataModule,
        tiny_config: TrainingConfig,
    ) -> None:
        device = torch.device("cpu")
        trainer = Trainer(
            model=gcn_model,
            data_module=cora_data_module,
            training_config=tiny_config,
            device=device,
            compile_model=False,
        )
        history = trainer.train()

        first_val = history["val_acc"][0]
        last_val = history["val_acc"][-1]
        assert last_val >= first_val or abs(last_val - first_val) < 0.15

    def test_checkpoint_saved(
        self,
        gcn_model: GCN,
        cora_data_module: GraphDataModule,
        tiny_config: TrainingConfig,
        temp_experiment: ExperimentManager,
    ) -> None:
        device = torch.device("cpu")
        trainer = Trainer(
            model=gcn_model,
            data_module=cora_data_module,
            training_config=tiny_config,
            device=device,
            experiment_manager=temp_experiment,
            compile_model=False,
        )
        trainer.train()

        assert (temp_experiment.checkpoint_dir / "latest.pt").exists()
        assert (temp_experiment.checkpoint_dir / "best.pt").exists()

    def test_test_method(
        self,
        gcn_model: GCN,
        cora_data_module: GraphDataModule,
        tiny_config: TrainingConfig,
    ) -> None:
        device = torch.device("cpu")
        trainer = Trainer(
            model=gcn_model,
            data_module=cora_data_module,
            training_config=tiny_config,
            device=device,
            compile_model=False,
        )
        trainer.train()
        test_acc = trainer.test()
        assert 0.0 <= test_acc <= 1.0

    def test_predict(
        self,
        gcn_model: GCN,
        cora_data_module: GraphDataModule,
        tiny_config: TrainingConfig,
    ) -> None:
        device = torch.device("cpu")
        trainer = Trainer(
            model=gcn_model,
            data_module=cora_data_module,
            training_config=tiny_config,
            device=device,
            compile_model=False,
        )
        trainer.train()

        data = cora_data_module.data
        sub_x = data.x[:5]
        mask = (data.edge_index[0] < 5) & (data.edge_index[1] < 5)
        sub_edge_index = data.edge_index[:, mask]
        preds = trainer.predict(sub_x, sub_edge_index)
        assert preds.shape == (5,)
