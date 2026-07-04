"""训练 GNN 模型的入口

用法:
    uv run python -m gnn_framework.main
    uv run python -m gnn_framework.main --dataset citeseer
    uv run python -m gnn_framework.main \\
        --resume experiments/cora/gcn/20250101_120000/checkpoints/latest.pt
"""

from __future__ import annotations

import argparse
import logging

from gnn_framework.config import (
    Config,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    TrainingConfig,
)
from gnn_framework.datasets import DatasetRegistry, GraphDataModule
from gnn_framework.experiments import ExperimentManager
from gnn_framework.models import ModelRegistry
from gnn_framework.trainer import Trainer
from gnn_framework.utils import get_device, seed_everything, setup_logging

logger = logging.getLogger("gnn_framework")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="在图上训练 GNN 模型",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=DatasetRegistry.available(),
        help="数据集名称（默认: cora）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=ModelRegistry.available(),
        help="模型名称（默认: gcn）",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="训练轮数（默认: 200）",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="初始学习率（默认: 0.01）",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=None,
        dest="hidden_dim",
        help="隐藏层维度（默认: 64）",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Dropout 概率（默认: 0.5）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="随机种子（默认: 42）",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="用于恢复训练的检查点文件路径",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="禁用 torch.compile",
    )
    return parser


def _resolve_config(args: argparse.Namespace) -> Config:
    """从 CLI 参数构建 Config，未指定时回退到默认值"""
    dataset_name = args.dataset or "cora"
    model_name = args.model or "gcn"
    compile_val = None if not args.no_compile else False

    return Config(
        dataset=DatasetConfig(name=dataset_name),
        model=ModelConfig(
            name=model_name,
            hidden_dim=args.hidden_dim or 64,
            dropout=args.dropout or 0.5,
            compile=compile_val,
        ),
        training=TrainingConfig(
            epochs=args.epochs or 200,
            lr=args.lr or 0.01,
            seed=args.seed or 42,
        ),
        experiment=ExperimentConfig(resume_from=args.resume),
    )


def main() -> None:
    """解析参数、构建组件并开始训练"""
    parser = _build_parser()
    args = parser.parse_args()

    config = _resolve_config(args)

    seed_everything(config.training.seed)

    experiment_manager = ExperimentManager(config)
    experiment_manager.setup()
    setup_logging(save_dir=str(experiment_manager.run_dir))

    device = get_device()

    logger.info("设备: %s", device)
    logger.info("数据集: %s", config.dataset.name)
    logger.info("模型: %s", config.model.name)

    dataset_cls = DatasetRegistry.get(config.dataset.name)
    dataset = dataset_cls(root=config.dataset.root)
    data_module = GraphDataModule(dataset)

    model_cls = ModelRegistry.get(config.model.name)
    model = model_cls(
        in_channels=data_module.num_features,
        hidden_channels=config.model.hidden_dim,
        out_channels=data_module.num_classes,
        dropout=config.model.dropout,
    )

    logger.info("模型: %s, 参数量: %d", model.model_name, model.num_parameters())
    logger.info("实验目录: %s", experiment_manager.run_dir)

    trainer = Trainer(
        model=model,
        data_module=data_module,
        training_config=config.training,
        device=device,
        experiment_manager=experiment_manager,
        compile_model=config.resolve_compile(),
        resume_from=config.experiment.resume_from,
    )

    trainer.train()


if __name__ == "__main__":
    main()
