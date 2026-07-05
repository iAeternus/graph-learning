"""训练 GNN 模型的入口

用法:
    uv run python -m graph_learning.main
    uv run python -m graph_learning.main --config configs/baseline/gcn-cora.yaml
    uv run python -m graph_learning.main --dataset citeseer
    uv run python -m graph_learning.main --seeds 42,123,456
    uv run python -m graph_learning.main \\
        --resume experiments/cora/gcn/20250101_120000/checkpoints/latest.pt
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from graph_learning.config import (
    Config,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    TrainingConfig,
    model_defaults,
)
from graph_learning.datasets import DatasetRegistry, GraphDataModule
from graph_learning.experiments import ExperimentManager
from graph_learning.models import ModelRegistry
from graph_learning.trainer import Trainer
from graph_learning.utils import get_device, seed_everything, setup_logging

logger = logging.getLogger("graph_learning")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="在图上训练 GNN 模型",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML 配置文件路径（配置文件中参数可通过 CLI 覆盖）",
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
        help="训练轮数（默认: 100）",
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
        help="隐藏层维度（默认: 16）",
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
        help="随机种子（搭配 --seeds 使用时忽略）",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="逗号分隔的种子列表，用于多 seed 评估（例: '42,123,456'）",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        dest="weight_decay",
        help="L2 正则化系数（默认取决于模型）",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="早停耐心值（默认: 10）",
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


def _parse_seeds(args: argparse.Namespace) -> list[int]:
    """解析种子列表，支持单 seed 和多 seed 两种方式"""
    if args.seeds is not None:
        return [int(s.strip()) for s in args.seeds.split(",")]
    return [args.seed or 42]


def _resolve_config(args: argparse.Namespace) -> Config:
    """从 CLI 参数和可选的 YAML 配置构建 Config

    优先级: 显式 CLI 参数 > YAML 配置 > 模型默认值 > 代码默认值

    ``experiment.seeds`` 保留完整的多 seed 列表；
    ``training.seed`` 设为第一个 seed（多 seed 运行时会被 ``with_seed()`` 覆盖）
    """
    seeds = _parse_seeds(args)

    if args.config is not None:
        return Config.from_cli(
            args.config,
            seeds=seeds,
            dataset=args.dataset,
            model=args.model,
            epochs=args.epochs,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            weight_decay=args.weight_decay,
            patience=args.patience,
            resume=args.resume,
            no_compile=args.no_compile,
        )

    model_name = args.model or "gcn"
    dataset_name = args.dataset or "cora"
    defaults = model_defaults(model_name)
    compile_val = None if not args.no_compile else False

    return Config(
        dataset=DatasetConfig(name=dataset_name),
        model=ModelConfig(
            name=model_name,
            hidden_dim=defaults["hidden_dim"] if args.hidden_dim is None else args.hidden_dim,
            dropout=defaults["dropout"] if args.dropout is None else args.dropout,
            compile=compile_val,
        ),
        training=TrainingConfig(
            epochs=100 if args.epochs is None else args.epochs,
            lr=defaults["lr"] if args.lr is None else args.lr,
            weight_decay=defaults["weight_decay"] if args.weight_decay is None else args.weight_decay,
            patience=10 if args.patience is None else args.patience,
            seed=seeds[0],
        ),
        experiment=ExperimentConfig(
            resume_from=args.resume,
            seeds=seeds,
        ),
    )


def _run_experiment(
    config: Config,
    run_dir: Path,
) -> float:
    """使用给定的配置和运行目录执行单次训练

    Args:
        config: 实验配置（seed 已在此函数外部设置）
        run_dir: 运行目录（已包含 checkpoints / plots 子目录）

    Returns:
        测试准确率
    """
    seed_everything(config.training.seed)

    device = get_device()

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    config.to_json(run_dir / "config.json")
    setup_logging(save_dir=str(run_dir))

    logger.info("设备: %s", device)
    logger.info("数据集: %s", config.dataset.name)
    logger.info("模型: %s", config.model.name)
    logger.info("学习率: %s", config.training.lr)
    logger.info("Weight Decay: %s", config.training.weight_decay)
    logger.info("隐藏层维度: %d", config.model.hidden_dim)
    logger.info("Dropout: %s", config.model.dropout)
    logger.info("Seed: %d", config.training.seed)

    dataset_cls = DatasetRegistry.get(config.dataset.name)
    dataset = dataset_cls(root=config.dataset.root)
    data_module = GraphDataModule(dataset)

    model_cls = ModelRegistry.get(config.model.name)
    model_kwargs = dict(
        in_channels=data_module.num_features,
        hidden_channels=config.model.hidden_dim,
        out_channels=data_module.num_classes,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
        **config.model.kwargs,
    )
    model = model_cls(**model_kwargs)

    logger.info("模型: %s, 参数量: %d", model.model_name, model.num_parameters())
    logger.info("运行目录: %s", run_dir)

    experiment_manager = ExperimentManager(config)
    experiment_manager._run_dir = run_dir

    trainer = Trainer(
        model=model,
        data_module=data_module,
        training_config=config.training,
        device=device,
        experiment_manager=experiment_manager,
        compile_model=config.resolve_compile(),
        resume_from=config.experiment.resume_from,
    )

    history = trainer.train()
    return history["test_acc"]


def main() -> None:
    """解析参数、构建组件并开始训练（支持单 seed 和多 seed 模式）"""
    parser = _build_parser()
    args = parser.parse_args()

    config = _resolve_config(args)
    seeds = config.experiment.seeds

    if len(seeds) == 1:
        config = config.with_seed(seeds[0])
        exp_manager = ExperimentManager(config)
        run_dir = exp_manager.setup()
        _run_experiment(config, run_dir)
        return

    # 多 seed 模式
    exp_manager = ExperimentManager(config)
    parent_dir = exp_manager.setup_multi()

    results: dict[int, float] = {}
    for idx, seed in enumerate(seeds):
        seed_config = config.with_seed(seed)
        seed_dir = exp_manager.seed_run_dir(seed)
        logger.info("=" * 60)
        logger.info("运行 seed=%d  (%d/%d)", seed, idx + 1, len(seeds))
        logger.info("=" * 60)
        acc = _run_experiment(seed_config, seed_dir)
        results[seed] = acc

    summary = exp_manager.summarize_seeds(results)
    logger.info("=" * 60)
    logger.info("多 seed 评估完成 (seeds=%s)", seeds)
    for s, acc in results.items():
        logger.info("  seed=%d: %.4f", s, acc)
    logger.info("  Test Acc: %.4f \u00b1 %.4f", summary["mean"], summary["std"])
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
