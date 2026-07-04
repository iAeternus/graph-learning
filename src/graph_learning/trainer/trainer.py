"""可复用的、模型无关且数据集无关的训练器"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast

from graph_learning.config import TrainingConfig
from graph_learning.datasets.data_module import GraphDataModule
from graph_learning.experiments.manager import ExperimentManager
from graph_learning.models.base import BaseModel
from graph_learning.utils.checkpoint import CheckpointManager
from graph_learning.utils.early_stopping import EarlyStopping
from graph_learning.utils.metrics import accuracy

logger = logging.getLogger("graph_learning")


class Trainer:
    """训练、验证和测试 GNN 模型

    Args:
        model: GNN 模型实例
        data_module: 提供训练/验证/测试划分的数据模块
        training_config: 训练超参数
        device: 运行设备
        experiment_manager: 可选的实验管理器，用于日志和检查点
        compile_model: 是否使用 ``torch.compile`` 编译模型
    """

    def __init__(
        self,
        model: BaseModel,
        data_module: GraphDataModule,
        training_config: TrainingConfig,
        device: torch.device,
        experiment_manager: ExperimentManager | None = None,
        compile_model: bool = True,
        resume_from: str | None = None,
    ) -> None:
        self._model = model
        self._data_module = data_module
        self._config = training_config
        self._device = device
        self._experiment_manager = experiment_manager
        self._resume_from = resume_from
        self._checkpoint_manager: CheckpointManager | None = None

        if experiment_manager is not None:
            self._checkpoint_manager = CheckpointManager(experiment_manager.checkpoint_dir)

        self._model = self._model.to(self._device)

        if compile_model:
            try:
                self._model = torch.compile(self._model)
                logger.info("模型已通过 torch.compile() 编译")
            except Exception as exc:
                logger.warning("torch.compile() 失败，使用 eager 模式: %s", exc)

        self._optimizer = torch.optim.AdamW(
            self._model.parameters(),
            lr=self._config.lr,
            weight_decay=self._config.weight_decay,
        )
        self._scaler = GradScaler(enabled=self._device.type == "cuda")
        self._criterion = nn.NLLLoss()
        self._scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        if self._config.use_scheduler:
            self._scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self._optimizer, T_max=self._config.epochs
            )

    def train(self) -> dict[str, list[float]]:
        """执行带早停的完整训练循环

        Returns:
            历史字典，包含每轮 loss、accuracy、val_loss、val_acc 和 lr
        """
        history: dict[str, list[float]] = {
            "loss": [],
            "acc": [],
            "val_loss": [],
            "val_acc": [],
            "lr": [],
            "epoch_time": [],
            "gpu_memory": [],
        }

        early_stopping = EarlyStopping(patience=self._config.patience)

        start_epoch = 1
        if self._resume_from is not None:
            start_epoch = self._load_checkpoint(Path(self._resume_from)) + 1
            if start_epoch > 1:
                logger.info("从第 %d 轮恢复训练", start_epoch)

        for epoch in range(start_epoch, self._config.epochs + 1):
            epoch_start = time.perf_counter()

            train_loss, train_acc = self._train_epoch()
            val_loss, val_acc = self._validate()

            if self._scheduler is not None:
                self._scheduler.step()
            current_lr = self._optimizer.param_groups[0]["lr"]
            epoch_time = time.perf_counter() - epoch_start

            history["loss"].append(train_loss)
            history["acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["lr"].append(current_lr)
            history["epoch_time"].append(epoch_time)

            if self._device.type == "cuda":
                history["gpu_memory"].append(
                    torch.cuda.max_memory_allocated(self._device) / 1024**3
                )
                torch.cuda.reset_peak_memory_stats(self._device)

            logger.info(
                "Epoch %3d/%d | "
                "训练 Loss: %.4f | 训练 Acc: %.4f | "
                "验证 Loss: %.4f | 验证 Acc: %.4f | "
                "LR: %.1e | 耗时: %.2fs",
                epoch,
                self._config.epochs,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
                current_lr,
                epoch_time,
            )

            if self._checkpoint_manager is not None:
                self._checkpoint_manager.save(
                    model=self._model,
                    optimizer=self._optimizer,
                    scheduler=self._scheduler,
                    epoch=epoch,
                    val_acc=val_acc,
                    history=history,
                )

            if early_stopping.step(val_acc):
                logger.info("早停触发于第 %d 轮", epoch)
                break

        test_acc = self._test()
        logger.info("测试准确率: %.4f", test_acc)

        if self._experiment_manager is not None:
            self._experiment_manager.plot_metrics(history)

        return {**history, "test_acc": test_acc}

    def _train_epoch(self) -> tuple[float, float]:
        """单轮训练

        Returns:
            (平均 loss, 准确率) 元组
        """
        self._model.train()
        data = self._data_module.train_data().to(self._device)

        self._optimizer.zero_grad()

        with autocast(device_type=self._device.type, enabled=self._device.type == "cuda"):
            output = self._model(data.x, data.edge_index)
            loss = self._criterion(output[data.train_mask], data.y[data.train_mask])

        self._scaler.scale(loss).backward()
        self._scaler.step(self._optimizer)
        self._scaler.update()

        acc = accuracy(output[data.train_mask], data.y[data.train_mask])
        return loss.item(), acc

    @torch.inference_mode()
    def _validate(self) -> tuple[float, float]:
        """运行验证

        Returns:
            (平均 loss, 准确率) 元组
        """
        self._model.eval()
        data = self._data_module.val_data().to(self._device)

        output = self._model(data.x, data.edge_index)
        loss = self._criterion(output[data.val_mask], data.y[data.val_mask])
        acc = accuracy(output[data.val_mask], data.y[data.val_mask])

        return loss.item(), acc

    @torch.inference_mode()
    def test(self) -> float:
        """运行测试集评估（公开接口）

        Returns:
            测试准确率
        """
        return self._test()

    def _test(self) -> float:
        """运行测试集评估

        Returns:
            测试准确率
        """
        self._model.eval()
        data = self._data_module.test_data().to(self._device)

        output = self._model(data.x, data.edge_index)
        acc = accuracy(output[data.test_mask], data.y[data.test_mask])

        return acc

    @torch.inference_mode()
    def predict(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """对任意图数据执行推理

        Args:
            x: 节点特征矩阵
            edge_index: 边索引

        Returns:
            预测的类别索引
        """
        self._model.eval()
        output = self._model(x.to(self._device), edge_index.to(self._device))
        return output.argmax(dim=1)

    def _load_checkpoint(self, path: Path) -> int:
        """加载检查点并恢复模型状态

        Args:
            path: 检查点文件路径

        Returns:
            应从中恢复训练的轮数
        """
        if self._checkpoint_manager is None:
            raise RuntimeError("检查点管理器未初始化")

        state = self._checkpoint_manager.load(
            path=str(path),
            model=self._model,
            optimizer=self._optimizer,
            scheduler=self._scheduler,
            map_location=self._device,
        )
        return state["epoch"]
