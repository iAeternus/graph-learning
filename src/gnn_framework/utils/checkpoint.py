"""检查点保存 / 加载工具"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class CheckpointManager:
    """管理模型检查点

    将最新和最佳（按验证准确率）检查点保存到指定目录

    Args:
        save_dir: 检查点存储目录
    """

    def __init__(self, save_dir: str | Path) -> None:
        self._save_dir = Path(save_dir)
        self._save_dir.mkdir(parents=True, exist_ok=True)
        self._best_val_acc: float = 0.0

    @property
    def latest_path(self) -> Path:
        return self._save_dir / "latest.pt"

    @property
    def best_path(self) -> Path:
        return self._save_dir / "best.pt"

    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        epoch: int,
        val_acc: float,
        history: dict[str, list[float]],
    ) -> Path:
        """保存最新检查点

        Args:
            model: 待保存状态字典的模型
            optimizer: 优化器状态
            scheduler: 可选的调度器状态
            epoch: 当前轮数
            val_acc: 本轮验证准确率
            history: 训练历史字典，键如 ``"loss"``, ``"val_acc"`` 等

        Returns:
            已保存检查点的路径
        """
        state: dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": val_acc,
            "history": history,
        }
        if scheduler is not None:
            state["scheduler_state_dict"] = scheduler.state_dict()

        torch.save(state, self.latest_path)

        if val_acc > self._best_val_acc:
            self._best_val_acc = val_acc
            torch.save(state, self.best_path)

        return self.latest_path

    def load(
        self,
        path: str | Path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        map_location: torch.device | None = None,
    ) -> dict[str, Any]:
        """加载检查点并恢复模型（和可选的优化器）状态

        Args:
            path: 检查点文件路径
            model: 用于加载状态的模型实例
            optimizer: 若提供，恢复优化器状态
            scheduler: 若提供，恢复调度器状态
            map_location: 检查点张量的设备映射

        Returns:
            检查点字典（epoch, val_acc, history）
        """
        state = torch.load(path, map_location=map_location, weights_only=True)

        model.load_state_dict(state["model_state_dict"])

        if optimizer is not None and "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])

        if scheduler is not None and "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])

        return state
