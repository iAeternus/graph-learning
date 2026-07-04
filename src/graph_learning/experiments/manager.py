"""实验目录与产物管理"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

from graph_learning.config import Config

# 常见 CJK 字体优先级列表（跨平台）
_CJK_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "WenQuanYi Micro Hei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "AR PL UMing CN",
]


def _configure_cjk_font() -> None:
    """检测并设置可用的 CJK 字体，避免绘图时中文缺字警告"""
    from matplotlib.font_manager import FontProperties, fontManager

    for name in _CJK_FONT_CANDIDATES:
        try:
            font = FontProperties(family=name)
            font_path = fontManager.findfont(font, fallback_to_default=False)
            if font_path:
                matplotlib.rcParams["font.sans-serif"] = [name] + matplotlib.rcParams["font.sans-serif"]
                matplotlib.rcParams["axes.unicode_minus"] = False
                return
        except Exception:
            continue


class ExperimentManager:
    """创建并管理实验目录

    目录结构::

        {save_dir}/{dataset}/{model}/{timestamp}/
            config.json
            train.log
            checkpoints/
                latest.pt
                best.pt
            plots/
                loss.png
                accuracy.png

    Args:
        config: 实验配置
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._run_dir: Path | None = None

    @property
    def run_dir(self) -> Path:
        """当前运行目录（在 ``setup`` 之后设置）"""
        if self._run_dir is None:
            raise RuntimeError("请在访问 run_dir 之前调用 setup()")
        return self._run_dir

    @property
    def checkpoint_dir(self) -> Path:
        """检查点子目录路径"""
        return self.run_dir / "checkpoints"

    @property
    def plots_dir(self) -> Path:
        """图表子目录路径"""
        return self.run_dir / "plots"

    def setup(self) -> Path:
        """创建实验目录树

        Returns:
            运行目录路径
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._run_dir = (
            Path(self._config.experiment.save_dir)
            / self._config.dataset.name
            / self._config.model.name
            / timestamp
        )
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        self._config.to_json(self.run_dir / "config.json")
        return self._run_dir

    def plot_metrics(self, history: dict[str, list[float]]) -> None:
        """根据训练历史绘制 loss 和 accuracy 曲线

        Args:
            history: 包含 ``"loss"``、``"val_loss"``、``"acc"`` 和 ``"val_acc"`` 列表的字典
        """
        _configure_cjk_font()
        epochs = range(1, len(history.get("loss", [])) + 1)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        if "loss" in history:
            ax1.plot(epochs, history["loss"], label="训练 Loss")
        if "val_loss" in history:
            ax1.plot(epochs, history["val_loss"], label="验证 Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        if "acc" in history:
            ax2.plot(epochs, history["acc"], label="训练 Acc")
        if "val_acc" in history:
            ax2.plot(epochs, history["val_acc"], label="验证 Acc")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        fig.savefig(self.plots_dir / "loss_accuracy.png", dpi=150)
        plt.close(fig)
