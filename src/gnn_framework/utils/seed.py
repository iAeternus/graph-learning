"""可复现性辅助工具"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """设置所有相关随机种子以确保确定性运行

    设置 ``random``、``numpy``、``torch``（CPU + CUDA）的种子，
    并将 ``torch.backends.cudnn`` 设为确定性模式

    Args:
        seed: 种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
