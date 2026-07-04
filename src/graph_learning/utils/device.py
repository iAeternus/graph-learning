"""设备选择辅助函数"""

from __future__ import annotations

import torch


def get_device() -> torch.device:
    """选择最佳可用设备

    优先级: CUDA → MPS → CPU

    Returns:
        ``torch.device`` 实例
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
