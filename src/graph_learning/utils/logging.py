"""日志配置"""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logging(save_dir: str | Path | None = None) -> logging.Logger:
    """配置根 logger，包含控制台（和可选的日志文件）handler

    Args:
        save_dir: 若提供，日志将同时写入 ``save_dir / "train.log"``

    Returns:
        配置完成的根 logger
    """
    logger = logging.getLogger("graph_learning")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    if save_dir is not None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(save_path / "train.log")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
