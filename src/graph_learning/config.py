"""集中式配置数据类

所有实验参数均定义于此。子配置组合为单个 ``Config`` 根对象，
支持 JSON / YAML 序列化与 CLI 覆盖合并。
"""

from __future__ import annotations

import json
import sys
import warnings
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


_DEFAULTS_DIR = Path(__file__).resolve().parent.parent.parent / "configs" / "defaults"


class TaskType(str, Enum):
    """图学习任务类型

    用于区分不同的训练与评估策略：
    - ``NODE_CLASSIFICATION``: 直推式节点分类
    - ``RECOMMENDATION``: 推荐系统（协同过滤 + KG 增强）
    - ``KNOWLEDGE_GRAPH``: 知识图谱嵌入学习
    - ``SELF_SUPERVISED``: 自监督图表示学习
    """

    NODE_CLASSIFICATION = "node-classification"
    RECOMMENDATION = "recommendation"
    KNOWLEDGE_GRAPH = "knowledge-graph"
    SELF_SUPERVISED = "self-supervised"


def _load_defaults_file(model_name: str) -> dict[str, Any] | None:
    """加载 ``configs/defaults/{model}.yaml``

    返回 ``None`` 表示文件不存在
    """
    path = _DEFAULTS_DIR / f"{model_name}.yaml"
    if not path.exists():
        return None
    with open(path) as f:
        return yaml.safe_load(f)


def model_defaults(model_name: str) -> dict[str, Any]:
    """加载指定模型的论文推荐默认超参数

    Args:
        model_name: 模型名称

    Returns:
        包含 ``hidden_dim``, ``dropout``, ``lr``, ``weight_decay`` 等键的扁平字典
    """
    data = _load_defaults_file(model_name)
    if data is None:
        warnings.warn(
            f"默认配置文件不存在: {model_name}.yaml，使用空字典",
            stacklevel=2,
        )
        return {}

    flat: dict[str, Any] = {}
    flat.update(data.get("model", {}))
    flat.update(data.get("training", {}))
    return flat


@dataclass(slots=True, frozen=True)
class DatasetConfig:
    """数据集相关设置

    Attributes:
        name: 数据集名称 (cora, citeseer, pubmed)
        root: 包含原始数据集文件的根目录
    """

    name: str = "cora"
    root: str = "data"


@dataclass(slots=True, frozen=True)
class ModelConfig:
    """模型架构设置

    Attributes:
        name: 模型名称 (gcn, gat, graph-sage, gin)
        hidden_dim: 隐藏层维度
        dropout: Dropout 概率
        num_layers: 图卷积层数
        compile: 是否使用 ``torch.compile``。
            ``None`` 表示自动检测（Windows 上禁用）
        kwargs: 模型专属参数（如 GAT 的 heads / attn_dropout），
            会在实例化时展开传入模型构造函数
    """

    name: str = "gcn"
    hidden_dim: int = 16
    dropout: float = 0.5
    num_layers: int = 2
    compile: bool | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class TrainingConfig:
    """训练超参数

    Attributes:
        epochs: 最大训练轮数
        lr: 初始学习率
        weight_decay: L2 正则化系数
        patience: 早停耐心值
        seed: 随机种子，用于可复现性
        use_scheduler: 是否使用余弦退火学习率调度
    """

    epochs: int = 100
    lr: float = 0.01
    weight_decay: float = 5e-4
    patience: int = 10
    seed: int = 42
    use_scheduler: bool = False


@dataclass(slots=True, frozen=True)
class ExperimentConfig:
    """实验目录与检查点设置

    Attributes:
        save_dir: 实验运行的父目录
        resume_from: 用于恢复训练的检查点文件路径，``None`` 表示从头开始
        seeds: 随机种子列表。长度为 1 时正常训练，
            长度 > 1 时运行多 seed 评估并输出均值与标准差
    """

    save_dir: str = "experiments"
    resume_from: str | None = None
    seeds: list[int] = field(default_factory=lambda: [42])


@dataclass(slots=True, frozen=True)
class Config:
    """顶层配置，组合所有子配置

    Args:
        task: 任务类型，决定训练 / 评估策略
        dataset: 数据集配置
        model: 模型配置
        training: 训练超参数
        experiment: 实验 / 检查点设置
    """

    task: TaskType = TaskType.NODE_CLASSIFICATION
    dataset: DatasetConfig = DatasetConfig()
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    experiment: ExperimentConfig = ExperimentConfig()

    def with_seed(self, seed: int) -> Config:
        """返回仅替换随机种子的新 ``Config``

        Args:
            seed: 新的随机种子

        Returns:
            新 ``Config`` 实例（其余字段不变）
        """
        return replace(self, training=replace(self.training, seed=seed))

    def resolve_compile(self) -> bool:
        """根据平台解析 ``compile`` 标志

        除非平台为 Windows（``torch.compile`` 支持有限）或用户显式设置，否则返回 ``True``
        """
        if self.model.compile is not None:
            return self.model.compile
        return not sys.platform.startswith("win")

    def to_dict(self) -> dict[str, Any]:
        """序列化为扁平字典

        ``kwargs`` 中的键会被展开到 model 层级，
        使 JSON / YAML 输出直观可读且可被 ``from_dict`` 反序列化

        Returns:
            可 JSON 序列化的字典
        """
        raw = asdict(self)
        raw["task"] = self.task.value
        model = raw["model"]
        model_kwargs = model.pop("kwargs")
        model.update(model_kwargs)
        return raw

    def to_json(self, path: str | Path) -> None:
        """将配置写入 JSON 文件

        Args:
            path: 目标文件路径
        """
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> Config:
        """从（可能嵌套的）字典创建 ``Config``

        字典中不在 ``ModelConfig`` 已知字段列表中的键
        会自动归入 ``kwargs``，使模型专属参数也能正确传递

        Args:
            data: 键与配置字段匹配的字典

        Returns:
            填充后的 ``Config`` 实例
        """
        _KNOWN_MODEL_KEYS = {"name", "hidden_dim", "dropout", "num_layers", "compile", "kwargs"}

        model_data = dict(data.get("model", {}))
        explicit_kwargs = model_data.pop("kwargs", None) or {}
        clean_model_data: dict[str, Any] = {}
        extra_kwargs: dict[str, Any] = {}
        for k, v in model_data.items():
            if k in _KNOWN_MODEL_KEYS:
                clean_model_data[k] = v
            else:
                extra_kwargs[k] = v
        merged_kwargs = {**extra_kwargs, **explicit_kwargs}

        # YAML 中 compile: auto → Python None（自动检测）
        if clean_model_data.get("compile") == "auto":
            clean_model_data["compile"] = None

        return Config(
            task=TaskType(data.get("task", "node-classification")),
            dataset=DatasetConfig(**data.get("dataset", {})),
            model=ModelConfig(**clean_model_data, kwargs=merged_kwargs),
            training=TrainingConfig(**data.get("training", {})),
            experiment=ExperimentConfig(**data.get("experiment", {})),
        )

    @staticmethod
    def from_json(path: str | Path) -> Config:
        """从 JSON 文件加载配置

        Args:
            path: 源文件路径

        Returns:
            填充后的 ``Config`` 实例
        """
        with open(path) as f:
            data = json.load(f)
        return Config.from_dict(data)

    @staticmethod
    def from_yaml(path: str | Path) -> Config:
        """从 YAML 文件加载配置

        Args:
            path: YAML 文件路径

        Returns:
            填充后的 ``Config`` 实例
        """
        with open(path) as f:
            data = yaml.safe_load(f)
        return Config.from_dict(data)

    @staticmethod
    def from_cli(
        yaml_path: str | Path | None,
        *,
        dataset: str | None = None,
        model: str | None = None,
        epochs: int | None = None,
        lr: float | None = None,
        hidden_dim: int | None = None,
        dropout: float | None = None,
        weight_decay: float | None = None,
        patience: int | None = None,
        seed: int | None = None,
        seeds: list[int] | None = None,
        resume: str | None = None,
        no_compile: bool = False,
    ) -> Config:
        """合并 YAML 配置与显式 CLI 参数

        CLI 参数优先级高于 YAML 配置；YAML 优先级高于默认值

        Args:
            yaml_path: YAML 配置文件路径。
                ``None`` 时仅使用默认值和 CLI 覆盖
            dataset: 数据集名称
            model: 模型名称
            epochs: 训练轮数
            lr: 学习率
            hidden_dim: 隐藏层维度
            dropout: Dropout 概率
            weight_decay: L2 正则化系数
            patience: 早停耐心值
            seed: 单次种子（seeds 未提供时生效）
            seeds: 多 seed 评估的种子列表
            resume: 检查点恢复路径
            no_compile: 禁用 ``torch.compile``

        Returns:
            合并后的 ``Config`` 实例
        """
        if yaml_path is not None:
            base = Config.from_yaml(yaml_path)
        else:
            base = Config()

        base_dict = base.to_dict()

        if dataset is not None:
            base_dict["dataset"]["name"] = dataset
        if model is not None:
            base_dict["model"]["name"] = model
        if epochs is not None:
            base_dict["training"]["epochs"] = epochs
        if lr is not None:
            base_dict["training"]["lr"] = lr
        if hidden_dim is not None:
            base_dict["model"]["hidden_dim"] = hidden_dim
        if dropout is not None:
            base_dict["model"]["dropout"] = dropout
        if weight_decay is not None:
            base_dict["training"]["weight_decay"] = weight_decay
        if patience is not None:
            base_dict["training"]["patience"] = patience
        if seeds is not None:
            base_dict["experiment"]["seeds"] = seeds
            single_seed = seeds[0]
        elif seed is not None:
            single_seed = seed
        else:
            single_seed = base_dict["experiment"]["seeds"][0]
        base_dict["training"]["seed"] = single_seed
        if resume is not None:
            base_dict["experiment"]["resume_from"] = resume
        if no_compile:
            base_dict["model"]["compile"] = False

        return Config.from_dict(base_dict)
