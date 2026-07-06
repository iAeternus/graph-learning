"""知识图谱嵌入 (KGE) 模型包

提供 TransE、TransH、TransR、DistMult、ComplEx、RotatE、PairRE、ConvE、QuatE
等经典 KGE 模型的 PyTorch 实现。

所有模型均继承自 ``BaseKGE``。可通过 ``KGE_MODELS`` 字典按名称检索，
或直接从对应模块导入类。

.. code-block:: python

    from graph_learning.models.kg import KGE_MODELS
    from graph_learning.models.kg.trans_e import TransE

    model = TransE(num_entities=1000, num_relations=50, embedding_dim=128)
    # 或者
    model = KGE_MODELS["trans-e"](num_entities=1000, num_relations=50, embedding_dim=128)

.. note::

    KGE 模型**未注册到** ``ModelRegistry``，
    因此无法通过 ``--model`` CLI 参数或配置文件的 ``model.name`` 字段使用。
    KG 训练管线尚在规划中，届时会恢复注册。
"""

import importlib
import pkgutil

from graph_learning.models.kg.base_kge import BaseKGE

# 自动发现并导入所有 KGE 模型模块，确保类定义在包被导入时可用
for _finder, _name, _ispkg in pkgutil.iter_modules(__path__):
    if _name not in ("__init__", "base_kge"):
        importlib.import_module(f"graph_learning.models.kg.{_name}")

# ---------------------------------------------------------------------------
# 显式导入，用于构建 KGE_MODELS 字典
# ---------------------------------------------------------------------------
from graph_learning.models.kg.compl_ex import ComplEx  # noqa: E402
from graph_learning.models.kg.conv_e import ConvE  # noqa: E402
from graph_learning.models.kg.dist_mult import DistMult  # noqa: E402
from graph_learning.models.kg.pair_re import PairRE  # noqa: E402
from graph_learning.models.kg.quat_e import QuatE  # noqa: E402
from graph_learning.models.kg.rotat_e import RotatE  # noqa: E402
from graph_learning.models.kg.trans_e import TransE  # noqa: E402
from graph_learning.models.kg.trans_h import TransH  # noqa: E402
from graph_learning.models.kg.trans_r import TransR  # noqa: E402

KGE_MODELS: dict[str, type[BaseKGE]] = {
    "trans-e": TransE,
    "trans-h": TransH,
    "trans-r": TransR,
    "dist-mult": DistMult,
    "compl-ex": ComplEx,
    "rotat-e": RotatE,
    "pair-re": PairRE,
    "conv-e": ConvE,
    "quat-e": QuatE,
}

__all__ = [
    "BaseKGE",
    "KGE_MODELS",
    "TransE",
    "TransH",
    "TransR",
    "DistMult",
    "ComplEx",
    "RotatE",
    "PairRE",
    "ConvE",
    "QuatE",
]
