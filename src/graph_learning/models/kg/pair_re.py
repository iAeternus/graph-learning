"""PairRE 模型

PairRE: Knowledge Graph Embeddings via Paired Relation Vectors (Chao et al., ACL 2021)

用一对关系向量分别作用于头尾实体，以简洁的形式建模复杂关系模式。
"""

from __future__ import annotations

from typing import override

import torch
import torch.nn as nn

from graph_learning.models.kg.base_kge import BaseKGE


class PairRE(BaseKGE):
    """PairRE: 成对关系向量模型

    得分函数: :math:`-||h \\circ r^H - t \\circ r^T||_2`

    每个关系关联两个向量 :math:`r^H` (head) 和 :math:`r^T` (tail)，
    通过 Hadamard 积分别缩放头尾实体。
    相比 RotatE 更简单但同样能建模对称/反对称/逆关系。
    """

    @override
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 100,
        gamma: float = 12.0,
        p_norm: int = 2,
    ) -> None:
        self.p_norm = p_norm
        super().__init__(num_entities, num_relations, embedding_dim, gamma=gamma)

    @override
    def _build_relation_embedding(self) -> nn.Module:
        """PairRE 需要两个关系向量: r^H 和 r^T"""
        return nn.ModuleDict({
            "rh": self._make_embedding(self.num_relations, self.embedding_dim),
            "rt": self._make_embedding(self.num_relations, self.embedding_dim),
        })

    @override
    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        # 关系初始化为接近 1 的值（恒等变换）
        nn.init.constant_(self.relation_embedding["rh"].weight, 1.0)
        nn.init.constant_(self.relation_embedding["rt"].weight, 1.0)

    @override
    def forward(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        """PairRE 需要分别取出 r^H 和 r^T"""
        h = self.entity_embedding(head)
        t = self.entity_embedding(tail)
        rh = self.relation_embedding["rh"](relation)
        rt = self.relation_embedding["rt"](relation)
        return self.score(h, {"rh": rh, "rt": rt}, t)

    @override
    def score(
        self,
        head_embedding: torch.Tensor,
        relation_embedding: dict[str, torch.Tensor],
        tail_embedding: torch.Tensor,
    ) -> torch.Tensor:
        rh = relation_embedding["rh"]
        rt = relation_embedding["rt"]

        score = torch.norm(
            head_embedding * rh - tail_embedding * rt,
            p=self.p_norm,
            dim=-1,
        )
        return self.gamma - score

    @override
    def regularize(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        h = self.entity_embedding(head)
        rh = self.relation_embedding["rh"](relation)
        rt = self.relation_embedding["rt"](relation)
        t = self.entity_embedding(tail)
        return self._embedding_regularize(h, rh, rt, t, p=2)
