"""DistMult 模型

Embedding Entities and Relations for Learning and Inference in Knowledge Bases
(Yang et al., ICLR 2015)

双线性对角模型，将关系编码为对角矩阵。
"""

from __future__ import annotations

from typing import override

import torch

from graph_learning.models.kg.base_kge import BaseKGE


class DistMult(BaseKGE):
    """DistMult: 双线性对角模型

    得分函数: :math:`\\sum_i h_i \\cdot r_i \\cdot t_i`

    即 :math:`h^T \\operatorname{diag}(r) t`，将关系视为对角矩阵。
    天然对称，无法建模非对称关系。
    """

    @override
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 100,
        gamma: float = 12.0,
    ) -> None:
        super().__init__(num_entities, num_relations, embedding_dim, gamma=gamma)

    @override
    def score(
        self,
        head_embedding: torch.Tensor,
        relation_embedding: torch.Tensor,
        tail_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """s(h,r,t) = Σ h_i * r_i * t_i"""
        return torch.sum(head_embedding * relation_embedding * tail_embedding, dim=-1)

    @override
    def regularize(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        h = self.entity_embedding(head)
        r = self.relation_embedding(relation)
        t = self.entity_embedding(tail)
        return self._embedding_regularize(h, r, t, p=3)
