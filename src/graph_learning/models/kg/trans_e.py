"""TransE 模型

Translating Embeddings for Modeling Multi-relational Data (Bordes et al., NeurIPS 2013)

将关系建模为头实体到尾实体在向量空间中的平移变换。
"""

from __future__ import annotations

from typing import override

import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_learning.models.kg.base_kge import BaseKGE


class TransE(BaseKGE):
    """TransE: 平移距离模型

    得分函数: :math:`-||h + r - t||_p`

    其中 :math:`p` 通常为 1 (L1) 或 2 (L2)。
    """

    @override
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 100,
        gamma: float = 12.0,
        p_norm: int = 1,
    ) -> None:
        self.p_norm = p_norm
        super().__init__(num_entities, num_relations, embedding_dim, gamma=gamma)

    @override
    def reset_parameters(self) -> None:
        """TransE 使用均匀初始化并做归一化"""
        bound = 6.0 / (self.embedding_dim ** 0.5)
        nn.init.uniform_(self.entity_embedding.weight, -bound, bound)
        F.normalize(
            self.entity_embedding.weight.data, p=2, dim=-1,
            out=self.entity_embedding.weight.data,
        )
        nn.init.uniform_(self.relation_embedding.weight, -bound, bound)
        F.normalize(
            self.relation_embedding.weight.data, p=2, dim=-1,
            out=self.relation_embedding.weight.data,
        )

    @override
    def score(
        self,
        head_embedding: torch.Tensor,
        relation_embedding: torch.Tensor,
        tail_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """得分 = -||h + r - t||_p"""
        score = torch.norm(
            head_embedding + relation_embedding - tail_embedding,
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
        """约束嵌入范数为 1"""
        h = self.entity_embedding(head)
        r = self.relation_embedding(relation)
        t = self.entity_embedding(tail)
        return self._embedding_regularize(
            h, r, t, p=2,
        )
