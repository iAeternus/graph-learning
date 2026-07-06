"""TransR 模型

Learning Entity and Relation Embeddings for Knowledge Graph Completion (Lin et al., AAAI 2015)

将实体通过关系投影矩阵映射到关系空间后再做平移。
"""

from __future__ import annotations

from typing import override

import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_learning.models.kg.base_kge import BaseKGE


class TransR(BaseKGE):
    """TransR: 关系空间平移模型

    得分函数: :math:`-||M_r h + r - M_r t||_2`

    实体在实体空间 :math:`\\mathbb{R}^k`，
    通过投影矩阵 :math:`M_r \\in \\mathbb{R}^{d \\times k}` 映射到关系空间
    :math:`\\mathbb{R}^d` 后做平移。
    """

    @override
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 100,
        relation_dim: int = 100,
        gamma: float = 12.0,
        p_norm: int = 1,
        C: float = 1.0,
    ) -> None:
        self.relation_dim = relation_dim
        self.p_norm = p_norm
        self.C = C
        super().__init__(num_entities, num_relations, embedding_dim, gamma=gamma)

    @override
    def _build_entity_embedding(self) -> nn.Module:
        """实体嵌入在实体空间 R^k"""
        return self._make_embedding(self.num_entities, self.embedding_dim)

    @override
    def _build_relation_embedding(self) -> nn.Module:
        """TransR 需要关系平移向量 r 和投影矩阵 M_r

        投影矩阵以 (num_relations, relation_dim * embedding_dim) 形状存储，
        forward 时再 reshape。
        """
        return nn.ModuleDict({
            "r": self._make_embedding(self.num_relations, self.relation_dim),
            "M": self._make_embedding(
                self.num_relations,
                self.relation_dim * self.embedding_dim,
            ),
        })

    @override
    def reset_parameters(self) -> None:
        bound = 6.0 / (self.embedding_dim ** 0.5)
        nn.init.uniform_(self.entity_embedding.weight, -bound, bound)
        nn.init.uniform_(self.relation_embedding["r"].weight, -bound, bound)
        nn.init.uniform_(self.relation_embedding["M"].weight, -bound, bound)
        F.normalize(
            self.entity_embedding.weight.data, p=2, dim=-1,
            out=self.entity_embedding.weight.data,
        )
        # 投影矩阵初始化为单位矩阵（每个关系的 M_r 展平为一行）
        with torch.no_grad():
            I_flat = torch.eye(self.relation_dim, self.embedding_dim).flatten()
            self.relation_embedding["M"].weight.data.copy_(
                I_flat.unsqueeze(0).repeat(self.num_relations, 1)
            )

    def _project(
        self,
        embedding: torch.Tensor,
        proj_weight: torch.Tensor,
    ) -> torch.Tensor:
        """将实体 e ∈ R^k 通过 M_r ∈ R^{dxk} 投影到关系空间 R^d

        :math:`e_r = M_r e`
        """
        batch_size = embedding.size(0)
        M = proj_weight.view(batch_size, self.relation_dim, self.embedding_dim)
        return torch.bmm(M, embedding.unsqueeze(-1)).squeeze(-1)

    @override
    def forward(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        """TransR 需要分别取出平移向量 r 和投影矩阵 M_r"""
        h = self.entity_embedding(head)
        t = self.entity_embedding(tail)
        r = self.relation_embedding["r"](relation)
        M = self.relation_embedding["M"](relation)
        return self.score(h, {"r": r, "M": M}, t)

    @override
    def score(
        self,
        head_embedding: torch.Tensor,
        relation_embedding: dict[str, torch.Tensor],
        tail_embedding: torch.Tensor,
    ) -> torch.Tensor:
        r = relation_embedding["r"]
        M = relation_embedding["M"]

        h_proj = self._project(head_embedding, M)
        t_proj = self._project(tail_embedding, M)

        score = torch.norm(h_proj + r - t_proj, p=self.p_norm, dim=-1)
        return self.gamma - score

    @override
    def regularize(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        h = self.entity_embedding(head)
        r = self.relation_embedding["r"](relation)
        t = self.entity_embedding(tail)
        M_weight = self.relation_embedding["M"](relation)

        # 实体嵌入约束为单位向量
        entity_reg = self._embedding_regularize(h, t, p=2)
        # 关系约束
        rel_reg = self._embedding_regularize(r, p=2)
        # 投影矩阵约束
        M_reg = self._embedding_regularize(M_weight, p=2)

        return entity_reg * 0.01 + rel_reg * 0.01 + M_reg * self.C
