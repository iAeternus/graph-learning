"""TransH 模型

Knowledge Graph Embedding by Translating on Hyperplanes (Wang et al., AAAI 2014)

将实体投影到关系对应的超平面上再做平移。
"""

from __future__ import annotations

from typing import override

import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_learning.models.kg.base_kge import BaseKGE


class TransH(BaseKGE):
    """TransH: 超平面平移模型

    得分函数: :math:`-||h_\\perp + r - t_\\perp||_2`

    其中 :math:`h_\\perp = h - w_r^T h w_r` 为实体在关系超平面上的投影。
    """

    @override
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 100,
        gamma: float = 12.0,
        p_norm: int = 1,
        C: float = 1.0,
    ) -> None:
        self.p_norm = p_norm
        self.C = C
        super().__init__(num_entities, num_relations, embedding_dim, gamma=gamma)

    @override
    def _build_relation_embedding(self) -> nn.Module:
        """TransH 需要两组关系参数：平移向量 r 和超平面法向量 w_r"""
        return nn.ModuleDict({
            "r": self._make_embedding(self.num_relations, self.embedding_dim),
            "w": self._make_embedding(self.num_relations, self.embedding_dim),
        })

    @override
    def reset_parameters(self) -> None:
        bound = 6.0 / (self.embedding_dim ** 0.5)
        nn.init.uniform_(self.entity_embedding.weight, -bound, bound)
        nn.init.uniform_(self.relation_embedding["r"].weight, -bound, bound)
        nn.init.uniform_(self.relation_embedding["w"].weight, -bound, bound)
        # 归一化实体和法向量
        F.normalize(
            self.entity_embedding.weight.data, p=2, dim=-1,
            out=self.entity_embedding.weight.data,
        )

    @staticmethod
    def _project(
        embedding: torch.Tensor,
        normal: torch.Tensor,
    ) -> torch.Tensor:
        """将 embedding 投影到以 normal 为法向量的超平面上

        :math:`e_\\perp = e - w_r^T e w_r`
        """
        # (batch, dim) -> (batch, 1)
        dot = torch.sum(embedding * normal, dim=-1, keepdim=True)
        return embedding - dot * normal

    @override
    def forward(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        """TransH 需要分别取出 r 和法向量 w_r"""
        h = self.entity_embedding(head)
        t = self.entity_embedding(tail)
        r = self.relation_embedding["r"](relation)
        w = self.relation_embedding["w"](relation)
        return self.score(h, {"r": r, "w": w}, t)

    @override
    def score(
        self,
        head_embedding: torch.Tensor,
        relation_embedding: dict[str, torch.Tensor],
        tail_embedding: torch.Tensor,
    ) -> torch.Tensor:
        r = relation_embedding["r"]
        w = relation_embedding["w"]

        # 归一化法向量
        w = F.normalize(w, p=2, dim=-1)

        h_proj = self._project(head_embedding, w)
        t_proj = self._project(tail_embedding, w)

        score = torch.norm(h_proj + r - t_proj, p=self.p_norm, dim=-1)
        return self.gamma - score

    @override
    def regularize(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        r = self.relation_embedding["r"](relation)
        w = self.relation_embedding["w"](relation)
        w = F.normalize(w, p=2, dim=-1)
        h = self.entity_embedding(head)
        t = self.entity_embedding(tail)

        # 嵌入 L2 约束
        entity_reg = self._embedding_regularize(h, t, p=2)
        rel_reg = self._embedding_regularize(r, p=2)
        # 正交约束: (w^T h)² + (w^T t)² 尽量小
        ortho_h = torch.sum(w * h, dim=-1).pow(2).mean()
        ortho_t = torch.sum(w * t, dim=-1).pow(2).mean()
        # 确保法向量为单位向量
        w_norm_reg = (torch.norm(w, p=2, dim=-1) - 1).pow(2).mean()

        return (
            entity_reg * 0.01 + rel_reg * 0.01
            + (ortho_h + ortho_t) * 0.01 + w_norm_reg * self.C
        )
