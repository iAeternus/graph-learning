"""RotatE 模型

RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space
(Sun et al., ICLR 2019)

将关系建模为复数空间中的旋转变换。
"""

from __future__ import annotations

import math
from typing import override

import torch
import torch.nn as nn

from graph_learning.models.kg.base_kge import BaseKGE


class RotatE(BaseKGE):
    """RotatE: 复数旋转模型

    得分函数: :math:`-||h \\circ r - t||_2`

    其中 :math:`\\circ` 为 Hadamard 积，
    :math:`r` 的每个分量 :math:`|r_i| = 1`（纯旋转，无缩放）。

    关系嵌入的每个分量 :math:`r_i = e^{i\\theta_i} = \\cos\\theta_i + i\\sin\\theta_i`。
    """

    @override
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 100,
        gamma: float = 12.0,
        epsilon: float = 2.0,
    ) -> None:
        # 实体嵌入: 2*dim (实部+虚部)
        # 关系嵌入: dim (仅存储相位角 θ，forward 时转换为 cosθ+i·sinθ)
        super().__init__(
            num_entities, num_relations, embedding_dim * 2,
            gamma=gamma, epsilon=epsilon,
        )

    @property
    def real_dim(self) -> int:
        return self.embedding_dim // 2

    @override
    def _build_relation_embedding(self) -> nn.Module:
        """关系仅存储相位角 θ ∈ [0, 2π)"""
        return self._make_embedding(self.num_relations, self.real_dim)

    @override
    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        # 相位初始化为 [0, 2π) 均匀分布
        nn.init.uniform_(self.relation_embedding.weight, 0, 2 * math.pi)

    @override
    def score(
        self,
        head_embedding: torch.Tensor,
        relation_embedding: torch.Tensor,
        tail_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """s(h,r,t) = gamma - ||h ∘ r - t||"""
        d = self.real_dim
        h_re, h_im = head_embedding[:, :d], head_embedding[:, d:]
        t_re, t_im = tail_embedding[:, :d], tail_embedding[:, d:]

        # 关系: r = cos(θ) + i·sin(θ)
        r_re = torch.cos(relation_embedding)
        r_im = torch.sin(relation_embedding)

        # 复数乘法 h ∘ r:
        # (h_re + i·h_im)(r_re + i·r_im) = (h_re·r_re - h_im·r_im) + i(h_re·r_im + h_im·r_re)
        h_rot_re = h_re * r_re - h_im * r_im
        h_rot_im = h_re * r_im + h_im * r_re

        # ||h ∘ r - t|| = sqrt((h_rot_re - t_re)² + (h_rot_im - t_im)²)
        re_diff = h_rot_re - t_re
        im_diff = h_rot_im - t_im
        distance = torch.sqrt(re_diff ** 2 + im_diff ** 2 + self.epsilon).sum(dim=-1)

        return self.gamma - distance

    @override
    def regularize(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        h = self.entity_embedding(head)
        t = self.entity_embedding(tail)
        return self._embedding_regularize(h, t, p=2)
