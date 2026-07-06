"""QuatE 模型

Quaternion Knowledge Graph Embeddings (Zhang et al., NeurIPS 2019)

将实体和关系嵌入到四元数空间，利用 Hamilton 积做关系变换。
"""

from __future__ import annotations

from typing import override

import torch

from graph_learning.models.kg.base_kge import BaseKGE


class QuatE(BaseKGE):
    """QuatE: 四元数嵌入模型

    得分函数: :math:`h \\otimes r^\\triangleleft \\cdot t`

    其中 :math:`\\otimes` 为 Hamilton 积，
    :math:`r^\\triangleleft` 为归一化后的关系四元数，
    :math:`\\cdot` 为四元数内积。

    每个嵌入的最后一维被均分为 4 段：
    :math:`q = a + bi + cj + dk`，
    分别对应四个超复分量。
    """

    @override
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 100,
        gamma: float = 12.0,
    ) -> None:
        # embedding_dim 需为 4 的倍数
        if embedding_dim % 4 != 0:
            raise ValueError("QuatE 要求 embedding_dim 为 4 的倍数")
        super().__init__(num_entities, num_relations, embedding_dim, gamma=gamma)

    @property
    def quat_dim(self) -> int:
        """每个四元数分量的维度"""
        return self.embedding_dim // 4

    @staticmethod
    def _hamilton_product(
        q1: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        q2: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hamilton 积

        设 :math:`q_1 = a_1 + b_1 i + c_1 j + d_1 k`,
        :math:`q_2 = a_2 + b_2 i + c_2 j + d_2 k`

        则 :math:`q_1 \\otimes q_2` 的四个分量为:

        .. math::
            a &= a_1 a_2 - b_1 b_2 - c_1 c_2 - d_1 d_2 \\\\
            b &= a_1 b_2 + b_1 a_2 + c_1 d_2 - d_1 c_2 \\\\
            c &= a_1 c_2 - b_1 d_2 + c_1 a_2 + d_1 b_2 \\\\
            d &= a_1 d_2 + b_1 c_2 - c_1 b_2 + d_1 a_2
        """
        a1, b1, c1, d1 = q1
        a2, b2, c2, d2 = q2

        a = a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2
        b = a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2
        c = a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2
        d = a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2

        return a, b, c, d

    def _split_quat(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """将 (batch, dim) 拆分为 4 个四元数分量"""
        d = self.quat_dim
        return x[:, :d], x[:, d:2*d], x[:, 2*d:3*d], x[:, 3*d:]

    @staticmethod
    def _quat_inner_product(
        q1: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        q2: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """四元数内积: Σ(a1·a2 + b1·b2 + c1·c2 + d1·d2)"""
        raw = q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3]
        return raw.sum(dim=-1)

    @staticmethod
    def _normalize_quat(
        q: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """将关系四元数归一化为单位四元数（纯旋转，无缩放）"""
        a, b, c, d = q
        norm = torch.sqrt(a**2 + b**2 + c**2 + d**2 + 1e-12)
        return a / norm, b / norm, c / norm, d / norm

    @override
    def score(
        self,
        head_embedding: torch.Tensor,
        relation_embedding: torch.Tensor,
        tail_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """s(h,r,t) = h ⊗ r^◁ · t"""
        h_q = self._split_quat(head_embedding)
        r_q = self._split_quat(relation_embedding)
        t_q = self._split_quat(tail_embedding)

        # 归一化关系四元数
        r_q_norm = self._normalize_quat(r_q)

        # Hamilton 积: h ⊗ r
        h_rot = self._hamilton_product(h_q, r_q_norm)

        # 四元数内积: (h⊗r) · t
        return self._quat_inner_product(h_rot, t_q)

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
        return self._embedding_regularize(h, r, t, p=2)
