"""ComplEx 模型

Complex Embeddings for Simple Link Prediction (Trouillon et al., ICML 2016)

将 DistMult 推广到复数空间，天然支持非对称关系建模。
"""

from __future__ import annotations

from typing import override

import torch

from graph_learning.models.kg.base_kge import BaseKGE


class ComplEx(BaseKGE):
    """ComplEx: 复数嵌入模型

    得分函数: :math:`\\operatorname{Re}(\\langle h, r, \\overline{t} \\rangle)`

    即 :math:`\\operatorname{Re}(\\sum_i h_i \\cdot r_i \\cdot \\overline{t}_i)`。

    嵌入维度为实部的两倍：前半部分为实部，后半部分为虚部。
    复数乘法展开后等价于四项实数运算。
    """

    @override
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 100,
        gamma: float = 12.0,
    ) -> None:
        # ComplEx 内部使用 2*embedding_dim 存储实部+虚部
        super().__init__(num_entities, num_relations, embedding_dim * 2, gamma=gamma)

    @property
    def real_dim(self) -> int:
        """实部/虚部各占一半"""
        return self.embedding_dim // 2

    @override
    def score(
        self,
        head_embedding: torch.Tensor,
        relation_embedding: torch.Tensor,
        tail_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """复数乘法: Re(h * r * conj(t))

        设 h = h_re + i·h_im,  r = r_re + i·r_im,  t = t_re + i·t_im

        则 h * r * conj(t) 的实部为:
          (h_re * r_re - h_im * r_im) * t_re + (h_re * r_im + h_im * r_re) * t_im
        """
        d = self.real_dim
        h_re, h_im = head_embedding[:, :d], head_embedding[:, d:]
        r_re, r_im = relation_embedding[:, :d], relation_embedding[:, d:]
        t_re, t_im = tail_embedding[:, :d], tail_embedding[:, d:]

        # Re(h * r * conj(t))
        # = Re((h_re + i·h_im)(r_re + i·r_im)(t_re - i·t_im))
        # = (h_re·r_re - h_im·r_im)·t_re + (h_re·r_im + h_im·r_re)·t_im
        return torch.sum(
            (h_re * r_re - h_im * r_im) * t_re
            + (h_re * r_im + h_im * r_re) * t_im,
            dim=-1,
        )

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
