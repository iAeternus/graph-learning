from __future__ import annotations

from abc import ABC, abstractmethod
from typing import override

import torch
import torch.nn as nn

from graph_learning.models.base import BaseModel


class BaseKGE(BaseModel, ABC):
    """知识图谱嵌入模型基类

    所有 KGE 模型共享：

    1. Entity Embedding
    2. Relation Embedding
    3. Embedding Lookup
    4. Triple Score
    5. Embedding Regularization

    子类仅需实现对应的 Embedding 类型和 ``score()``
    """

    @override
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int,
        gamma: float = 12.0,
        epsilon: float = 2.0,
    ) -> None:
        super().__init__()

        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.gamma = gamma
        self.epsilon = epsilon

        self.entity_embedding = self._build_entity_embedding()
        self.relation_embedding = self._build_relation_embedding()

        self.reset_parameters()

    @staticmethod
    def _make_embedding(
        num_embeddings: int,
        embedding_dim: int,
    ) -> nn.Embedding:
        """创建普通实值 Embedding"""
        return nn.Embedding(num_embeddings, embedding_dim)

    def _build_entity_embedding(self) -> nn.Module:
        """构建实体嵌入

        默认使用普通 Embedding，
        ComplEx、RotatE、QuatE 等模型可覆盖。
        """
        return self._make_embedding(self.num_entities, self.embedding_dim)

    def _build_relation_embedding(self) -> nn.Module:
        """构建关系嵌入"""
        return self._make_embedding(self.num_relations, self.embedding_dim)

    @override
    def reset_parameters(self) -> None:
        """初始化 Embedding

        对实体和关系的 Embedding 执行 Xavier 均匀初始化。
        平移模型（TransE / TransH / TransR）可覆盖以使用 Uniform 初始化。
        """
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)

    @override
    def forward(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        """计算三元组得分

        Args:
            head: shape=(batch_size,) 头实体索引
            relation: shape=(batch_size,) 关系索引
            tail: shape=(batch_size,) 尾实体索引

        Returns:
            shape=(batch_size,) 分数越大表示三元组越可信
        """
        h = self.entity_embedding(head)
        r = self.relation_embedding(relation)
        t = self.entity_embedding(tail)

        return self.score(h, r, t)

    @abstractmethod
    def score(
        self,
        head_embedding: torch.Tensor,
        relation_embedding: torch.Tensor,
        tail_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """计算三元组得分

        Args:
            head_embedding: shape=(batch_size, dim) 头实体向量
            relation_embedding: shape=(batch_size, dim) 关系向量
            tail_embedding: shape=(batch_size, dim) 尾实体向量

        Returns:
            shape=(batch_size,) 分数越大表示三元组越可信
        """

    def regularize(
        self,
        head: torch.Tensor,
        relation: torch.Tensor,
        tail: torch.Tensor,
    ) -> torch.Tensor:
        """对 Embedding 做 L2 或 L3 正则化

        许多平移模型（TransE / TransH / TransR）会在训练时
        对实体和关系嵌入做约束。默认返回零张量，
        子类可按需覆盖。

        Args:
            head: shape=(batch_size,) 头实体索引
            relation: shape=(batch_size,) 关系索引
            tail: shape=(batch_size,) 尾实体索引

        Returns:
            shape=() 标量正则化项
        """
        return torch.tensor(0.0, device=self.device)

    def _embedding_regularize(
        self,
        *embeddings: torch.Tensor,
        p: int = 2,
    ) -> torch.Tensor:
        """计算 Embedding 的 Lp 范数约束

        对每个 embedding 张量计算 ``||x||_p^p`` 后求和。
        通常与 ``embedding.weight`` 结合使用，使嵌入
        在训练中保持范数约束。

        Args:
            *embeddings: 待正则化的 Embedding 权重
            p: 范数的阶数 (2 或 3)

        Returns:
            shape=() 标量正则化项
        """
        reg = torch.tensor(0.0, device=self.device)
        for emb in embeddings:
            reg = reg + emb.norm(p=p).pow(p)
        return reg

    def get_entity_embedding(self, idx: torch.Tensor) -> torch.Tensor:
        """按索引取实体嵌入

        Args:
            idx: shape=(N,) 实体索引

        Returns:
            shape=(N, dim) 实体嵌入
        """
        return self.entity_embedding(idx)

    def get_relation_embedding(self, idx: torch.Tensor) -> torch.Tensor:
        """按索引取关系嵌入

        Args:
            idx: shape=(N,) 关系索引

        Returns:
            shape=(N, dim) 关系嵌入
        """
        return self.relation_embedding(idx)

    @override
    def extra_repr(self) -> str:
        return (
            f"num_entities={self.num_entities}, "
            f"num_relations={self.num_relations}, "
            f"embedding_dim={self.embedding_dim}"
        )
