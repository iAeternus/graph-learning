"""ConvE 模型

Convolutional 2D Knowledge Graph Embeddings (Dettmers et al., AAAI 2018)

用 2D 卷积学习实体与关系的交互特征。
"""

from __future__ import annotations

from typing import override

import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_learning.models.kg.base_kge import BaseKGE


class ConvE(BaseKGE):
    """ConvE: 二维卷积模型

    得分函数:

    1. 将头实体 h 和关系 r 重塑为 2D，堆叠为双通道，做 2D 卷积
    2. 展平后通过全连接层投影
    3. 与尾实体 t 做内积

    :math:`s(h,r,t) = f(\\operatorname{vec}(f([\\bar{h}; \\bar{r}] * \\omega)) W) t`
    """

    @override
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 200,
        gamma: float = 12.0,
        conv_out_channels: int = 32,
        kernel_size: int = 3,
        dropout: float = 0.2,
        hidden_dropout: float = 0.3,
        feature_map_dropout: float = 0.2,
        input_dropout: float = 0.2,
        use_bias: bool = True,
    ) -> None:
        self.conv_out_channels = conv_out_channels
        self.kernel_size = kernel_size
        self.dropout_rate = dropout
        self.hidden_dropout_rate = hidden_dropout
        self.feature_map_dropout_rate = feature_map_dropout
        self.input_dropout_rate = input_dropout
        self.use_bias = use_bias

        # ConvE 将 head+relation 嵌入拼接后 reshape 为 2D (2 通道)
        self.embedding_width = 10
        self.embedding_height = embedding_dim // self.embedding_width
        if self.embedding_height * self.embedding_width != embedding_dim:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) 必须能被 embedding_width "
                f"({self.embedding_width}) 整除"
            )
        # 因为头实体和关系各占一半，最终 2D 输入为 (1, 2*height, width)
        # 实际实现中取实体维度的一半用于头实体编码，关系维度一半用于关系编码
        self.internal_dim = embedding_dim

        super().__init__(num_entities, num_relations, embedding_dim, gamma=gamma)

        self._conv_layer = self._build_conv_layers()
        self._fc = self._build_fc()

    def _build_conv_layers(self) -> nn.Module:
        """构建 2D 卷积层 + BatchNorm"""
        return nn.Sequential(
            nn.BatchNorm2d(1),
            nn.Dropout(self.input_dropout_rate),
            nn.Conv2d(1, self.conv_out_channels, (self.kernel_size, self.kernel_size),
                       bias=self.use_bias),
            nn.BatchNorm2d(self.conv_out_channels),
            nn.Dropout(self.feature_map_dropout_rate),
            nn.ReLU(),
        )

    def _build_fc(self) -> nn.Module:
        """全连接投影层"""
        # 计算卷积输出尺寸
        h_out = 2 * self.embedding_height - self.kernel_size + 1
        w_out = self.embedding_width - self.kernel_size + 1
        fc_in = self.conv_out_channels * h_out * w_out
        return nn.Linear(fc_in, self.internal_dim)

    @override
    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)
        # Conv2d / Linear 在 Module 构建时已自动初始化；
        # reset_parameters() 可能在 __init__ 中（此时 _conv_layer 尚未创建）
        # 或由用户显式调用（此时已存在），用 hasattr 兼容两种场景
        if hasattr(self, "_conv_layer"):
            for m in self._conv_layer:
                if hasattr(m, "reset_parameters"):
                    m.reset_parameters()
        if hasattr(self, "_fc"):
            self._fc.reset_parameters()

    @override
    def score(
        self,
        head_embedding: torch.Tensor,
        relation_embedding: torch.Tensor,
        tail_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """ConvE 得分计算

        1. 将 h 和 r 拼接、reshape 为 2D 双通道
        2. 2D 卷积 + FC
        3. 与尾实体内积
        """
        batch_size = head_embedding.size(0)

        # 拼接 & reshape: (batch, 2*dim) -> (batch, 1, 2*h, w)
        stacked = torch.cat([head_embedding, relation_embedding], dim=-1)
        stacked = stacked.view(
            batch_size, 1, 2 * self.embedding_height, self.embedding_width
        )

        # 卷积
        x = self._conv_layer(stacked)

        # FC 投影
        x = x.view(batch_size, -1)
        x = self._fc(x)
        x = F.dropout(x, p=self.hidden_dropout_rate, training=self.training)
        x = F.relu(x)

        # 内积得分
        x = torch.sum(x * tail_embedding, dim=-1)

        return x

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
        return self._embedding_regularize(h, r, t, p=2) * 0.01
