"""评估指标"""

from __future__ import annotations

import torch
import math


def accuracy(output: torch.Tensor, target: torch.Tensor) -> float:
    """计算分类准确率

    Args:
        output: 模型 logits，形状 ``(N, C)``
        target: 真实标签，形状 ``(N,)``

    Returns:
        [0, 1] 范围内的准确率
    """
    pred = output.argmax(dim=1)
    correct = (pred == target).sum().item()
    return correct / target.size(0)


def recall_at_k(scores: torch.Tensor, ground_truth: list[set[int]], k: int) -> float:
    """计算平均 Recall@K

    对每个样本取 top-K 预测，计算其与真实标签集合的召回率，再对所有样本取平均。
    跳过 ground_truth 为空的样本

    Args:
        scores: 模型预测分数，形状 ``(N, num_items)``
        ground_truth: 每个样本的真实相关项集合列表
        k: 取前 K 个预测

    Returns:
        [0, 1] 范围内的平均召回率
    """
    topk = scores.topk(k, dim=1).indices

    recalls: list[float] = []

    for pred_items, true_items in zip(topk.tolist(), ground_truth):
        if not true_items:
            continue

        hit = len(set(pred_items) & true_items)
        recalls.append(hit / len(true_items))

    return sum(recalls) / len(recalls) if recalls else 0.0


def ndcg_at_k(scores: torch.Tensor, ground_truth: list[set[int]], k: int) -> float:
    """计算平均 NDCG@K（归一化折损累计增益）

    对每个样本取 top-K 预测，计算 DCG 并与理想 DCG（IDCG）归一化，再对所有样本取平均。
    跳过 ground_truth 为空的样本

    Args:
        scores: 模型预测分数，形状 ``(N, num_items)``
        ground_truth: 每个样本的真实相关项集合列表
        k: 取前 K 个预测

    Returns:
        [0, 1] 范围内的平均 NDCG
    """
    topk = scores.topk(k, dim=1).indices

    ndcgs: list[float] = []

    for pred_items, true_items in zip(topk.tolist(), ground_truth):
        if not true_items:
            continue

        dcg = 0.0
        for rank, item in enumerate(pred_items):
            if item in true_items:
                dcg += 1.0 / math.log2(rank + 2)

        ideal_hits = min(len(true_items), k)
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))

        ndcgs.append(dcg / idcg)

    return sum(ndcgs) / len(ndcgs) if ndcgs else 0.0
