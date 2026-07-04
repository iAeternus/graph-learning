"""指标工具测试"""

from __future__ import annotations

import math

import pytest
import torch

from graph_learning.utils.metrics import accuracy, ndcg_at_k, recall_at_k


class TestAccuracy:
    """准确率计算测试"""

    def test_perfect_accuracy(self) -> None:
        output = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
        target = torch.tensor([1, 0, 1])
        assert accuracy(output, target) == 1.0

    def test_half_accuracy(self) -> None:
        output = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
        target = torch.tensor([1, 1, 1])
        assert accuracy(output, target) == pytest.approx(2.0 / 3.0)

    def test_zero_accuracy(self) -> None:
        output = torch.tensor([[0.9, 0.1], [0.7, 0.3]])
        target = torch.tensor([1, 1])
        assert accuracy(output, target) == 0.0

    def test_single_element(self) -> None:
        output = torch.tensor([[0.2, 0.8]])
        target = torch.tensor([1])
        assert accuracy(output, target) == 1.0

    def test_batched(self) -> None:
        output = torch.randn(100, 10)
        target = torch.randint(0, 10, (100,))
        acc = accuracy(output, target)
        assert 0.0 <= acc <= 1.0


class TestRecallAtK:
    """Recall@K 计算测试"""

    # ── 正常场景 ──

    def test_perfect_recall(self) -> None:
        """所有 top-K 预测都是真实相关项"""
        scores = torch.tensor([
            [0.9, 0.1, 0.0, 0.0],  # 最高分: 0 (命中)
            [0.0, 0.8, 0.3, 0.0],  # 最高分: 1 (命中)
        ])
        ground_truth = [{0, 2}, {1}]
        # 样本 0: k=2 → [0, 1]，命中 {0}，recall = 1/2 = 0.5
        # 样本 1: k=1 → [1]，命中 {1}，recall = 1/1 = 1.0
        # 平均: (0.5 + 1.0) / 2 = 0.75
        result = recall_at_k(scores, ground_truth, k=2)
        assert result == 0.75

    def test_zero_recall(self) -> None:
        """预测与真实项完全无交集"""
        scores = torch.tensor([
            [0.9, 0.1, 0.0],
            [0.0, 0.9, 0.1],
        ])
        ground_truth = [{2}, {2}]
        # k=1 → top1=[0, 1]，均不命中 {2}，recall = 0
        result = recall_at_k(scores, ground_truth, k=1)
        assert result == 0.0

    def test_partial_recall(self) -> None:
        """部分命中"""
        scores = torch.tensor([
            [0.9, 0.5, 0.1],  # top2: [0, 1]
        ])
        ground_truth = [{0, 2}]
        # k=2 → [0, 1]，命中 {0}，recall = 1/2 = 0.5
        result = recall_at_k(scores, ground_truth, k=2)
        assert result == 0.5

    def test_single_sample(self) -> None:
        scores = torch.tensor([[0.3, 0.7, 0.1]])
        ground_truth = [{1}]
        result = recall_at_k(scores, ground_truth, k=1)
        assert result == 1.0

    # ── 边界情况 ──

    def test_empty_ground_truth_skipped(self) -> None:
        """空 ground_truth 的样本被跳过"""
        scores = torch.tensor([
            [0.9, 0.1, 0.0],
            [0.0, 0.9, 0.1],
        ])
        ground_truth = [set(), {1}]
        # 样本 0: 空，跳过
        # 样本 1: k=1 → [1]，命中 {1}，recall = 1/1 = 1.0
        result = recall_at_k(scores, ground_truth, k=1)
        assert result == 1.0

    def test_all_empty_ground_truth(self) -> None:
        """所有 ground_truth 都为空，返回 0"""
        scores = torch.tensor([[0.9, 0.1]])
        ground_truth = [set()]
        result = recall_at_k(scores, ground_truth, k=1)
        assert result == 0.0

    def test_k_covers_all_items(self) -> None:
        """k 等于可选项目数时返回全部"""
        scores = torch.tensor([[0.9, 0.5], [0.2, 0.8]])
        ground_truth = [{0, 1}, {1}]
        # 样本 0: k=2，top2=[0, 1]，全部命中，recall = 2/2 = 1.0
        # 样本 1: k=2，top2=[1, 0]，命中 {1}，recall = 1/1 = 1.0
        result = recall_at_k(scores, ground_truth, k=2)
        assert result == 1.0

    def test_k_equals_one(self) -> None:
        """k=1 时只取最高分项"""
        scores = torch.tensor([
            [0.1, 0.9, 0.2],  # top1: 1
            [0.9, 0.1, 0.0],  # top1: 0
        ])
        ground_truth = [{0}, {0}]
        # 样本 0: top1=1，不命中 → recall=0
        # 样本 1: top1=0，命中 → recall=1
        result = recall_at_k(scores, ground_truth, k=1)
        assert result == 0.5

    def test_returns_float(self) -> None:
        """返回值类型为 float"""
        scores = torch.randn(10, 20)
        ground_truth = [{i} for i in torch.randint(0, 20, (10,)).tolist()]
        result = recall_at_k(scores, ground_truth, k=5)
        assert isinstance(result, float)
        assert 0.0 <= result <= 1.0


class TestNDCGAtK:
    """NDCG@K 计算测试"""

    # ── 正常场景 ──

    def test_perfect_ndcg(self) -> None:
        """所有真实项排在 top 位置 → NDCG=1"""
        scores = torch.tensor([
            [0.9, 0.1, 0.0],
            [0.0, 0.8, 0.2],
        ])
        ground_truth = [{0}, {1}]
        # 样本 0: top1=[0]=真实集 → dcg=1/log2(2)=1, idcg=1 → ndcg=1
        # 样本 1: top1=[1]=真实集 → dcg=1/log2(2)=1, idcg=1 → ndcg=1
        result = ndcg_at_k(scores, ground_truth, k=1)
        assert result == 1.0

    def test_zero_ndcg(self) -> None:
        """无任何命中"""
        scores = torch.tensor([[0.9, 0.1, 0.0]])
        ground_truth = [{2}]
        result = ndcg_at_k(scores, ground_truth, k=1)
        assert result == 0.0

    def test_position_sensitivity(self) -> None:
        """命中项排位越高，NDCG 也越高"""
        # 场景 A: 命中项排第 1
        scores_a = torch.tensor([[0.9, 0.1, 0.0]])
        # 场景 B: 命中项排第 2
        scores_b = torch.tensor([[0.1, 0.9, 0.0]])
        ground_truth = [{0}]

        ndcg_a = ndcg_at_k(scores_a, ground_truth, k=2)
        ndcg_b = ndcg_at_k(scores_b, ground_truth, k=2)
        # A 的命中项排位更高，NDCG 应更大
        assert ndcg_a > ndcg_b

    def test_dcg_never_exceeds_idcg(self) -> None:
        """DCG ≤ IDCG，因此 NDCG ≤ 1"""
        scores = torch.randn(5, 10)
        ground_truth = [{i % 10, (i + 1) % 10} for i in range(5)]
        result = ndcg_at_k(scores, ground_truth, k=5)
        assert 0.0 <= result <= 1.0

    def test_single_sample(self) -> None:
        scores = torch.tensor([[0.3, 0.7, 0.1]])
        ground_truth = [{2, 1}]
        # k=3 → [1, 0, 2]
        # DCG: rank0=1∈hit → 1/log2(2)=1, rank1=0∉hit, rank2=2∈hit → 1/log2(4)=0.5
        # DCG = 1 + 0.5 = 1.5
        # IDCG: 前2位→ 1/log2(2)+1/log2(3)=1+0.631=1.631
        # NDCG = 1.5/1.631 ≈ 0.9197
        result = ndcg_at_k(scores, ground_truth, k=3)
        assert result == pytest.approx(1.5 / (1 + 1 / math.log2(3)), rel=1e-4)

    # ── 边界情况 ──

    def test_empty_ground_truth_skipped(self) -> None:
        scores = torch.tensor([
            [0.9, 0.1, 0.0],
            [0.0, 0.9, 0.1],
        ])
        ground_truth = [set(), {1}]
        result = ndcg_at_k(scores, ground_truth, k=1)
        # 样本 1 的 top1=[1]=真实集 → ndcg=1
        assert result == 1.0

    def test_all_empty_ground_truth(self) -> None:
        scores = torch.tensor([[0.9, 0.1]])
        ground_truth = [set()]
        result = ndcg_at_k(scores, ground_truth, k=1)
        assert result == 0.0

    def test_k_equals_one(self) -> None:
        scores = torch.tensor([
            [0.1, 0.9],
            [0.9, 0.1],
        ])
        ground_truth = [{0}, {0}]
        result = ndcg_at_k(scores, ground_truth, k=1)
        # 样本 0: top1=1 未命中 → ndcg=0
        # 样本 1: top1=0 命中 → ndcg=1
        assert result == 0.5

    def test_multiple_hits_ranking(self) -> None:
        """多个命中项按排位加权"""
        scores = torch.tensor([[0.9, 0.6, 0.3, 0.0]])
        ground_truth = [{0, 1}]  # 两个真实项
        # k=3 → [0, 1, 2]
        # DCG: rank0 hit → 1/log2(2)=1, rank1 hit → 1/log2(3)=0.631, rank2 miss → 0
        # DCG = 1.631
        # IDCG: 前2位 → 1+0.631 = 1.631
        # NDCG = 1.0
        result = ndcg_at_k(scores, ground_truth, k=3)
        assert result == pytest.approx(1.0, rel=1e-4)

    def test_returns_float(self) -> None:
        scores = torch.randn(10, 20)
        ground_truth = [{i} for i in torch.randint(0, 20, (10,)).tolist()]
        result = ndcg_at_k(scores, ground_truth, k=5)
        assert isinstance(result, float)
        assert 0.0 <= result <= 1.0
