#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""soft-NMS 行为测试：同类重叠保留并衰减，跨类别互不影响。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.models.base.postprocess import soft_nms  # noqa: E402


class TestSoftNMS(unittest.TestCase):
    def _boxes(self):
        # 两个高度重叠的同类框 + 一个不重叠的同类框 + 一个重叠的异类框
        boxes = torch.tensor([
            [0.0, 0.0, 100.0, 100.0],
            [5.0, 5.0, 105.0, 105.0],
            [300.0, 300.0, 400.0, 400.0],
            [0.0, 0.0, 100.0, 100.0],
        ])
        scores = torch.tensor([0.9, 0.8, 0.7, 0.85])
        labels = torch.tensor([0, 0, 0, 1])
        return boxes, scores, labels

    def test_hard_nms_suppresses_overlap(self):
        from torchvision.ops import batched_nms
        b, s, c = self._boxes()
        keep = batched_nms(b, s, c, 0.5)
        self.assertNotIn(1, keep.tolist())  # 同类重叠框被抑制

    def test_soft_nms_keeps_overlap(self):
        b, s, c = self._boxes()
        keep = soft_nms(b, s, c, 0.5, sigma=0.5)
        self.assertIn(0, keep.tolist())
        self.assertIn(1, keep.tolist())    # 软抑制保留
        self.assertIn(2, keep.tolist())
        self.assertIn(3, keep.tolist())    # 异类不受影响

    def test_linear_method(self):
        b, s, c = self._boxes()
        keep = soft_nms(b, s, c, 0.5, method="linear")
        self.assertGreaterEqual(len(keep), 3)

    def test_low_score_pruned(self):
        b, s, c = self._boxes()
        keep = soft_nms(b, s, c, 0.5, sigma=0.1, score_thr=0.79)
        self.assertNotIn(1, keep.tolist())  # 衰减后低于阈值


if __name__ == "__main__":
    unittest.main()
