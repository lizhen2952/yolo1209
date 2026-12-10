#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluation statistics tests that do not require dataset files."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.evaluation.runner import collect_predictions  # noqa: E402


class _Dataset:
    source_root = Path(".")

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return {
            "image_path": "unused.jpg",
            "image_id": 1,
            "scene_id": "scene-a",
        }


class _Backend:
    device = type("Device", (), {"type": "cpu"})()

    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, image, confidence, iou):
        return self.predictions


class TestEvaluationStatistics(unittest.TestCase):
    def _collect(self, predictions, gt_map):
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        with patch("benchmark.evaluation.runner.cv2.imread", return_value=image):
            return collect_predictions(
                _Backend(predictions), _Dataset(), 0.001, 0.5, gt_map)

    def test_cross_class_prediction_is_false_positive(self):
        gt_map = {1: {1: np.asarray([[1, 1, 9, 9]], dtype=np.float32)}}
        dets, stats, _, _ = self._collect([
            {"class_id": 1, "confidence": 0.9, "bbox_xyxy": [1, 1, 9, 9]},
        ], gt_map)
        self.assertEqual(len(dets), 1)
        self.assertEqual(stats["scene-a"], [0, 1, 1])

    def test_prediction_without_gt_is_false_positive(self):
        _, stats, _, _ = self._collect([
            {"class_id": 0, "confidence": 0.9, "bbox_xyxy": [1, 1, 9, 9]},
        ], {})
        self.assertEqual(stats["scene-a"], [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
