#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""checkpoint 往返测试：训练保存格式必须能被评测端回读。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.models.base.weights import extract_state_dict, load_checkpoint  # noqa: E402
from benchmark.models.yolov5 import YOLOv5Backend  # noqa: E402
from benchmark.training.pipeline import save_checkpoint  # noqa: E402


class TestCheckpointRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = YOLOv5Backend({"variant": "s"})
        cls.backend.build(5)

    def test_schema_extraction(self):
        sd = {"model_state_dict": {"a": torch.zeros(1)}}
        self.assertIn("a", extract_state_dict(sd))
        sd2 = {"model": {"b": torch.zeros(1)}}
        self.assertIn("b", extract_state_dict(sd2))

    def test_unsafe_checkpoint_requires_explicit_trust(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "metadata.pt")
            torch.save({"metadata": object()}, path)
            with self.assertRaises(RuntimeError):
                load_checkpoint(path)
            self.assertIn("metadata", load_checkpoint(path, allow_unsafe=True))

    def test_save_then_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "best.pt")
            save_checkpoint(path, self.backend, epoch=1, metrics={"mAP50": 0.0})
            fresh = YOLOv5Backend({"variant": "s"})
            fresh.build(5)
            stats = fresh.load(path, "cpu")
            self.assertGreater(stats["matched_ratio"], 0.99,
                               f"训练保存的 checkpoint 回读匹配率过低: {stats}")

    def test_load_then_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "best.pt")
            save_checkpoint(path, self.backend, epoch=1, metrics={})
            fresh = YOLOv5Backend({"variant": "s"})
            fresh.build(5)
            fresh.load(path, "cpu")
            img = np.zeros((640, 640, 3), dtype=np.uint8)
            out = fresh.predict(img, confidence=0.99, iou=0.45)
            self.assertIsInstance(out, list)


if __name__ == "__main__":
    unittest.main()
