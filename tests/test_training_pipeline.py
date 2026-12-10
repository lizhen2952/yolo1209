#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Training recovery and model registry tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.models.registry import AVAILABLE, get_backend  # noqa: E402
from benchmark.training.pipeline import reduce_batch_for_oom  # noqa: E402


class TestTrainingPipeline(unittest.TestCase):
    def test_oom_reduces_batch_and_preserves_effective_batch(self):
        batch, accum = reduce_batch_for_oom(16, 1)
        self.assertEqual((batch, accum, batch * accum), (8, 2, 16))
        batch, accum = reduce_batch_for_oom(batch, accum)
        self.assertEqual((batch, accum, batch * accum), (4, 4, 16))

    def test_oom_does_not_shrink_single_sample(self):
        self.assertEqual(reduce_batch_for_oom(1, 4), (1, 4))

    def test_yolo11n_is_registered(self):
        self.assertTrue(AVAILABLE["yolo11n"])
        self.assertEqual(get_backend("yolo11n").__name__, "YOLO11Backend")

    def test_yolo26n_is_registered(self):
        self.assertTrue(AVAILABLE["yolo26n"])
        self.assertEqual(get_backend("yolo26n").__name__, "YOLO26Backend")

    def test_yolo26_sl_are_registered(self):
        self.assertTrue(AVAILABLE["yolo26s"])
        self.assertTrue(AVAILABLE["yolo26l"])
        self.assertEqual(get_backend("yolo26s").__name__, "YOLO26Backend")
        self.assertEqual(get_backend("yolo26l").__name__, "YOLO26Backend")


if __name__ == "__main__":
    unittest.main()
