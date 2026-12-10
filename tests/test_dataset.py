#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""UnifiedDataset 取样与 collate 单测。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.data.unified_dataset import UnifiedDetectionDataset, collate_fn  # noqa: E402

INDEX = Path("data/index/v002")
SOURCE = Path("D:/data/merged_dataset_split")


@unittest.skipUnless(INDEX.exists() and SOURCE.exists(), "索引或数据不存在")
class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = UnifiedDetectionDataset(str(INDEX), "val", str(SOURCE),
                                         input_size=(640, 640), max_items=8)

    def test_len(self):
        self.assertEqual(len(self.ds), 8)

    def test_sample_shapes(self):
        s = self.ds[0]
        self.assertEqual(tuple(s["image"].shape), (3, 640, 640))
        self.assertEqual(s["boxes"].shape[1], 4)
        self.assertEqual(s["boxes"].shape[0], s["labels"].shape[0])
        self.assertEqual(len(s["original_size"]), 2)

    def test_boxes_in_image(self):
        s = self.ds[0]
        h, w = s["original_size"]
        self.assertLessEqual(float(s["boxes"][:, 0].min()) if len(s["boxes"]) else 0, 640)
        self.assertLessEqual(float(s["boxes"][:, 2].max()) if len(s["boxes"]) else 0, 640)

    def test_collate(self):
        batch = collate_fn([self.ds[0], self.ds[1]])
        self.assertEqual(tuple(batch["images"].shape), (2, 3, 640, 640))
        self.assertEqual(len(batch["targets"]), 2)

    def test_transform_false_returns_identity_geometry(self):
        ds = UnifiedDetectionDataset(str(INDEX), "val", str(SOURCE),
                                     input_size=(640, 640), transform=False,
                                     max_items=1)
        sample = ds[0]
        self.assertEqual(sample["scale"], 1.0)
        self.assertEqual(sample["pad_x"], 0.0)
        self.assertEqual(sample["pad_y"], 0.0)


if __name__ == "__main__":
    unittest.main()
