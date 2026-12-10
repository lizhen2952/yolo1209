#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""letterbox 与索引一致性单测。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.data.transforms import letterbox, restore_boxes  # noqa: E402

INDEX = Path("data/index/v002")
SOURCE = Path("D:/data/merged_dataset_split")


class TestLetterbox(unittest.TestCase):
    def test_roundtrip(self):
        img = np.zeros((1440, 2560, 3), dtype=np.uint8)
        boxes = np.array([[100.0, 200.0, 400.0, 500.0]], dtype=np.float32)
        out, b2, scale, px, py = letterbox(img, boxes, (640, 640))
        self.assertEqual(out.shape, (640, 640, 3))
        back = restore_boxes(b2, scale, px, py)
        np.testing.assert_allclose(back, boxes, atol=1e-3)

    def test_aspect_kept(self):
        img = np.zeros((300, 600, 3), dtype=np.uint8)
        out, _, scale, _, _ = letterbox(img, np.zeros((0, 4), np.float32), (640, 640))
        self.assertAlmostEqual(scale, 640 / 600, places=4)


class TestIndexConsistency(unittest.TestCase):
    @unittest.skipUnless(INDEX.exists() and SOURCE.exists(), "索引或数据不存在")
    def test_offsets_and_boxes(self):
        records = [json.loads(l) for l in (INDEX / "image_paths.jsonl").open(encoding="utf-8")]
        boxes = np.load(INDEX / "boxes_xyxy.npy", mmap_mode="r")
        labels = np.load(INDEX / "class_ids.npy", mmap_mode="r")
        offsets = np.load(INDEX / "offsets.npy", mmap_mode="r")
        self.assertEqual(len(offsets), len(records) + 1)
        self.assertEqual(int(offsets[-1]), boxes.shape[0])
        self.assertEqual(len(labels), boxes.shape[0])
        for r in records[:20]:
            iid = r["image_id"]
            s, e = int(offsets[iid]), int(offsets[iid + 1])
            self.assertEqual(e - s, r["num_boxes"])
            if e > s:
                b = np.asarray(boxes[s:e])
                self.assertTrue((b[:, 2] >= b[:, 0]).all())
                self.assertTrue((b[:, 3] >= b[:, 1]).all())


if __name__ == "__main__":
    unittest.main()
