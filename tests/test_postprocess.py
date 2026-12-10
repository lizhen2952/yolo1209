#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""后处理解码单测：确保 YOLOv8 不二次解码、坐标还原正确。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.models.base.postprocess import decode_yolo26, decode_yolov8, restore  # noqa: E402


class TestDecodeYOLOv8(unittest.TestCase):
    def test_cxcywh_is_not_decoded_twice(self):
        """官方 eval 输出已是 cxcywh 像素；解码后应等于 cx±w/2，而不是再叠加 anchor。"""
        pred = torch.zeros(1, 4 + 5, 1)
        pred[0, :, 0] = torch.tensor([320.0, 320.0, 100.0, 50.0, 0.9, 0, 0, 0, 0])
        out = decode_yolov8(pred, 5, 0.001, 0.45, 1.0, 0.0, 0.0, 640, 640)
        self.assertEqual(len(out), 1)
        box = out[0]["bbox_xyxy"]
        for got, exp in zip(box, [270.0, 295.0, 370.0, 345.0]):
            self.assertAlmostEqual(got, exp, places=3)

    def test_restore_letterbox(self):
        boxes = torch.tensor([[0.0, 0.0, 640.0, 640.0]])
        back = restore(boxes, 0.5, 0.0, 0.0, 2560, 1440)
        self.assertAlmostEqual(float(back[0, 2]), 1280.0)
        self.assertAlmostEqual(float(back[0, 3]), 1280.0)


class TestDecodeYOLO26(unittest.TestCase):
    def test_end2end_output_skips_nms(self):
        pred = torch.tensor([[
            [10.0, 20.0, 30.0, 40.0, 0.9, 2.0],
            [0.0, 0.0, 10.0, 10.0, 0.1, 1.0],
        ]])
        out = decode_yolo26(pred, 0.5, 1.0, 0.0, 0.0, 640, 480)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["class_id"], 2)
        self.assertEqual(out[0]["bbox_xyxy"], [10.0, 20.0, 30.0, 40.0])


if __name__ == "__main__":
    unittest.main()
