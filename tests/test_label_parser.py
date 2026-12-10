#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""TXT 解析与坐标转换单测（标准库 unittest，无需 pytest）。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.data.label_parser import (  # noqa: E402
    parse_scene_id, parse_yolo_txt, to_xyxy_pixels,
)


class TestLabelParser(unittest.TestCase):
    def _write(self, text: str) -> Path:
        f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
        f.write(text)
        f.close()
        return Path(f.name)

    def test_parse_basic(self):
        p = self._write("0 0.5 0.5 0.2 0.4\n4 0.25 0.75 0.1 0.1\n")
        boxes, issues = parse_yolo_txt(p, range(5))
        self.assertEqual(len(boxes), 2)
        self.assertEqual(len(issues), 0)
        self.assertEqual(boxes[0].class_id, 0)

    def test_class_out_of_range(self):
        p = self._write("9 0.5 0.5 0.2 0.2\n")
        boxes, issues = parse_yolo_txt(p, range(5))
        self.assertTrue(any(i.severity == "ERROR" and "类别越界" in i.message for i in issues))

    def test_non_positive_wh(self):
        p = self._write("1 0.5 0.5 0 0.2\n")
        _, issues = parse_yolo_txt(p, range(5))
        self.assertTrue(any("宽高非正" in i.message for i in issues))

    def test_out_of_bounds_warning(self):
        p = self._write("0 0.02 0.5 0.2 0.2\n")
        _, issues = parse_yolo_txt(p, range(5))
        self.assertTrue(any(i.severity == "WARNING" for i in issues))

    def test_to_xyxy_pixels(self):
        p = self._write("0 0.5 0.5 0.2 0.4\n")
        boxes, _ = parse_yolo_txt(p, range(5))
        x1, y1, x2, y2 = to_xyxy_pixels(boxes[0], 1000, 500)
        self.assertAlmostEqual(x1, 400.0)
        self.assertAlmostEqual(x2, 600.0)
        self.assertAlmostEqual(y1, 150.0)
        self.assertAlmostEqual(y2, 350.0)

    def test_scene_id(self):
        self.assertEqual(parse_scene_id("D01_20260421084736_frame_010465"),
                         "D01_20260421084736")
        self.assertEqual(parse_scene_id("plain_name"), "plain_name")


if __name__ == "__main__":
    unittest.main()
