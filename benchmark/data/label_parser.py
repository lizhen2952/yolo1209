#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YOLO TXT 标注解析：唯一真源，只读，不修改源文件。"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple


@dataclass(frozen=True)
class ParsedBox:
    class_id: int
    cx: float
    cy: float
    w: float
    h: float
    line_no: int


@dataclass(frozen=True)
class ParseIssue:
    severity: str
    message: str
    line_no: int


FRAME_RE = re.compile(r"^(?P<scene>.+?)_frame_(?P<frame>\d+)$")


def parse_scene_id(stem: str) -> str:
    m = FRAME_RE.match(stem)
    return m.group("scene") if m else stem


def parse_yolo_txt(path: Path, valid_classes: Iterable[int]) -> Tuple[List[ParsedBox], List[ParseIssue]]:
    valid = set(valid_classes)
    boxes: List[ParsedBox] = []
    issues: List[ParseIssue] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            if len(parts) != 5:
                issues.append(ParseIssue("ERROR", f"字段数={len(parts)}，期望 5；原文={s!r}", line_no))
                continue
            try:
                cls = int(float(parts[0]))
                cx, cy, w, h = (float(v) for v in parts[1:])
            except ValueError:
                issues.append(ParseIssue("ERROR", f"数值解析失败；原文={s!r}", line_no))
                continue
            if cls not in valid:
                issues.append(ParseIssue("ERROR", f"类别越界 cls={cls}", line_no))
            if not all(math.isfinite(v) for v in (cx, cy, w, h)):
                issues.append(ParseIssue("ERROR", "非有限数值", line_no))
                continue
            if w <= 0 or h <= 0:
                issues.append(ParseIssue("ERROR", f"宽高非正 w={w} h={h}", line_no))
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            if min(x1, y1) < -1e-6 or max(x2, y2) > 1 + 1e-6:
                issues.append(ParseIssue(
                    "WARNING",
                    f"归一化框越界 x1={x1:.6f} y1={y1:.6f} x2={x2:.6f} y2={y2:.6f}",
                    line_no,
                ))
            boxes.append(ParsedBox(cls, cx, cy, w, h, line_no))
    return boxes, issues


def to_xyxy_pixels(box: ParsedBox, width: int, height: int, clip: bool = False) -> Tuple[float, float, float, float]:
    x1 = (box.cx - box.w / 2) * width
    y1 = (box.cy - box.h / 2) * height
    x2 = (box.cx + box.w / 2) * width
    y2 = (box.cy + box.h / 2) * height
    if clip:
        x1 = min(max(x1, 0.0), float(width))
        y1 = min(max(y1, 0.0), float(height))
        x2 = min(max(x2, 0.0), float(width))
        y2 = min(max(y2, 0.0), float(height))
    return x1, y1, x2, y2
