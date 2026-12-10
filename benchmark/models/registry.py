#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""模型注册表：name/id -> Backend 类。包含 s/l、YOLO11n 与 YOLO26n。"""
from __future__ import annotations

from typing import Dict, Type

from benchmark.models.base.detector import DetectionBackend


def get_backend(name: str) -> Type[DetectionBackend]:
    n = name.lower()
    if n.startswith("yolov5") or n in ("m1", "m2"):
        from benchmark.models.yolov5 import YOLOv5Backend
        return YOLOv5Backend
    if n.startswith("yolov8") or n in ("m3", "m4"):
        from benchmark.models.yolov8 import YOLOv8Backend
        return YOLOv8Backend
    if n.startswith("yolo11") or n in ("m5", "m6", "m7"):
        from benchmark.models.yolo11 import YOLO11Backend
        return YOLO11Backend
    if n.startswith("yolo26") or n in ("m8", "m9", "m10"):
        from benchmark.models.yolo26 import YOLO26Backend
        return YOLO26Backend
    raise KeyError(f"未知模型: {name}")


# 仅 YOLO：三个版本 × {s, l}
AVAILABLE: Dict[str, bool] = {
    "yolov5s": True, "yolov5l": True,
    "yolov8s": True, "yolov8l": True,
    "yolo11n": True,
    "yolo11s": True, "yolo11l": True,
    "yolo26n": True, "yolo26s": True, "yolo26l": True,
}
