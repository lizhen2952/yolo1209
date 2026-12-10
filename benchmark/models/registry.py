#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""模型注册表：id/name -> Backend 类。M4 未就绪时明确报错。"""
from __future__ import annotations

from typing import Dict, Type

from benchmark.models.base.detector import DetectionBackend


def get_backend(name: str) -> Type[DetectionBackend]:
    n = name.lower()
    if n in ("yolov5m", "yolov5", "m1"):
        from benchmark.models.yolov5 import YOLOv5Backend
        return YOLOv5Backend
    if n in ("yolov8m", "yolov8", "m2"):
        from benchmark.models.yolov8 import YOLOv8Backend
        return YOLOv8Backend
    if n in ("yolo11m", "yolo11", "m3"):
        from benchmark.models.yolo11 import YOLO11Backend
        return YOLO11Backend
    if n in ("rtmdet_tiny", "rtmdet", "m4"):
        from benchmark.models.rtmdet import RTMDetBackend
        return RTMDetBackend
    if n in ("rtdetrv2_r18vd", "rtdetrv2", "m5"):
        from benchmark.models.rtdetrv2 import RTDETRv2Backend
        return RTDETRv2Backend
    if n in ("rf_detr_small", "rfdetr", "m6"):
        from benchmark.models.rfdetr import RFDETRBackend
        return RFDETRBackend
    raise KeyError(f"未知模型: {name}")


AVAILABLE: Dict[str, bool] = {
    "yolov5m": True, "yolov8m": True, "yolo11m": True,
    "rtmdet_tiny": False, "rtdetrv2_r18vd": True, "rf_detr_small": True,
}
