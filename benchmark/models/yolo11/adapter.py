#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M3 YOLO11：官方 DetectionModel + 官方 v8DetectionLoss。

网络由官方 YOLO11 YAML 构建（C3k2 / C2PSA），与 YOLOv8 不是同一模型；
仅适配器代码复用 v8 系列基类。
"""
from __future__ import annotations

from benchmark.models.yolov8.base import YOLOv8FamilyBackend


class YOLO11Backend(YOLOv8FamilyBackend):
    name = "yolo11"
    family = "yolo11"
    cfg_name = "yolo11"
