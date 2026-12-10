#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M2 YOLOv8：官方 DetectionModel + 官方 v8DetectionLoss（TaskAlignedAssigner/DFL/CIoU）。

适配器逻辑复用 v8 系列基类；网络由官方 YOLOv8 YAML 构建，与 YOLO11 不是同一模型。
"""
from __future__ import annotations

from benchmark.models.yolov8.base import YOLOv8FamilyBackend


class YOLOv8Backend(YOLOv8FamilyBackend):
    name = "yolov8"
    family = "yolo8"
    cfg_name = "yolov8"
