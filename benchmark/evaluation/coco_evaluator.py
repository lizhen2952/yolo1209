#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""COCO 评测：pycocotools 缺失时明确报错，不用模拟指标替代。"""
from __future__ import annotations

from typing import Dict, List

from benchmark.models.base.detector import DetectionBackend


class CocoEvaluator:
    def __init__(self):
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError as exc:
            raise RuntimeError(
                "pycocotools 未安装。请为对应环境安装 pycocotools 后再执行 COCO 评测；"
                "本框架不会用模拟指标替代真实评测。"
            ) from exc
        self.COCO = COCO
        self.COCOeval = COCOeval

    def evaluate(self, gt_json: str, predictions: List[Dict]) -> Dict[str, float]:
        coco = self.COCO(gt_json)
        dt = coco.loadRes(predictions)
        ev = self.COCOeval(coco, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        stats = ev.stats
        return {
            "mAP50_95": float(stats[0]),
            "mAP50": float(stats[1]),
            "AP75": float(stats[2]),
            "AP_small": float(stats[3]),
            "AP_medium": float(stats[4]),
            "AP_large": float(stats[5]),
        }
