#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""COCO 评测：pycocotools 真实 AP，附各类别 AP 与 Recall。"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Union


class CocoEvaluator:
    def __init__(self):
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError as exc:
            raise RuntimeError(
                "pycocotools 未安装。请先安装 pycocotools；本框架不用模拟指标替代真实评测。"
            ) from exc
        self.COCO = COCO
        self.COCOeval = COCOeval

    def evaluate(self, gt_json: str, predictions: Union[str, List[Dict[str, Any]]]) -> Dict[str, float]:
        coco = self.COCO(gt_json)
        if isinstance(predictions, str):
            with open(predictions, "r", encoding="utf-8") as f:
                anns = json.load(f)
        else:
            anns = predictions
        dt = coco.loadRes(anns)
        ev = self.COCOeval(coco, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        s = ev.stats
        out = {
            "mAP50_95": float(s[0]),
            "mAP50": float(s[1]),
            "AP75": float(s[2]),
            "AP_small": float(s[3]),
            "AP_medium": float(s[4]),
            "AP_large": float(s[5]),
            "AR1": float(s[6]),
            "AR10": float(s[7]),
            "AR100": float(s[8]),
        }
        # 各类别 AP@[.5:.95]
        prec = ev.eval["precision"]  # [T, R, K, A, M]
        names = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}
        for k, cid in enumerate(ev.params.catIds):
            vals = prec[:, :, k, 0, 2]
            vals = vals[vals > -1]
            out[f"AP_{names.get(cid, cid)}"] = float(vals.mean()) if vals.size else 0.0
            # 该类别 R@IoU=.5, maxDets=100（recall 为 4 维 [T,K,A,M]）
            rec = ev.eval["recall"][0, k, 0, 2]
            rec = rec[rec > -1]
            out[f"AR_{names.get(cid, cid)}"] = float(rec.mean()) if rec.size else 0.0
        return out
