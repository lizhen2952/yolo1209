#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全量数据集评测：逐图推理 -> COCO det -> pycocotools AP。"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

from benchmark.evaluation.coco_evaluator import CocoEvaluator


def collect_predictions(backend, dataset, conf: float, iou: float) -> List[Dict[str, Any]]:
    dets: List[Dict[str, Any]] = []
    for i in range(len(dataset)):
        sample = dataset[i]
        image = cv2.imread(str(dataset.source_root / sample["image_path"]), cv2.IMREAD_COLOR)
        if image is None:
            continue
        for d in backend.predict(image, confidence=conf, iou=iou):
            x1, y1, x2, y2 = d["bbox_xyxy"]
            dets.append({
                "image_id": int(sample["image_id"]),
                "category_id": int(d["class_id"]) + 1,
                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                "score": float(d["confidence"]),
            })
    return dets


def evaluate_dataset(backend, dataset, gt_json: Optional[str] = None,
                     conf: float = 0.001, iou: float = 0.65) -> Dict[str, float]:
    if gt_json is None:
        gt_json = f"data/exports/coco/instances_{dataset.split}.json"
    if not Path(gt_json).exists():
        raise FileNotFoundError(f"缺少 COCO GT: {gt_json}（先运行 benchmark.data.coco_exporter）")

    dets = collect_predictions(backend, dataset, conf, iou)
    if not dets:
        return {"mAP50_95": 0.0, "mAP50": 0.0, "AP75": 0.0,
                "AP_small": 0.0, "AP_medium": 0.0, "AP_large": 0.0, "num_dets": 0}

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(dets, f)
        det_path = f.name

    metrics = CocoEvaluator().evaluate(gt_json, det_path)
    metrics["num_dets"] = len(dets)
    return metrics
