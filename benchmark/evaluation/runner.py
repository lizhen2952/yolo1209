#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全量数据集评测：COCO AP/AR + 分场景 Recall + 性能（FPS/耗时/显存/参数量/体积）。"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from benchmark.evaluation.coco_evaluator import CocoEvaluator

IOU_MATCH = 0.5


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def _gt_by_image(gt_json: str) -> Dict[int, Dict[str, np.ndarray]]:
    with open(gt_json, "r", encoding="utf-8") as f:
        gt = json.load(f)
    out: Dict[int, Dict[str, List[List[float]]]] = {}
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        out.setdefault(a["image_id"], {}).setdefault(a["category_id"], []).append(
            [x, y, x + w, y + h])
    return {k: {c: np.asarray(v, dtype=np.float32) for c, v in d.items()} for k, d in out.items()}


def collect_predictions(backend, dataset, conf: float, iou: float,
                        gt_map: Optional[Dict] = None):
    dets: List[Dict[str, Any]] = []
    scene_stats: Dict[str, List[int]] = {}
    infer_seconds = 0.0
    n_images = 0

    for i in range(len(dataset)):
        sample = dataset[i]
        image = cv2.imread(str(dataset.source_root / sample["image_path"]), cv2.IMREAD_COLOR)
        if image is None:
            continue
        t0 = time.perf_counter()
        preds = backend.predict(image, confidence=conf, iou=iou)
        infer_seconds += time.perf_counter() - t0
        n_images += 1

        image_id = int(sample["image_id"])
        for d in preds:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            dets.append({
                "image_id": image_id,
                "category_id": int(d["class_id"]) + 1,
                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                "score": float(d["confidence"]),
            })

        if gt_map is not None:
            scene = sample.get("scene_id", "unknown")
            tp, fn = scene_stats.setdefault(scene, [0, 0])
            gts = gt_map.get(image_id, {})
            for cat, gt_boxes in gts.items():
                preds_cat = [d["bbox_xyxy"] for d in preds if int(d["class_id"]) + 1 == cat]
                pbox = np.asarray(preds_cat, dtype=np.float32).reshape(-1, 4)
                matched = set()
                for gb in gt_boxes:
                    if len(pbox) == 0:
                        fn += 1
                        continue
                    ious = _iou_matrix(gb[None, :], pbox)[0]
                    order = np.argsort(-ious)
                    hit = False
                    for idx in order:
                        if ious[idx] < IOU_MATCH:
                            break
                        if int(idx) not in matched:
                            matched.add(int(idx))
                            hit = True
                            break
                    tp += int(hit)
                    fn += int(not hit)
            scene_stats[scene] = [tp, fn]

    return dets, scene_stats, infer_seconds, n_images


def evaluate_dataset(backend, dataset, gt_json: Optional[str] = None,
                     conf: float = 0.001, iou: float = 0.65,
                     low_confidence_classes: Optional[List[int]] = None) -> Dict[str, Any]:
    if gt_json is None:
        gt_json = f"data/exports/coco/instances_{dataset.split}.json"
    if not Path(gt_json).exists():
        raise FileNotFoundError(f"缺少 COCO GT: {gt_json}（先运行 benchmark.data.coco_exporter）")

    gt_map = _gt_by_image(gt_json)
    dets, scene_stats, infer_seconds, n_images = collect_predictions(
        backend, dataset, conf, iou, gt_map)

    metrics: Dict[str, Any] = {}
    if dets:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                         encoding="utf-8") as f:
            json.dump(dets, f)
            det_path = f.name
        metrics.update(CocoEvaluator().evaluate(gt_json, det_path))
    else:
        metrics.update({"mAP50_95": 0.0, "mAP50": 0.0, "AP75": 0.0,
                        "AP_small": 0.0, "AP_medium": 0.0, "AP_large": 0.0})

    # 分场景 Recall@0.5
    per_scene = {}
    for scene, (tp, fn) in scene_stats.items():
        total = tp + fn
        per_scene[scene] = float(tp / total) if total else 0.0

    # 性能 / 规模
    params = sum(p.numel() for p in backend.model.parameters()) if backend.model is not None else 0
    weight_mb = params * 4 / (1024 ** 2)
    peak_vram = 0.0
    if backend.device.type == "cuda":
        import torch
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)

    metrics.update({
        "num_dets": len(dets),
        "fps": float(n_images / infer_seconds) if infer_seconds > 0 else 0.0,
        "latency_ms": float(1000 * infer_seconds / n_images) if n_images else 0.0,
        "num_images": n_images,
        "params_m": params / 1e6,
        "weight_mb": weight_mb,
        "peak_vram_mb": peak_vram,
        "per_scene_recall": per_scene,
    })

    if low_confidence_classes:
        with open(gt_json, "r", encoding="utf-8") as f:
            cats = {c["id"]: c["name"] for c in json.load(f)["categories"]}
        names = [cats.get(c + 1, str(c)) for c in low_confidence_classes]
        metrics["low_confidence_classes"] = names
        metrics["low_confidence_note"] = "实例过少，该类 AP 仅作参考，不参与模型优劣判断"
    return metrics
