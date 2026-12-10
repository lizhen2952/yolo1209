#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全量评测：COCO AP/AR + 分场景 Recall/Precision + 性能与模型规模。

计时口径：batch=1、含预处理与 NMS、CUDA 下同步、首图预热不计时。
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch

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


def _default_gt_path(dataset) -> str:
    version = getattr(dataset.index_dir, "name", "v003")
    return f"data/exports/coco/{version}/instances_{dataset.split}.json"


def _load_gt(gt_json: str, image_ids: Optional[set], temp_dir: str):
    with open(gt_json, "r", encoding="utf-8") as f:
        gt = json.load(f)
    if image_ids is not None:
        keep = set(int(i) for i in image_ids)
        gt["images"] = [im for im in gt["images"] if im["id"] in keep]
        gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in keep]
        tmp = Path(temp_dir) / "instances_filtered.json"
        tmp.write_text(json.dumps(gt), encoding="utf-8")
        return str(tmp), gt
    return gt_json, gt


def _gt_map(gt: dict) -> Dict[int, Dict[str, np.ndarray]]:
    out: Dict[int, Dict[str, List[List[float]]]] = {}
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        out.setdefault(a["image_id"], {}).setdefault(a["category_id"], []).append(
            [x, y, x + w, y + h])
    return {k: {c: np.asarray(v, dtype=np.float32) for c, v in d.items()} for k, d in out.items()}


def collect_predictions(backend, dataset, conf: float, iou: float, gt_map):
    dets: List[Dict[str, Any]] = []
    scene_stats: Dict[str, List[int]] = {}
    infer_seconds = 0.0
    n_images = 0
    use_cuda = backend.device.type == "cuda"

    for i in range(len(dataset)):
        sample = dataset[i]
        image = cv2.imread(str(dataset.source_root / sample["image_path"]), cv2.IMREAD_COLOR)
        if image is None:
            continue
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        preds = backend.predict(image, confidence=conf, iou=iou)
        if use_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        if i > 0:  # 首图预热，不计时
            infer_seconds += elapsed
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

        scene = sample.get("scene_id", "unknown")
        st = scene_stats.setdefault(scene, [0, 0, 0])  # tp, fn, fp
        gt_by_class = gt_map.get(image_id, {})
        preds_by_class: Dict[int, List[Dict[str, Any]]] = {}
        for pred in sorted(preds, key=lambda d: d["confidence"], reverse=True):
            cat = int(pred["class_id"]) + 1
            preds_by_class.setdefault(cat, []).append(pred)

        for cat in set(gt_by_class) | set(preds_by_class):
            gt_boxes = gt_by_class.get(cat, np.zeros((0, 4), dtype=np.float32))
            class_preds = preds_by_class.get(cat, [])
            pbox = np.asarray([d["bbox_xyxy"] for d in class_preds],
                              dtype=np.float32).reshape(-1, 4)
            matched = set()
            for gb in gt_boxes:
                if len(pbox) == 0:
                    st[1] += 1
                    continue
                ious = _iou_matrix(gb[None, :], pbox)[0]
                hit = False
                for idx in np.argsort(-ious):
                    if ious[idx] < IOU_MATCH:
                        break
                    if int(idx) not in matched:
                        matched.add(int(idx))
                        hit = True
                        break
                st[0] += int(hit)
                st[1] += int(not hit)
            st[2] += max(0, len(class_preds) - len(matched))
        scene_stats[scene] = st

    return dets, scene_stats, infer_seconds, n_images


def evaluate_dataset(backend, dataset, gt_json: Optional[str] = None,
                     conf: float = 0.001, iou: float = 0.65,
                     low_confidence_classes: Optional[List[int]] = None) -> Dict[str, Any]:
    gt_json = gt_json or _default_gt_path(dataset)
    if not Path(gt_json).exists():
        raise FileNotFoundError(f"缺少 COCO GT: {gt_json}（按索引版本导出）")

    # dataset 被截断（冒烟）时，GT 同步过滤到同一批 image_id，避免漏检污染
    subset_ids = set(int(x) for x in dataset.ids)
    with tempfile.TemporaryDirectory(prefix="yolo-eval-") as temp_dir:
        eval_gt, gt = _load_gt(gt_json, subset_ids, temp_dir)

        dets, scene_stats, infer_seconds, n_images = collect_predictions(
            backend, dataset, conf, iou, _gt_map(gt))

        metrics: Dict[str, Any] = {}
        if dets:
            det_path = str(Path(temp_dir) / "predictions.json")
            Path(det_path).write_text(json.dumps(dets), encoding="utf-8")
            metrics.update(CocoEvaluator().evaluate(eval_gt, det_path))
        else:
            metrics.update({"mAP50_95": 0.0, "mAP50": 0.0, "AP75": 0.0,
                            "AP_small": 0.0, "AP_medium": 0.0, "AP_large": 0.0})

    per_scene, tp_all, fn_all, fp_all = {}, 0, 0, 0
    for scene, (tp, fn, fp) in scene_stats.items():
        per_scene[scene] = {
            "tp": tp, "fn": fn, "fp": fp,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        }
        tp_all, fn_all, fp_all = tp_all + tp, fn_all + fn, fp_all + fp

    n_params = sum(p.numel() for p in backend.model.parameters()) if backend.model is not None else 0
    metrics.update({
        "precision": tp_all / (tp_all + fp_all) if (tp_all + fp_all) else 0.0,
        "recall": tp_all / (tp_all + fn_all) if (tp_all + fn_all) else 0.0,
        "per_scene": per_scene,
        "scene_recall_macro": float(np.mean([v["recall"] for v in per_scene.values()])) if per_scene else 0.0,
        "num_dets": len(dets),
        "fps": float(n_images / infer_seconds) if infer_seconds > 0 else 0.0,
        "latency_ms": float(1000 * infer_seconds / n_images) if n_images else 0.0,
        "num_images": n_images,
        "timing_note": "batch=1, 含预处理与 NMS, CUDA synchronized, 首图预热不计时",
        "params": int(n_params),
        "params_m": n_params / 1e6,
        "weight_fp32_mb": n_params * 4 / (1024 ** 2),
        "peak_vram_mb": (torch.cuda.max_memory_allocated() / (1024 ** 2))
                        if backend.device.type == "cuda" else 0.0,
        "device": str(backend.device),
        "gpu": torch.cuda.get_device_name(0) if backend.device.type == "cuda" else "cpu",
    })

    if low_confidence_classes:
        cats = {c["id"]: c["name"] for c in gt["categories"]}
        names = [cats.get(c + 1, str(c)) for c in low_confidence_classes]
        metrics["low_confidence_classes"] = names
        metrics["low_confidence_note"] = "实例过少或 train 中无样本，该类 AP 不可解释，不参与排名"
    return metrics
