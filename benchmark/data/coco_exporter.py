#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 Dataset Index 导出 COCO 评估用 GT json（导出格式，不是真源）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np


def export_gt(index_dir: str, output_json: str, classes_json: str = "configs/classes.json",
              split: str = None) -> None:
    index_dir = Path(index_dir)
    classes = json.loads(Path(classes_json).read_text(encoding="utf-8"))["classes"]
    records = [json.loads(line) for line in (index_dir / "image_paths.jsonl").open(encoding="utf-8")]
    if split is not None:
        records = [r for r in records if r["split"] == split]
    boxes = np.load(index_dir / "boxes_xyxy.npy", mmap_mode="r")
    labels = np.load(index_dir / "class_ids.npy", mmap_mode="r")
    offsets = np.load(index_dir / "offsets.npy", mmap_mode="r")

    images, annotations = [], []
    ann_id = 1
    for r in records:
        iid = r["image_id"]
        images.append({
            "id": iid,
            "file_name": r["path"],
            "width": r["width"],
            "height": r["height"],
        })
        s, e = int(offsets[iid]), int(offsets[iid + 1])
        for b, lab in zip(np.asarray(boxes[s:e]), np.asarray(labels[s:e])):
            x1, y1, x2, y2 = map(float, b)
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            annotations.append({
                "id": ann_id,
                "image_id": iid,
                "category_id": int(lab) + 1,
                "bbox": [x1, y1, w, h],
                "area": w * h,
                "iscrowd": 0,
                "segmentation": [],
            })
            ann_id += 1

    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "info": {"description": "Exported from Dataset Index (not source of truth)"},
        "images": images,
        "annotations": annotations,
        "categories": [{"id": c["id"] + 1, "name": c["name"], "supercategory": c["supercategory"]}
                       for c in classes],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"COCO GT 导出: {out} images={len(images)} annotations={len(annotations)}")
