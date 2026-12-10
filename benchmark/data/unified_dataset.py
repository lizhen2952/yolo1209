#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""模型无关的 UnifiedDetectionDataset。

__getitem__ 只读 image_paths.jsonl（初始化时一次性载入内存）+ NPY mmap，
不读 TXT、不读 COCO JSON、不查 SQLite、不扫描目录。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from .transforms import letterbox, normalize_image


class UnifiedDetectionDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        index_dir: str,
        split: str,
        source_root: str,
        input_size: Tuple[int, int] = (640, 640),
        transform: bool = True,
        max_items: Optional[int] = None,
    ):
        self.index_dir = Path(index_dir)
        self.source_root = Path(source_root)
        self.split = split
        self.input_size = tuple(input_size)
        self.transform = transform

        with (self.index_dir / "image_paths.jsonl").open("r", encoding="utf-8") as f:
            all_records = [json.loads(line) for line in f if line.strip()]
        self.records = [r for r in all_records if r["split"] == split]
        if max_items is not None:
            self.records = self.records[:max_items]
        self.ids = [r["image_id"] for r in self.records]

        self.boxes = np.load(self.index_dir / "boxes_xyxy.npy", mmap_mode="r")
        self.labels = np.load(self.index_dir / "class_ids.npy", mmap_mode="r")
        self.offsets = np.load(self.index_dir / "offsets.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        rec = self.records[idx]
        image = cv2.imread(str(self.source_root / rec["path"]), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"图片解码失败: {rec['path']}")

        image_id = int(rec["image_id"])
        start, end = int(self.offsets[image_id]), int(self.offsets[image_id + 1])
        boxes = np.asarray(self.boxes[start:end], dtype=np.float32).copy()
        labels = np.asarray(self.labels[start:end], dtype=np.int64).copy()
        original_size = (int(rec["height"]), int(rec["width"]))

        scale, pad_x, pad_y = 1.0, 0.0, 0.0
        if self.transform:
            image, boxes, scale, pad_x, pad_y = letterbox(image, boxes, self.input_size)

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_t = normalize_image(image_rgb)

        return {
            "image": image_t,
            "boxes": torch.from_numpy(boxes).float(),
            "labels": torch.from_numpy(labels).long(),
            "image_id": int(rec["image_id"]),
            "image_path": rec["path"],
            "original_size": original_size,
            "scene_id": rec["scene_id"],
            "scale": float(scale),
            "pad_x": float(pad_x),
            "pad_y": float(pad_y),
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """返回 list 形式 targets，避免零填充被误当作负样本。"""
    return {
        "images": torch.stack([b["image"] for b in batch], dim=0),
        "targets": batch,
        "image_paths": [b["image_path"] for b in batch],
    }
