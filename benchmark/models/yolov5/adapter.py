#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M1 YOLOv5m 适配器：官方 v7.0 原生网络 + 原生 ComputeLoss/anchor 匹配。

禁止使用 ultralytics Python 包 / Trainer / CLI。这里只把官方源码作为
third_party 里的原生 PyTorch 实现加载，训练循环由 benchmark/training 控制。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[3]
TP = ROOT / "third_party" / "yolov5_pkg"
if str(TP) not in sys.path:
    sys.path.insert(0, str(TP))

from yolov5.models.yolo import Model  # noqa: E402
from yolov5.utils.loss import ComputeLoss  # noqa: E402

from benchmark.models.base.detector import DetectionBackend  # noqa: E402


class YOLOv5Backend(DetectionBackend):
    name = "yolov5m"
    family = "yolo5"
    variant = "m"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.criterion: Optional[ComputeLoss] = None
        self.stride = None

    def build(self, num_classes: int, pretrained: Optional[str] = None) -> None:
        cfg = self.config.get("model_yaml", str(TP / "yolov5" / "models" / "yolov5m.yaml"))
        self.model = Model(cfg, nc=num_classes)
        self.num_classes = num_classes
        # 官方 ComputeLoss 依赖 model.hyp；用官方默认 hyp 文件
        hyp_path = self.config.get("hyp", str(TP / "yolov5" / "data" / "hyps" / "hyp.scratch-low.yaml"))
        import yaml
        with open(hyp_path, "r", encoding="utf-8") as f:
            self.model.hyp = yaml.safe_load(f)
        self.criterion = ComputeLoss(self.model)
        print(f"[{self.name}] 官方模型构建完成 nc={num_classes} "
              f"params={sum(p.numel() for p in self.model.parameters())}")

    def load(self, weights_path: str, device: str) -> None:
        if self.model is None:
            raise RuntimeError("必须先 build()")
        ckpt = torch.load(weights_path, map_location="cpu")
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if len(unexpected) or len(missing) > 5:
            raise RuntimeError(f"权重结构不匹配 missing={len(missing)} unexpected={len(unexpected)}")
        self.device = torch.device(device)
        self.model.to(self.device)
        print(f"[{self.name}] 权重加载 {weights_path} missing={len(missing)} unexpected={len(unexpected)}")

    def _prepare_targets(self, targets: List[Dict], img_h: int, img_w: int) -> torch.Tensor:
        """把统一 xyxy 像素框转成官方 targets [image, class, x, y, w, h]（cxcywh 归一化）。

        官方 ComputeLoss 使用 grid gain，targets 的 xyxy/wh 需为归一化后的
        center xy 与 wh；build_targets 内部 gain[2:6] 按 feature size 缩放。
        """
        rows = []
        for local_i, t in enumerate(targets):
            boxes = t["boxes"].numpy()
            labels = t["labels"].numpy()
            for (x1, y1, x2, y2), cls in zip(boxes, labels):
                cx, cy = (x1 + x2) / (2 * img_w), (y1 + y2) / (2 * img_h)
                w, h = (x2 - x1) / img_w, (y2 - y1) / img_h
                rows.append([local_i, int(cls), cx, cy, w, h])
        if not rows:
            return torch.zeros((0, 6), device=self.device)
        return torch.tensor(rows, dtype=torch.float32, device=self.device)

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        images = batch["images"].to(self.device)
        h, w = images.shape[-2:]
        tgts = self._prepare_targets(batch["targets"], h, w)
        preds = self.model(images)
        total, parts = self.criterion(preds, tgts)  # 官方返回 (loss*bs, [box,obj,cls])
        return {
            "total": total,
            "box": float(parts[0]),
            "obj": float(parts[1]),
            "cls": float(parts[2]),
        }

    @torch.no_grad()
    def predict(self, image: Any, confidence: float = 0.25,
                iou: float = 0.45) -> List[Dict[str, Any]]:
        from benchmark.models.base.postprocess import (
            decode_yolov5, prepare_input,
        )
        self.set_eval()
        h, w = image.shape[:2]
        tensor, scale, pad_x, pad_y = prepare_input(image, self.input_size)
        tensor = tensor.to(self.device)
        pred = self.model(tensor)[0]
        return decode_yolov5(pred, self.num_classes, confidence, iou,
                             scale, pad_x, pad_y, w, h)

    def validate(self, dataset, gt_json: Optional[str] = None,
                 conf: float = 0.001, iou: float = 0.65) -> Dict[str, float]:
        return super().validate(dataset, gt_json=gt_json, conf=conf, iou=iou)
