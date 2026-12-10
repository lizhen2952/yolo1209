#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M6 RF-DETR-Small：官方 rfdetr 源码的 build_model_from_config + 官方 SetCriterion。

只使用官方网络构建与损失模块，不使用 RFDETR 的高层 Trainer/CLI。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[3]
TP = ROOT / "third_party" / "rfdetr_pkg"
if str(TP) not in sys.path:
    sys.path.insert(0, str(TP))

from rfdetr.config import RFDETRSmallConfig, TrainConfig  # noqa: E402
from rfdetr.models.lwdetr import (  # noqa: E402
    build_model_from_config,
    build_criterion_from_config,
)

from benchmark.models.base.detector import DetectionBackend  # noqa: E402


class RFDETRBackend(DetectionBackend):
    name = "rf_detr_small"
    family = "rfdetr"
    variant = "small"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.criterion = None
        self.postprocess = None

    def build(self, num_classes: int, pretrained: Optional[str] = None) -> None:
        mc = RFDETRSmallConfig()
        mc.num_classes = num_classes
        tc = TrainConfig(dataset_dir=".", output_dir=".")
        self.model = build_model_from_config(mc, tc)
        self.criterion, self.postprocess = build_criterion_from_config(mc, tc)
        self.num_classes = num_classes
        self.device = torch.device("cpu")
        print(f"[{self.name}] 官方模型构建完成 nc={num_classes} "
              f"params={sum(p.numel() for p in self.model.parameters())}")

    def load(self, weights_path: str, device: str) -> None:
        ckpt = torch.load(weights_path, map_location="cpu")
        state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if len(unexpected) or len(missing) > 10:
            raise RuntimeError(f"权重结构不匹配 missing={len(missing)} unexpected={len(unexpected)}")
        self.device = torch.device(device)
        self.model.to(self.device)
        print(f"[{self.name}] 权重加载 missing={len(missing)} unexpected={len(unexpected)}")

    def _targets(self, targets: List[Dict], img_h: int, img_w: int) -> List[Dict[str, torch.Tensor]]:
        out = []
        for t in targets:
            boxes = t["boxes"].numpy().copy()
            boxes[:, [0, 2]] /= img_w
            boxes[:, [1, 3]] /= img_h
            out.append({
                "boxes": torch.from_numpy(boxes).float().to(self.device),
                "labels": t["labels"].long().to(self.device),
            })
        return out

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        images = batch["images"].to(self.device)
        h, w = images.shape[-2:]
        tgts = self._targets(batch["targets"], h, w)
        outputs = self.model(images)
        losses = self.criterion(outputs, tgts)
        # 只累加以 loss 开头的项；class_error/cardinality_error 是指标，不能进 total
        loss_terms = {k: v for k, v in losses.items()
                      if k.startswith("loss") and torch.is_tensor(v)}
        total = sum(loss_terms.values())
        parts = {k: float(v.detach()) for k, v in loss_terms.items()}
        parts["total"] = total
        return parts

    @torch.no_grad()
    def predict(self, image: Any, confidence: float = 0.25,
                iou: float = 0.45) -> List[Dict[str, Any]]:
        from benchmark.models.base.postprocess import decode_detr, prepare_input
        self.set_eval()
        h, w = image.shape[:2]
        tensor, scale, pad_x, pad_y = prepare_input(image, self.input_size)
        tensor = tensor.to(self.device)
        out = self.model(tensor)
        return decode_detr(out["pred_logits"], out["pred_boxes"], self.num_classes,
                           confidence, self.input_size, scale, pad_x, pad_y, w, h)

    def validate(self, dataset, gt_json: Optional[str] = None,
                 conf: float = 0.001, iou: float = 0.65) -> Dict[str, float]:
        return super().validate(dataset, gt_json=gt_json, conf=conf, iou=iou)
