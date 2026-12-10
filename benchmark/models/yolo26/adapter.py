#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YOLO26 end-to-end adapter using the vendored official implementation."""
from __future__ import annotations

from typing import Any, Dict, List

import torch

from benchmark.models.yolov8.base import YOLOv8FamilyBackend

from ultralytics.utils.loss import E2ELoss


class YOLO26Backend(YOLOv8FamilyBackend):
    """YOLO26 uses dual one-to-many/one-to-one heads and NMS-free inference."""

    name = "yolo26"
    family = "yolo26"
    cfg_name = "yolo26"

    def _make_criterion(self):
        head = self.model.model[-1]
        if getattr(head, "one2one_cv2", None) is None:
            raise RuntimeError("YOLO26 config must enable the one-to-one head")
        self.model.end2end = True
        return E2ELoss(self.model)

    def on_train_start(self, config: Dict[str, Any]) -> None:
        self.model.args.epochs = int(config.get("epochs", 1))

    def on_train_epoch_end(self, epoch: int) -> None:
        self.criterion.update()

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        self.set_train()
        images = batch["images"].to(self.device)
        h, w = images.shape[-2:]
        official_batch = self._prepare_batch(batch["targets"], h, w)
        preds = self.model(images)
        loss, parts = self.criterion(preds, official_batch)
        scalar = loss.sum() if loss.ndim > 0 else loss
        out = {
            "total": scalar,
            "box": float(parts["box_loss"].sum()),
            "cls": float(parts["cls_loss"].sum()),
        }
        if "l1_loss" in parts:
            out["l1"] = float(parts["l1_loss"].sum())
        return out

    @torch.no_grad()
    def predict(self, image: Any, confidence: float = 0.25,
                iou: float = 0.45) -> List[Dict[str, Any]]:
        from benchmark.models.base.postprocess import decode_yolo26, prepare_input
        self.set_eval()
        h, w = image.shape[:2]
        tensor, scale, pad_x, pad_y = prepare_input(image, self.input_size)
        tensor = tensor.to(self.device)
        out = self.model(tensor)
        pred = out[0] if isinstance(out, (tuple, list)) else out
        return decode_yolo26(pred, confidence, scale, pad_x, pad_y, w, h)
