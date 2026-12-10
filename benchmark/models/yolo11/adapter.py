#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M3 YOLO11m：Ultralytics 官方模型定义 + 官方 v8DetectionLoss（TaskAlignedAssigner/DFL/CIoU）。

只使用官方源码中的网络与损失模块，不导入 YOLO 高层 API、Trainer、CLI、数据加载器。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[3]
TP = ROOT / "third_party" / "ultralytics_pkg"
if str(TP) not in sys.path:
    sys.path.insert(0, str(TP))

from ultralytics.nn.tasks import DetectionModel  # noqa: E402
from ultralytics.utils.loss import v8DetectionLoss  # noqa: E402

from benchmark.models.base.detector import DetectionBackend  # noqa: E402


class YOLO11Backend(DetectionBackend):
    name = "yolo11m"
    family = "yolo11"
    variant = "m"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.criterion: Optional[v8DetectionLoss] = None

    def build(self, num_classes: int, pretrained: Optional[str] = None) -> None:
        cfg = self.config.get("model_yaml", str(TP / "ultralytics/cfg/models/custom/yolo11m.yaml"))
        self.model = DetectionModel(cfg, nc=num_classes, verbose=False)
        self.num_classes = num_classes
        self.strides = [int(s) for s in self.model.model[-1].stride.tolist()]
        # 高层 Trainer 会给 model.args 注入超参；这里显式提供，避免依赖 Trainer
        from ultralytics.utils import DEFAULT_CFG_DICT
        from types import SimpleNamespace
        self.model.args = SimpleNamespace(**DEFAULT_CFG_DICT)
        self.criterion = v8DetectionLoss(self.model)
        print(f"[{self.name}] 官方模型构建完成 nc={num_classes} "
              f"params={sum(p.numel() for p in self.model.parameters())}")

    def load(self, weights_path: str, device: str) -> None:
        if self.model is None:
            raise RuntimeError("必须先 build()")
        ckpt = torch.load(weights_path, map_location="cpu")
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if len(unexpected) or len(missing) > 10:
            raise RuntimeError(f"权重结构不匹配 missing={len(missing)} unexpected={len(unexpected)}")
        self.device = torch.device(device)
        self.model.to(self.device)
        self.criterion = v8DetectionLoss(self.model)
        print(f"[{self.name}] 权重加载 {weights_path} missing={len(missing)} unexpected={len(unexpected)}")

    def _prepare_batch(self, targets: List[Dict], img_h: int, img_w: int) -> Dict[str, torch.Tensor]:
        """构造官方 v8DetectionLoss 需要的 batch dict：batch_idx / cls / bboxes(归一化cxcywh)。"""
        bidx, cls, bboxes = [], [], []
        for local_i, t in enumerate(targets):
            for (x1, y1, x2, y2), c in zip(t["boxes"].numpy(), t["labels"].numpy()):
                bidx.append(local_i)
                cls.append(int(c))
                bboxes.append([(x1 + x2) / (2 * img_w), (y1 + y2) / (2 * img_h),
                               (x2 - x1) / img_w, (y2 - y1) / img_h])
        return {
            "batch_idx": torch.tensor(bidx, dtype=torch.int64, device=self.device),
            "cls": torch.tensor(cls, dtype=torch.float32, device=self.device),
            "bboxes": torch.tensor(bboxes, dtype=torch.float32, device=self.device).reshape(-1, 4),
        }

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        images = batch["images"].to(self.device)
        h, w = images.shape[-2:]
        official_batch = self._prepare_batch(batch["targets"], h, w)
        preds = self.model(images)
        loss, parts = self.criterion(preds, official_batch)
        scalar = loss.sum() if loss.ndim > 0 else loss
        return {"total": scalar, "box": float(parts["box_loss"].sum()),
                "cls": float(parts["cls_loss"].sum()), "dfl": float(parts["dfl_loss"].sum())}

    @torch.no_grad()
    def predict(self, image: Any, confidence: float = 0.25,
                iou: float = 0.45) -> List[Dict[str, Any]]:
        from benchmark.models.base.postprocess import decode_yolov8, prepare_input
        self.set_eval()
        h, w = image.shape[:2]
        tensor, scale, pad_x, pad_y = prepare_input(image, self.input_size)
        tensor = tensor.to(self.device)
        out = self.model(tensor)
        pred = out[0] if isinstance(out, (tuple, list)) else out
        return decode_yolov8(pred, self.strides, self.num_classes, confidence, iou,
                             self.input_size, scale, pad_x, pad_y, w, h)

    def validate(self, dataset, gt_json: Optional[str] = None,
                 conf: float = 0.001, iou: float = 0.65) -> Dict[str, float]:
        return super().validate(dataset, gt_json=gt_json, conf=conf, iou=iou)
