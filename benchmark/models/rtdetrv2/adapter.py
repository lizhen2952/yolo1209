#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M5 RT-DETRv2-R18vd：官方 lyuwenyu/RT-DETR 的 rtdetrv2_pytorch 实现。

使用官方 YAMLConfig 构建网络/HybridEncoder/Transformer Decoder/criterion，
保留 Hungarian Matching 与原始损失；不使用官方 Trainer/数据加载器。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[3]
TP = ROOT / "third_party" / "rtdetr_official" / "rtdetrv2_pytorch"
if str(TP) not in sys.path:
    sys.path.insert(0, str(TP))

from src.nn.arch import *  # noqa: F401,F403  (触发官方 @register)
from src.core import YAMLConfig  # noqa: E402

from benchmark.models.base.detector import DetectionBackend  # noqa: E402


class RTDETRv2Backend(DetectionBackend):
    name = "rtdetrv2_r18vd"
    family = "rtdetrv2"
    variant = "r18vd"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.cfg = None
        self.criterion = None

    def build(self, num_classes: int, pretrained: Optional[str] = None) -> None:
        cfg_path = self.config.get(
            "config_yaml",
            str(TP / "configs/rtdetrv2/rtdetrv2_r18vd_120e_coco.yml"),
        )
        # 结构构建不下载权重：pretrained=False（权重由 load() 显式注入）
        self.cfg = YAMLConfig(
            cfg_path,
            PResNet={"depth": 18, "pretrained": False},
            num_classes=num_classes,
        )
        self.model = self.cfg.model
        self.criterion = self.cfg.criterion
        print(f"[{self.name}] 官方模型构建完成 nc={num_classes} "
              f"params={sum(p.numel() for p in self.model.parameters())}")

    def load(self, weights_path: str, device: str) -> None:
        ckpt = torch.load(weights_path, map_location="cpu")
        state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if len(unexpected) or len(missing) > 20:
            raise RuntimeError(f"权重结构不匹配 missing={len(missing)} unexpected={len(unexpected)}")
        self.device = torch.device(device)
        self.model.to(self.device)
        print(f"[{self.name}] 权重加载 missing={len(missing)} unexpected={len(unexpected)}")

    def _targets(self, targets: List[Dict], img_h: int, img_w: int) -> List[Dict[str, torch.Tensor]]:
        out = []
        for t in targets:
            boxes = t["boxes"].numpy().copy()
            x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
            cx, cy = (x1 + x2) / (2 * img_w), (y1 + y2) / (2 * img_h)
            w, h = (x2 - x1) / img_w, (y2 - y1) / img_h
            out.append({
                "boxes": torch.from_numpy(
                    torch.stack([torch.from_numpy(cx), torch.from_numpy(cy),
                                 torch.from_numpy(w), torch.from_numpy(h)], dim=1).numpy()
                ).float().to(self.device),
                "labels": t["labels"].long().to(self.device),
            })
        return out

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        images = batch["images"].to(self.device)
        h, w = images.shape[-2:]
        tgts = self._targets(batch["targets"], h, w)
        outputs = self.model(images, tgts)  # 官方 CDN 去噪需要 targets
        losses = self.criterion(outputs, tgts)
        total = sum(v for v in losses.values() if torch.is_tensor(v))
        total.backward()
        parts = {k: float(v.detach()) for k, v in losses.items() if torch.is_tensor(v) and v.ndim == 0}
        parts["total"] = float(total.detach())
        return parts

    @torch.no_grad()
    def predict(self, image: Any, confidence: float, iou: float) -> List[Dict[str, Any]]:
        raise NotImplementedError("M5 推理解码待接入")

    def validate(self, dataset: Any) -> Dict[str, float]:
        raise NotImplementedError("M5 评测待接入 COCOEvaluator")
