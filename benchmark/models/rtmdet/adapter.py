#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M4 RTMDet-Tiny：OpenMMLab mmdet 官方实现适配器。

状态：源码已接入（third_party/mmdet_pkg，mmdet 3.3.0），但本机缺少完整 mmcv
（mmcv-lite 无 mmcv._ext，且无匹配 wheel / C++ 编译器），build() 会明确报错。
在具备完整 mmcv 的训练环境（云服务器）中，本适配器使用官方 build_detector 构建
CSPNeXt + CSPNeXt PA-FPN + 解耦头，保留官方 loss/标签分配。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[3]
TP = ROOT / "third_party" / "mmdet_pkg"
if str(TP) not in sys.path:
    sys.path.insert(0, str(TP))

from benchmark.models.base.detector import DetectionBackend  # noqa: E402


class RTMDetBackend(DetectionBackend):
    name = "rtmdet_tiny"
    family = "rtmdet"
    variant = "tiny"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.criterion = None

    def build(self, num_classes: int, pretrained: Optional[str] = None) -> None:
        try:
            from mmdet.models import build_detector
        except ImportError as exc:
            raise RuntimeError(
                "RTMDet-Tiny 需要完整 mmcv（含 mmcv._ext 编译扩展）。"
                "本机仅 mmcv-lite，无法导入 mmdet；请在云服务器安装与 CUDA/Torch "
                "匹配的完整 mmcv 后重试。未伪造模型支持。"
            ) from exc

        cfg_path = self.config.get(
            "config_py",
            str(TP / "mmdet/.mim/configs/rtmdet/rtmdet_tiny_8xb32-300e_coco.py"),
        )
        from mmengine.config import Config
        cfg = Config.fromfile(cfg_path)
        cfg.model.bbox_head.num_classes = num_classes
        if pretrained:
            cfg.model.backbone.init_cfg = dict(type="Pretrained", checkpoint=pretrained)
        self.model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
        print(f"[{self.name}] 官方模型构建完成 nc={num_classes} "
              f"params={sum(p.numel() for p in self.model.parameters())}")

    def load(self, weights_path: str, device: str) -> None:
        from mmengine.runner import load_checkpoint
        load_checkpoint(self.model, weights_path, map_location="cpu")
        self.device = torch.device(device)
        self.model.to(self.device)

    def _prepare_targets(self, targets: List[Dict], img_h: int, img_w: int) -> List[Dict[str, Any]]:
        out = []
        for t in targets:
            boxes = t["boxes"].numpy().copy()
            out.append({
                "bboxes": boxes,
                "labels": t["labels"].numpy().copy(),
                "bboxes_ignore": boxes[:0],
                "labels_ignore": t["labels"].numpy()[:0],
            })
        return out

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        imgs = batch["images"].to(self.device)
        # mmdet 官方要求 data_samples 含 metainfo；此接口在完整 mmcv 环境验证时补齐
        raise NotImplementedError(
            "RTMDet train_step 需在完整 mmcv 环境验证官方 forward_train 的 data_sample 结构；"
            "本机缺少 mmcv._ext，未验证，不冒充已支持。"
        )

    @torch.no_grad()
    def predict(self, image: Any, confidence: float, iou: float) -> List[Dict[str, Any]]:
        raise NotImplementedError("M4 推理解码待接入")

    def validate(self, dataset: Any) -> Dict[str, float]:
        raise NotImplementedError("M4 评测待接入 COCOEvaluator")
