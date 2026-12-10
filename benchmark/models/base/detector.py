#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""多种模型共用的 DetectionBackend 接口。

对外签名与开发文档一致：
    load(weights_path, device) / predict(image, conf, iou) /
    train(dataset, config) / validate(dataset) / export(output_dir, format) / unload()
内部另有 set_train()/set_eval() 控制 module 模式，避免与 train() 重名。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import torch


class DetectionBackend(ABC):
    name: str = "base"
    family: str = "base"
    variant: str = ""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model: Optional[torch.nn.Module] = None
        self.device = torch.device("cpu")
        self.num_classes: int = 0
        self.input_size = tuple(config.get("input_size", (640, 640)))

    # ---------- 构建 / 加载 ----------
    @abstractmethod
    def build(self, num_classes: int, pretrained: Optional[str] = None) -> None: ...

    @abstractmethod
    def load(self, weights_path: str, device: str) -> None: ...

    # ---------- 训练 ----------
    @abstractmethod
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """单 batch 前向 + 损失计算（不执行 backward；反向/AMP/梯度累积由 pipeline 控制）。"""

    def train(self, dataset, config: Dict[str, Any]) -> Dict[str, Any]:
        """高层训练入口（文档签名）。"""
        from benchmark.training.pipeline import run_training

        return run_training(self, dataset, config)

    def on_train_start(self, config: Dict[str, Any]) -> None:
        """Optional hook for backend-specific training setup."""

    def on_train_epoch_end(self, epoch: int) -> None:
        """Optional hook for backend-specific per-epoch updates."""

    # ---------- 推理 / 评测 ----------
    @abstractmethod
    def predict(self, image: Any, confidence: float = 0.25, iou: float = 0.45) -> List[Dict[str, Any]]:
        """原图推理，返回 [{class_id, confidence, bbox_xyxy}]，像素坐标。"""

    def validate(self, dataset, gt_json: Optional[str] = None,
                 conf: float = 0.001, iou: float = 0.65,
                 low_confidence_classes: Optional[List[int]] = None) -> Dict[str, Any]:
        """全量预测 + COCO 评测（不是逐 batch 平均）。"""
        from benchmark.evaluation.runner import evaluate_dataset

        return evaluate_dataset(self, dataset, gt_json=gt_json, conf=conf, iou=iou,
                                low_confidence_classes=low_confidence_classes)

    def export(self, output_dir: str, format: str = "onnx") -> str:
        raise NotImplementedError(f"{self.name}: export({format}) 未实现")

    def nms_config(self):
        """返回 (type, sigma, method)：type 为 hard | soft。"""
        c = self.config.get("nms") or {}
        nms_type = str(c.get("type", "hard")).lower()
        sigma = float(c.get("sigma", 0.5))
        method = str(c.get("method", "gaussian")).lower()
        if nms_type not in {"hard", "soft"}:
            raise ValueError(f"未知 NMS 类型: {nms_type}")
        if method not in {"gaussian", "linear"}:
            raise ValueError(f"未知 soft-NMS 方法: {method}")
        if sigma <= 0:
            raise ValueError(f"soft-NMS sigma 必须大于 0: {sigma}")
        return nms_type, sigma, method

    # ---------- 模式 / 资源 ----------
    def set_train(self) -> None:
        if self.model is not None:
            self.model.train()

    def set_eval(self) -> None:
        if self.model is not None:
            self.model.eval()

    def to(self, device) -> "DetectionBackend":
        self.device = torch.device(device)
        if self.model is not None:
            self.model.to(self.device)
        return self

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def parameters(self):
        return self.model.parameters() if self.model is not None else iter(())
