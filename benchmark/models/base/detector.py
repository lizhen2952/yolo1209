#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""六种模型共用的 DetectionBackend 接口。训练和推理接口分离。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch


class DetectionBackend(ABC):
    """模型适配器接口：各模型必须独立实现，不共用简化网络。"""

    name: str = "base"
    family: str = "base"
    variant: str = ""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model: Optional[torch.nn.Module] = None
        self.device = torch.device("cpu")

    @abstractmethod
    def build(self, num_classes: int, pretrained: Optional[str] = None) -> None:
        """构建官方/可信原生网络结构。不得用简化网络冒充。"""

    @abstractmethod
    def load(self, weights_path: str, device: str) -> None:
        """加载并校验权重（SHA256 + 结构键匹配）。"""

    @abstractmethod
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """单 batch 前向 + 损失 + 反向（由 Trainer 控制 optimizer）。"""

    @abstractmethod
    def predict(self, image: Any, confidence: float, iou: float) -> List[Dict[str, Any]]:
        """推理；返回 [{class_id, confidence, bbox_xyxy}]，坐标为原图像素。"""

    @abstractmethod
    def validate(self, dataset: Any) -> Dict[str, float]:
        """在统一 Dataset 上验证，返回统一指标字典。"""

    def export(self, output_dir: str, format: str = "onnx") -> str:
        raise NotImplementedError(f"{self.name}: export({format}) 未实现")

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def parameters(self):
        return self.model.parameters() if self.model is not None else iter(())

    def train(self) -> None:
        if self.model is not None:
            self.model.train()

    def eval(self) -> None:
        if self.model is not None:
            self.model.eval()
