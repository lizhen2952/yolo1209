#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""YOLOv8 / YOLO11 共享适配器逻辑（M2/M3）。

注意：这里共享的是"适配器代码"（数据转换、后处理、训练步调度），
网络结构与损失仍由各自官方 YAML / v8DetectionLoss 构建，两者不是同一个模型。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[3]
TP = ROOT / "third_party" / "ultralytics_pkg"

from benchmark.models.base.thirdparty import ensure_package  # noqa: E402

ensure_package("ultralytics", TP)  # 环境里可能有同名包（如其它仓库），必须校验来源

from ultralytics.nn.tasks import DetectionModel  # noqa: E402
from ultralytics.utils.loss import v8DetectionLoss  # noqa: E402

from benchmark.models.base.detector import DetectionBackend  # noqa: E402
from benchmark.models.base.weights import (  # noqa: E402
    extract_state_dict, filter_state_dict, load_checkpoint, load_report, verify_weights,
)


class YOLOv8FamilyBackend(DetectionBackend):
    """v8 系列公共实现；子类只提供 name/family/cfg_name。"""

    cfg_name = "yolov8"          # custom/<cfg_name><variant>.yaml
    family = "yolo8"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.criterion: Optional[Any] = None
        self.strides: List[int] = []
        self.variant = str(config.get("variant", "m")).lower()
        stem = type(self).__name__.replace("Backend", "").lower()  # yolov8 / yolo11
        self.name = f"{stem}{self.variant}"

    def _cfg_path(self) -> str:
        explicit = self.config.get("model_yaml")
        if explicit:
            return explicit
        return str(TP / f"ultralytics/cfg/models/custom/{self.cfg_name}{self.variant}.yaml")

    def _make_criterion(self):
        return v8DetectionLoss(self.model)

    def build(self, num_classes: int, pretrained: Optional[str] = None) -> None:
        cfg = self._cfg_path()
        if not Path(cfg).exists():
            raise FileNotFoundError(
                f"缺少官方模型配置 {cfg}；请从官方 cfg/models 复制为 "
                f"{self.cfg_name}{self.variant}.yaml（文件名决定 scale）。"
            )
        self.model = DetectionModel(cfg, nc=num_classes, verbose=False)
        self.num_classes = num_classes
        self.strides = [int(s) for s in self.model.model[-1].stride.tolist()]
        # 高层 Trainer 才会注入 args；这里显式提供，避免依赖 Trainer
        from types import SimpleNamespace

        from ultralytics.utils import DEFAULT_CFG_DICT
        self.model.args = SimpleNamespace(**DEFAULT_CFG_DICT)
        self.criterion = self._make_criterion()
        print(f"[{self.name}] 官方模型构建完成 nc={num_classes} "
              f"variant={self.variant} params={sum(p.numel() for p in self.model.parameters())}")

    def load(self, weights_path: str, device: str) -> None:
        if self.model is None:
            raise RuntimeError("必须先 build()")
        self.weights_sha256 = verify_weights(
            weights_path, self.config.get("weights_sha256"))
        ckpt = load_checkpoint(weights_path,
                               expected_sha256=self.config.get("weights_sha256"),
                               known_sha256=self.weights_sha256)
        state = extract_state_dict(ckpt)  # 兼容 model_state_dict / model / state_dict
        kept, skipped = filter_state_dict(self.model, state)  # 跳过分类头等形状不符层
        missing, unexpected = self.model.load_state_dict(kept, strict=False)
        if len(unexpected) > 0:
            raise RuntimeError(f"权重含模型不存在的键 unexpected={len(unexpected)}")
        rep = load_report(self.model, kept)
        if rep["matched_ratio"] < 0.5:
            raise RuntimeError(f"权重匹配比例过低 {rep['matched_ratio']}，检查权重与模型是否对应")
        self.device = torch.device(device)
        self.model.to(self.device)
        self.criterion = self._make_criterion()
        self.load_stats = {**rep, "skipped_by_shape": len(skipped),
                           "missing": len(missing), "unexpected": len(unexpected),
                           "sha256": self.weights_sha256}
        print(f"[{self.name}] 权重加载 sha256={self.weights_sha256[:12]}… "
              f"matched={rep['matched_ratio']:.2%} skipped={len(skipped)} "
              f"missing={len(missing)} unexpected={len(unexpected)}")
        return self.load_stats

    def _prepare_batch(self, targets: List[Dict], img_h: int, img_w: int) -> Dict[str, torch.Tensor]:
        """官方 v8DetectionLoss 需要 batch dict：batch_idx / cls / bboxes(归一化 cxcywh)。"""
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
            "bboxes": torch.tensor(bboxes, dtype=torch.float32,
                                   device=self.device).reshape(-1, 4),
        }

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        self.set_train()
        images = batch["images"].to(self.device)
        h, w = images.shape[-2:]
        official_batch = self._prepare_batch(batch["targets"], h, w)
        preds = self.model(images)
        loss, parts = self.criterion(preds, official_batch)
        scalar = loss.sum() if loss.ndim > 0 else loss
        return {"total": scalar,
                "box": float(parts["box_loss"].sum()),
                "cls": float(parts["cls_loss"].sum()),
                "dfl": float(parts["dfl_loss"].sum())}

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
        nms_type, sigma, method = self.nms_config()
        return decode_yolov8(pred, self.num_classes, confidence, iou,
                             scale, pad_x, pad_y, w, h,
                             nms_type=nms_type, sigma=sigma, method=method)

    def export(self, output_dir: str, format: str = "onnx") -> str:
        if format.lower() != "onnx":
            raise NotImplementedError(f"{self.name}: 仅支持 onnx，收到 {format}")
        from pathlib import Path as _P

        self.set_eval()
        out = _P(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{self.name}.onnx"
        dummy = torch.zeros(1, 3, *self.input_size, device=self.device)

        class _Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                y = self.m(x)
                return y[0] if isinstance(y, (tuple, list)) else y

        torch.onnx.export(
            _Wrap(self.model).to(self.device), dummy, str(path),
            opset_version=12, input_names=["images"], output_names=["preds"],
            dynamic_axes={"images": {0: "batch"}, "preds": {0: "batch"}},
        )
        return str(path)
