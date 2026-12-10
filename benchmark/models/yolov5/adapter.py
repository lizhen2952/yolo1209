#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""M1 YOLOv5 适配器：官方 v7.0 原生网络 + 原生 ComputeLoss / anchor 匹配。

禁止使用 ultralytics Python 包 / Trainer / CLI。official 源码以 third_party 形式
只作为原生 PyTorch 模块加载，训练循环由 benchmark/training 控制。
变体由 config['variant'] 决定（默认 m，可切 l）。
"""
from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[3]
TP = ROOT / "third_party" / "yolov5_pkg"

from benchmark.models.base.thirdparty import ensure_package  # noqa: E402

ensure_package("yolov5", TP)  # 确保用 third_party 内官方源码，而非环境同名包

from yolov5.models.yolo import Model  # noqa: E402
from yolov5.utils.loss import ComputeLoss  # noqa: E402

from benchmark.models.base.detector import DetectionBackend  # noqa: E402
from benchmark.models.base.weights import (  # noqa: E402
    extract_state_dict, filter_state_dict, load_checkpoint, load_report, verify_weights,
)


@contextmanager
def legacy_yolov5_modules():
    """官方 yolov5 checkpoint 的 pickle 使用旧式 `models.xxx` 类路径。

    仅在该次反序列化期间临时加入 yolov5 包目录，结束后移除路径并清理
    由它引入的顶层 models/utils 模块，避免污染其它模型的命名空间。
    """
    p = str(TP / "yolov5")
    sys.path.insert(0, p)
    try:
        yield
    finally:
        while p in sys.path:
            sys.path.remove(p)
        for name in list(sys.modules):
            if name != "models" and not name.startswith(("models.", "utils.")) and name != "utils":
                continue
            f = str(getattr(sys.modules[name], "__file__", "") or "").replace("\\", "/")
            if "yolov5" in f:
                del sys.modules[name]


class YOLOv5Backend(DetectionBackend):
    name = "yolov5"
    family = "yolo5"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.criterion: Optional[ComputeLoss] = None
        self.stride = None
        self.variant = str(config.get("variant", "m")).lower()
        self.name = f"yolov5{self.variant}"

    def _cfg_path(self) -> str:
        explicit = self.config.get("model_yaml")
        if explicit:
            return explicit
        return str(TP / "yolov5" / "models" / f"yolov5{self.variant}.yaml")

    def build(self, num_classes: int, pretrained: Optional[str] = None) -> None:
        cfg = self._cfg_path()
        if not Path(cfg).exists():
            raise FileNotFoundError(f"缺少官方模型配置: {cfg}")
        self.model = Model(cfg, nc=num_classes)
        self.num_classes = num_classes
        # 官方 ComputeLoss 依赖 model.hyp；用官方 hyp（低增强配置）
        hyp_path = self.config.get(
            "hyp", str(TP / "yolov5" / "data" / "hyps" / "hyp.scratch-low.yaml"))
        import yaml
        with open(hyp_path, "r", encoding="utf-8") as f:
            self.model.hyp = yaml.safe_load(f)
        self.criterion = ComputeLoss(self.model)
        print(f"[{self.name}] 官方模型构建完成 nc={num_classes} "
              f"variant={self.variant} params={sum(p.numel() for p in self.model.parameters())}")

    def load(self, weights_path: str, device: str) -> None:
        if self.model is None:
            raise RuntimeError("必须先 build()")
        self.weights_sha256 = verify_weights(
            weights_path, self.config.get("weights_sha256"))
        with legacy_yolov5_modules():
            ckpt = load_checkpoint(weights_path,
                               expected_sha256=self.config.get("weights_sha256"),
                               known_sha256=self.weights_sha256)
        state = extract_state_dict(ckpt)  # 兼容 model_state_dict / model / state_dict
        kept, skipped = filter_state_dict(self.model, state)  # 跳过分类头等形状不符层
        missing, unexpected = self.model.load_state_dict(kept, strict=False)
        if len(unexpected) > 0:
            raise RuntimeError(f"权重含模型不存在的键 unexpected={len(unexpected)}")
        # 分类头/anchor buffer 因 nc 不同必然缺失；是否“大量层未加载”由匹配比例判定
        rep = load_report(self.model, kept)
        if rep["matched_ratio"] < 0.5:
            raise RuntimeError(f"权重匹配比例过低 {rep['matched_ratio']}，检查权重与模型是否对应")
        self.device = torch.device(device)
        self.model.to(self.device)
        self.load_stats = {**rep, "skipped_by_shape": len(skipped),
                           "missing": len(missing), "unexpected": len(unexpected),
                           "sha256": self.weights_sha256}
        print(f"[{self.name}] 权重加载 sha256={self.weights_sha256[:12]}… "
              f"matched={rep['matched_ratio']:.2%} skipped={len(skipped)} "
              f"missing={len(missing)} unexpected={len(unexpected)}")
        return self.load_stats

    def _prepare_targets(self, targets: List[Dict], img_h: int, img_w: int) -> torch.Tensor:
        """统一 xyxy 像素框 -> 官方 targets [batch_i, cls, cx, cy, w, h]（归一化）。"""
        rows = []
        for local_i, t in enumerate(targets):
            for (x1, y1, x2, y2), cls in zip(t["boxes"].numpy(), t["labels"].numpy()):
                cx, cy = (x1 + x2) / (2 * img_w), (y1 + y2) / (2 * img_h)
                w, h = (x2 - x1) / img_w, (y2 - y1) / img_h
                rows.append([local_i, int(cls), cx, cy, w, h])
        if not rows:
            return torch.zeros((0, 6), device=self.device)
        return torch.tensor(rows, dtype=torch.float32, device=self.device)

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        self.set_train()
        images = batch["images"].to(self.device)
        h, w = images.shape[-2:]
        tgts = self._prepare_targets(batch["targets"], h, w)
        preds = self.model(images)
        total, parts = self.criterion(preds, tgts)  # 官方返回 (loss*bs, [box,obj,cls])
        return {"total": total,
                "box": float(parts[0]),
                "obj": float(parts[1]),
                "cls": float(parts[2])}

    @torch.no_grad()
    def predict(self, image: Any, confidence: float = 0.25,
                iou: float = 0.45) -> List[Dict[str, Any]]:
        from benchmark.models.base.postprocess import decode_yolov5, prepare_input
        self.set_eval()
        h, w = image.shape[:2]
        tensor, scale, pad_x, pad_y = prepare_input(image, self.input_size)
        tensor = tensor.to(self.device)
        pred = self.model(tensor)[0]
        nms_type, sigma, method = self.nms_config()
        return decode_yolov5(pred, self.num_classes, confidence, iou,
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
