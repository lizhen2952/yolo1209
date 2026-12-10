#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""推理后处理公共件：letterbox 输入、NMS、坐标还原。"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch

from benchmark.data.transforms import letterbox, normalize_image


def prepare_input(image_bgr: np.ndarray, input_size: Tuple[int, int]):
    """原图 -> (1,3,H,W) tensor + 逆变换参数。"""
    img, _, scale, pad_x, pad_y = letterbox(image_bgr, np.zeros((0, 4), dtype=np.float32), input_size)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return normalize_image(rgb).unsqueeze(0), scale, pad_x, pad_y


def xywh2xyxy(b: torch.Tensor) -> torch.Tensor:
    x, y, w, h = b.unbind(-1)
    return torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dim=-1)


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou: float) -> torch.Tensor:
    """按类别的 batched NMS，boxes 为 xyxy。"""
    from torchvision.ops import batched_nms

    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.long)
    return batched_nms(boxes, scores, torch.zeros_like(scores, dtype=torch.long), iou)


def restore(boxes: torch.Tensor, scale: float, pad_x: float, pad_y: float,
            orig_w: int, orig_h: int) -> torch.Tensor:
    b = boxes.clone().float()
    b[:, [0, 2]] = (b[:, [0, 2]] - pad_x) / scale
    b[:, [1, 3]] = (b[:, [1, 3]] - pad_y) / scale
    b[:, [0, 2]] = b[:, [0, 2]].clamp(0, orig_w)
    b[:, [1, 3]] = b[:, [1, 3]].clamp(0, orig_h)
    return b


def to_results(boxes: torch.Tensor, scores: torch.Tensor,
               labels: torch.Tensor) -> List[Dict[str, Any]]:
    out = []
    for (x1, y1, x2, y2), s, c in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
        if x2 <= x1 or y2 <= y1:
            continue
        out.append({"class_id": int(c), "confidence": float(s),
                    "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)]})
    return out


def decode_yolov5(pred: torch.Tensor, nc: int, conf: float, iou: float,
                  scale: float, pad_x: float, pad_y: float,
                  orig_w: int, orig_h: int) -> List[Dict[str, Any]]:
    """官方 YOLOv5 eval 输出：(1, anchors*(5+nc), 4+1+nc)，xywh 已是输入像素。"""
    p = pred[0]
    if p.shape[0] == 5 + nc:
        p = p.transpose(0, 1)
    boxes_xywh = p[:, :4]
    obj = p[:, 4]
    cls_scores, cls_idx = p[:, 5:5 + nc].max(dim=1)
    scores = obj * cls_scores
    keep = scores > conf
    if keep.sum() == 0:
        return []
    b = xywh2xyxy(boxes_xywh[keep])
    s = scores[keep]
    c = cls_idx[keep]
    from torchvision.ops import batched_nms
    i = batched_nms(b, s, c, iou)
    b, s, c = b[i], s[i], c[i]
    b = restore(b, scale, pad_x, pad_y, orig_w, orig_h)
    return to_results(b, s, c)


def decode_yolov8(pred: torch.Tensor, strides, nc: int, conf: float, iou: float,
                  input_size: Tuple[int, int],
                  scale: float, pad_x: float, pad_y: float,
                  orig_w: int, orig_h: int) -> List[Dict[str, Any]]:
    """YOLOv8/YOLO11 eval 输出：(1, 4+nc, N)，前 4 为 ltrb 距离（输入像素）。"""
    p = pred[0].transpose(0, 1)  # (N, 4+nc)
    dist = p[:, :4]
    scores_all = p[:, 4:4 + nc]
    scores, cls = scores_all.max(dim=1)
    keep = scores > conf
    if keep.sum() == 0:
        return []

    # anchors：按 stride 生成网格中心
    anchor_parts = []
    tw, th = input_size
    feat_sizes = [(int(th / s), int(tw / s)) for s in strides]
    for (h, w), s in zip(feat_sizes, strides):
        ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        pts = torch.stack([(xs + 0.5) * s, (ys + 0.5) * s], dim=-1).reshape(-1, 2)
        anchor_parts.append(pts)
    anchors = torch.cat(anchor_parts, 0)[:dist.shape[0]]

    lt, rb = dist[:, :2], dist[:, 2:]
    boxes = torch.cat([anchors - lt, anchors + rb], 1)[keep]
    s, c = scores[keep], cls[keep]
    from torchvision.ops import batched_nms
    i = batched_nms(boxes, s, c, iou)
    boxes, s, c = boxes[i], s[i], c[i]
    boxes = restore(boxes, scale, pad_x, pad_y, orig_w, orig_h)
    return to_results(boxes, s, c)


def decode_detr(logits: torch.Tensor, boxes_cxcywh: torch.Tensor, nc: int,
                conf: float, input_size: Tuple[int, int],
                scale: float, pad_x: float, pad_y: float,
                orig_w: int, orig_h: int) -> List[Dict[str, Any]]:
    """DETR 系（RT-DETRv2 / RF-DETR）：归一化 cxcywh + sigmoid logits，无 NMS。"""
    scores_all = logits[0][:, :nc].sigmoid()
    scores, cls = scores_all.max(dim=1)
    keep = scores > conf
    if keep.sum() == 0:
        return []
    b = boxes_cxcywh[0][keep]
    cx, cy, w, h = b.unbind(-1)
    tw, th = input_size
    boxes = torch.stack([(cx - w / 2) * tw, (cy - h / 2) * th,
                         (cx + w / 2) * tw, (cy + h / 2) * th], dim=-1)
    boxes = restore(boxes, scale, pad_x, pad_y, orig_w, orig_h)
    return to_results(boxes, scores[keep], cls[keep])
