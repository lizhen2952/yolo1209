#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""图像与 bbox 同步变换。bbox 一律为原图像素 xyxy。"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch


def letterbox(
    image: np.ndarray,
    boxes: np.ndarray,
    target_size: Tuple[int, int],
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """等比缩放 + 居中填充，返回变换后的图、框与逆变换参数。"""
    h, w = image.shape[:2]
    tw, th = int(target_size[0]), int(target_size[1])
    scale = min(tw / w, th / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (tw - new_w) / 2.0, (th - new_h) / 2.0
    x1, y1 = int(round(pad_x)), int(round(pad_y))
    out = np.full((th, tw, 3), color, dtype=resized.dtype)
    out[y1:y1 + new_h, x1:x1 + new_w] = resized

    if boxes.size:
        b = boxes.copy()
        b[:, [0, 2]] = b[:, [0, 2]] * scale + pad_x
        b[:, [1, 3]] = b[:, [1, 3]] * scale + pad_y
        b[:, 0::2] = np.clip(b[:, 0::2], 0, tw)
        b[:, 1::2] = np.clip(b[:, 1::2], 0, th)
        boxes = b
    return out, boxes, scale, pad_x, pad_y


def restore_boxes(boxes: np.ndarray, scale: float, pad_x: float, pad_y: float) -> np.ndarray:
    """letterbox 坐标还原到原图像素坐标。"""
    b = np.asarray(boxes, dtype=np.float64).copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - pad_x) / scale
    b[:, [1, 3]] = (b[:, [1, 3]] - pad_y) / scale
    return b


def normalize_image(image_rgb: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(image_rgb.transpose(2, 0, 1).copy()).float().div_(255.0)
    return t.contiguous()
