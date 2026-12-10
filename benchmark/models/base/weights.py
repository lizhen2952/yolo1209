#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""权重完整性：SHA256 计算、可选校验、来源记录。"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from typing import Optional


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_weights(path: str, expected_sha256: Optional[str] = None) -> str:
    """计算权重 SHA256；提供期望值时校验，不匹配直接报错。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"权重不存在: {path}")
    digest = sha256_file(path)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise ValueError(
            f"权重 SHA256 不匹配: 实际={digest} 期望={expected_sha256}"
        )
    return digest


def filter_state_dict(model, state: dict):
    """按模型当前形状过滤权重，跳过分类头等不匹配层。

    strict=False 只能忽略键缺失/多余，不能忽略同名张量形状不一致；
    加载 80 类官方权重到 5 类模型时，检测头维度必然不同，必须过滤。

    返回 (kept, skipped)，skipped 为 [(key, ckpt_shape, model_shape 或 None)]。
    """
    target = model.state_dict()
    kept, skipped = {}, []
    for k, v in state.items():
        if k in target and tuple(v.shape) == tuple(target[k].shape):
            kept[k] = v
        else:
            skipped.append((k, tuple(v.shape) if hasattr(v, "shape") else None,
                            tuple(target[k].shape) if k in target else None))
    return kept, skipped


def extract_state_dict(ckpt):
    """统一解析 checkpoint schema。

    兼容：
      1) 本项目 checkpoint：{"model_state_dict": ...}
      2) 官方预训练：{"model": ...}
      3) 常见封装：{"state_dict": ...}
      4) 纯 state_dict
    """
    if not isinstance(ckpt, dict):
        return ckpt
    for key in ("model_state_dict", "model", "state_dict", "ema"):
        v = ckpt.get(key)
        # 官方 ultralytics / yolov5 checkpoint 的 `model` 常是 nn.Module 实例
        if isinstance(v, torch.nn.Module):
            return v.state_dict()
        if isinstance(v, dict) and v and all(hasattr(t, "shape") for t in v.values()):
            return v
    return ckpt


def load_report(model, kept: dict) -> dict:
    """计算成功加载参数比例（按参数量，而非键数）。"""
    target = model.state_dict()
    total = sum(t.numel() for t in target.values())
    matched = sum(target[k].numel() for k in kept if k in target)
    return {
        "matched_params": int(matched),
        "total_params": int(total),
        "matched_ratio": round(matched / total, 4) if total else 0.0,
    }


def load_checkpoint(path: str, allow_unsafe: bool = False):
    """加载 checkpoint：默认只接受安全张量格式。

    官方 YOLOv5 等 checkpoint 需要 weights_only=False 才能恢复 nn.Module。
    只有调用方已用固定 SHA256 验证文件身份时，才允许显式设置
    allow_unsafe=True，避免对任意下载文件执行 pickle。
    """
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        if not allow_unsafe:
            raise RuntimeError(
                f"{path} requires unsafe pickle loading; verify a pinned SHA256 first"
            ) from exc
        print(f"[warn] {path} 含非张量元数据，回退 weights_only=False（仅限可信文件）")
        return torch.load(path, map_location="cpu", weights_only=False)
