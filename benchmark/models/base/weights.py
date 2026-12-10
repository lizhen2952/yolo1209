#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""权重完整性：SHA256 计算、可选校验、来源记录。"""
from __future__ import annotations

import hashlib
from pathlib import Path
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
