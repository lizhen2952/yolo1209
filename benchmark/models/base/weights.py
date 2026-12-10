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


def pinned_sha(path: str) -> Optional[str]:
    """从权重同目录的 SHA256SUMS.txt 读取该文件的固定哈希。"""
    sums = Path(path).parent / "SHA256SUMS.txt"
    if not sums.exists():
        return None
    name = Path(path).name
    for line in sums.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] == name:
            return parts[0]
    return None


def load_checkpoint(path: str, expected_sha256: Optional[str] = None,
                    known_sha256: Optional[str] = None,
                    allow_unsafe: bool = False):
    """加载 checkpoint：优先安全张量格式，仅在哈希受信时允许 pickle。

    官方 YOLOv5 等 checkpoint 需要 weights_only=False 才能恢复 nn.Module。
    信任来源（按优先级）：
      1) 调用方显式传入 expected_sha256（配置项 weights_sha256）
      2) 同目录 SHA256SUMS.txt 中记录的哈希
    只有校验通过（或显式 allow_unsafe）才回退 weights_only=False，
    避免对任意下载文件执行 pickle。
    """
    digest = known_sha256 or sha256_file(path)
    pinned = expected_sha256 or pinned_sha(path)
    if pinned:
        if digest.lower() != pinned.lower():
            raise ValueError(f"权重 SHA256 不匹配: 实际={digest} 期望={pinned}")
        allow_unsafe = True

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        if not allow_unsafe:
            raise RuntimeError(
                f"{path} 需要 unsafe pickle 加载；请在同目录 SHA256SUMS.txt 中登记该文件哈希，"
                f"或在 benchmark.yaml 配置 weights_sha256"
            ) from exc
        print(f"[warn] {path} 含非张量元数据，SHA256 已受信，回退 weights_only=False")
        return torch.load(path, map_location="cpu", weights_only=False)
