#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""训练管线：统一 seed、checkpoint、AMP、梯度累积；不绑定任何模型实现。"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from benchmark.models.base.detector import DetectionBackend


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path: str, backend: DetectionBackend, epoch: int,
                    metrics: Dict, extra: Optional[Dict] = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "model_name": backend.name,
        "family": backend.family,
        "variant": backend.variant,
        "metrics": metrics,
        "model_state_dict": backend.model.state_dict() if backend.model is not None else {},
    }
    if extra:
        state.update(extra)
    torch.save(state, p)


def build_loader(dataset, batch_size: int, num_workers: int, shuffle: bool, seed: int):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def train_one_epoch(backend: DetectionBackend, loader: DataLoader, optimizer,
                    device: torch.device, grad_accum: int = 1,
                    amp: bool = False) -> Dict[str, float]:
    backend.train()
    total_loss = 0.0
    n = 0
    scaler = torch.cuda.amp.GradScaler(enabled=amp and device.type == "cuda")
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(loader):
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            losses = backend.train_step(batch)
        loss = losses["total"]
        scaler.scale(loss / grad_accum).backward()
        if (i + 1) % grad_accum == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach())
        n += 1
    return {"train_loss": total_loss / max(n, 1)}


@torch.no_grad()
def evaluate(backend: DetectionBackend, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    backend.eval()
    vals = []
    for batch in loader:
        r = backend.validate(batch["targets"])
        vals.append(r)
    if not vals:
        return {}
    keys = vals[0].keys()
    return {k: float(np.mean([v[k] for v in vals])) for k in keys}
