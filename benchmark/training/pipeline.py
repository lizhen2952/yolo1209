#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""训练管线：seed / optimizer / scheduler / AMP / 梯度累积 / OOM 降 batch / 实验记录。"""
from __future__ import annotations

import csv
import json
import os
import random
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model, name: str = "adamw", lr: float = 0.001,
                    weight_decay: float = 0.0005, momentum: float = 0.9):
    params = [p for p in model.parameters() if p.requires_grad]
    if name.lower() == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum,
                               weight_decay=weight_decay, nesterov=True)
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def build_scheduler(optimizer, epochs: int, warmup_epochs: int = 1):
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

    if epochs <= 1:
        return None
    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=max(1, warmup_epochs))
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    return SequentialLR(optimizer, [warmup, cosine], milestones=[max(1, warmup_epochs)])


def build_loader(dataset, batch_size: int, num_workers: int, shuffle: bool, seed: int):
    from benchmark.data.unified_dataset import collate_fn

    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        generator=generator, collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def reduce_batch_for_oom(batch_size: int, grad_accum: int) -> tuple[int, int]:
    """减半 batch，同时放大梯度累积以保持有效 batch。"""
    new_batch = max(1, batch_size // 2)
    factor = max(1, batch_size // new_batch)
    return new_batch, max(1, grad_accum * factor)


def save_checkpoint(path: str, backend, epoch: int, metrics: Dict,
                    extra: Optional[Dict] = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch, "model_name": backend.name, "family": backend.family,
        "variant": backend.variant, "metrics": metrics,
        "model_state_dict": backend.model.state_dict() if backend.model is not None else {},
    }
    if extra:
        state.update(extra)
    torch.save(state, p)


def train_one_epoch(backend, loader, optimizer, device, grad_accum: int = 1,
                    amp: bool = False, epoch: int = 0, log_every: int = 20) -> Dict[str, float]:
    backend.set_train()
    totals: Dict[str, float] = {}
    n = 0
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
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
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + float(v)
        n += 1
        if log_every and (i + 1) % log_every == 0:
            print(f"  epoch {epoch} iter {i + 1}/{len(loader)} total={float(loss.detach()):.4f}")
    # 尾部：epoch 内不足一个累积窗口时补一次 step，避免梯度被下轮清空
    if len(loader) % grad_accum != 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    return {k: v / max(n, 1) for k, v in totals.items()}


def _env_info(dataset_version: str, backend) -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "unknown"
    return {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_version": dataset_version,
        "git_commit": commit,
        "model": backend.name,
        "device": str(backend.device),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "pid": os.getpid(),
    }


def run_training(backend, train_dataset, config: Dict[str, Any]) -> Dict[str, Any]:
    seed = int(config.get("seed", 42))
    epochs = int(config.get("epochs", 1))
    batch_size = int(config.get("batch_size", 2))
    num_workers = int(config.get("num_workers", 0))
    grad_accum = int(config.get("grad_accum", 1))
    amp = bool(config.get("amp", False))
    lr = float(config.get("lr", 1e-3))
    weight_decay = float(config.get("weight_decay", 5e-4))
    opt_name = config.get("optimizer", "adamw")
    out_dir = Path(config.get("output_dir", f"runs/{backend.name}"))
    val_dataset = config.get("val_dataset")
    gt_json = config.get("gt_json")

    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = backend.device
    backend.on_train_start(config)

    optimizer = build_optimizer(backend.model, opt_name, lr, weight_decay)
    scheduler = build_scheduler(optimizer, epochs, int(config.get("warmup_epochs", 1)))

    env = _env_info(str(config.get("dataset_version", "unknown")), backend)
    env.update({
        "amp_requested": amp,
        "amp_effective": bool(amp and device.type == "cuda"),
        "optimizer": opt_name,
        "lr": lr,
        "weight_decay": weight_decay,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch": batch_size * grad_accum,
        "num_workers": num_workers,
        "input_size": list(backend.input_size),
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset) if val_dataset is not None else 0,
        "gt_json": gt_json,
        "weights": config.get("weights"),
        "weights_load": config.get("weights_load"),
        "config_snapshot": config.get("_snapshot", {}),
    })
    (out_dir / "env.json").write_text(json.dumps(env, ensure_ascii=False, indent=2),
                                      encoding="utf-8")

    metrics_path = out_dir / "metrics.csv"
    best_score = -1.0
    history = []
    current_batch_size = batch_size

    for epoch in range(epochs):
        bs = current_batch_size
        while True:
            loader = build_loader(train_dataset, bs, num_workers, True, seed + epoch)
            try:
                train_metrics = train_one_epoch(backend, loader, optimizer, device,
                                                grad_accum, amp, epoch)
                break
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or bs <= 1:
                    raise
                prev = bs
                bs = max(1, bs // 2)
                grad_accum = max(1, grad_accum * (prev // bs)) if bs else grad_accum
                current_batch_size = bs
                env.update({
                    "batch_size": bs,
                    "grad_accum": grad_accum,
                    "effective_batch": bs * grad_accum,
                })
                (out_dir / "env.json").write_text(
                    json.dumps(env, ensure_ascii=False, indent=2),
                    encoding="utf-8")
                print(f"[OOM] batch_size {prev}->{bs}，grad_accum -> {grad_accum} "
                      f"(有效 batch 保持 {bs * grad_accum})")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        backend.on_train_epoch_end(epoch)
        row: Dict[str, Any] = {"epoch": epoch + 1, **train_metrics}
        if val_dataset is not None:
            val_metrics = backend.validate(val_dataset, gt_json=gt_json,
                                           conf=float(config.get("val_conf", 0.001)),
                                           iou=float(config.get("val_iou", 0.65)))
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            score = val_metrics.get("mAP50_95", -1.0)
        else:
            score = -float(train_metrics.get("total", 0.0))

        if scheduler is not None:
            scheduler.step()
            row["lr"] = optimizer.param_groups[0]["lr"]

        history.append(row)
        with metrics_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=sorted({k for r in history for k in r}))
            writer.writeheader()
            writer.writerows(history)

        if score is not None and score > best_score:
            best_score = score
            save_checkpoint(str(out_dir / "best.pt"), backend, epoch + 1, row,
                            extra={"env": env})

        shown = " ".join(f"{k}={v:.4f}" for k, v in row.items()
                         if isinstance(v, float) and (k == "total" or k.startswith("val_mAP")))
        print(f"[epoch {epoch + 1}/{epochs}] {shown}")

    summary = {"output_dir": str(out_dir), "best_score": best_score,
               "epochs": epochs, "final": history[-1] if history else {}, "env": env}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    return summary
