#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""训练入口。

冒烟（随机初始化，CPU）:
    python scripts/train.py --model M1 --epochs 1 --batch 2 --limit 4 --quick-val-limit 4 --allow-random-init
正式（云服务器，预训练微调）:
    python scripts/train.py --model M6 --epochs 50 --batch 16 --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.data.unified_dataset import UnifiedDetectionDataset  # noqa: E402
from benchmark.models.registry import get_backend  # noqa: E402
from benchmark.training.pipeline import set_seed  # noqa: E402


def resolve_device(device: str) -> str:
    import torch
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def resolve_index(ds_cfg: dict, override: str | None) -> Path:
    root = Path(ds_cfg["index"]["root"])
    if override:
        return Path(override)
    cur = root / "current.json"
    version = (json.loads(cur.read_text(encoding="utf-8"))["current"]
               if cur.exists() else ds_cfg["index"]["version"])
    return root / version


def make_backend_config(model_cfg: dict, bench: dict, img_size: int,
                        weights_sha256: str | None) -> dict:
    ev_cfg = bench.get("evaluation") or {}
    return {
        "input_size": (img_size, img_size),
        "variant": model_cfg.get("variant", "s"),
        "weights_sha256": weights_sha256,
        "nms": ev_cfg.get("nms"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/benchmark.yaml")
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--classes", default="configs/classes.json")
    ap.add_argument("--model", required=True, help="M1..M6 或模型名")
    ap.add_argument("--index", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--amp", action="store_true", default=None,
                    help="不指定则继承 YAML 的 amp")
    ap.add_argument("--no-amp", action="store_true", help="强制关闭 AMP")
    ap.add_argument("--limit", type=int, default=None, help="仅训练集取前 N 张（冒烟）")
    ap.add_argument("--quick-val-limit", type=int, default=None,
                    help="仅验证集取前 N 张（冒烟）；默认完整 val")
    ap.add_argument("--allow-random-init", action="store_true",
                    help="找不到预训练权重时允许随机初始化（仅冒烟）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    bench = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ds_cfg = yaml.safe_load(Path(args.dataset_config).read_text(encoding="utf-8"))
    classes = json.loads(Path(args.classes).read_text(encoding="utf-8"))
    ev_cfg = bench.get("evaluation") or {}

    model_cfg = next((m for m in bench["models"]
                      if m["id"].lower() == args.model.lower()
                      or m["name"].lower() == args.model.lower()), None)
    if model_cfg is None:
        raise SystemExit(f"benchmark.yaml 中没有模型 {args.model}")

    index_dir = resolve_index(ds_cfg, args.index)
    version = Path(index_dir).name
    source_root = ds_cfg["source_root"]
    img_size = args.img_size or bench.get("input_size", [640, 640])[0]
    epochs = args.epochs or bench.get("epochs", 1)
    batch = args.batch or 4
    lr = args.lr or model_cfg.get("lr", 5e-4)
    grad_accum = args.grad_accum or int(bench.get("grad_accum", 1))

    amp_yaml = bool(bench.get("amp", False))
    amp = False if args.no_amp else (amp_yaml if args.amp is None else args.amp)

    set_seed(int(bench.get("seed", 42)))

    train_ds = UnifiedDetectionDataset(index_dir, "train", source_root,
                                       input_size=(img_size, img_size), max_items=args.limit)
    val_ds = UnifiedDetectionDataset(index_dir, "val", source_root,
                                     input_size=(img_size, img_size),
                                     max_items=args.quick_val_limit)

    backend_cls = get_backend(model_cfg["name"])
    backend = backend_cls(make_backend_config(
        model_cfg, bench, img_size, model_cfg.get("weights_sha256")))
    device = resolve_device(args.device)
    backend.build(len(classes["classes"]))
    backend.to(device)

    # 预训练权重：必须显式加载并记录匹配比例；找不到时默认报错
    weights = model_cfg.get("weights")
    weights_load = None
    if weights:
        wpath = Path(weights)
        if not wpath.is_absolute():  # 相对项目根，避免受运行目录影响
            wpath = Path(__file__).resolve().parents[1] / wpath
        if wpath.exists():
            weights_load = backend.load(str(wpath), device)
        elif args.allow_random_init:
            print(f"[warn] 权重 {wpath} 不存在，按 --allow-random-init 随机初始化")
            weights_load = {"status": "random_init", "reason": "weights not found"}
        else:
            raise SystemExit(
                f"预训练权重不存在: {wpath}\n"
                f"请先下载官方权重，或仅做冒烟时加 --allow-random-init。"
            )

    gt_json = f"data/exports/coco/{version}/instances_val.json"
    train_cfg = {
        "seed": int(bench.get("seed", 42)),
        "epochs": epochs,
        "batch_size": batch,
        "num_workers": args.workers,
        "grad_accum": grad_accum,
        "amp": amp,
        "lr": lr,
        "weight_decay": model_cfg.get("weight_decay", 5e-4),
        "optimizer": model_cfg.get("optimizer", "adamw"),
        "warmup_epochs": model_cfg.get("warmup_epochs", 1),
        "output_dir": args.out or f"runs/{model_cfg['name']}",
        "dataset_version": ds_cfg.get("dataset_version", "unknown"),
        "index_version": version,
        "val_conf": float(ev_cfg.get("val_conf", 0.001)),
        "val_iou": float(ev_cfg.get("val_iou", 0.65)),
        "val_dataset": val_ds,
        "gt_json": gt_json,
        "weights": str(wpath) if weights else None,
        "weights_load": weights_load,
        "_snapshot": {
            "benchmark_model": model_cfg,
            "benchmark_global": {k: v for k, v in bench.items() if k != "models"},
            "dataset": ds_cfg,
            "index_dir": str(index_dir),
            "gt_json": gt_json,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
        },
    }
    summary = backend.train(train_ds, train_cfg)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
