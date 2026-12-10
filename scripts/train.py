#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""训练入口。

示例（本机 CPU 冒烟）:
    python scripts/train.py --model M1 --epochs 1 --batch 2 --limit 8
示例（云服务器）:
    python scripts/train.py --model M3 --epochs 50 --batch 16 --device cuda --amp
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/benchmark.yaml")
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--classes", default="configs/classes.json")
    ap.add_argument("--model", required=True, help="M1..M6 或模型名")
    ap.add_argument("--index", default=None, help="覆盖索引目录，默认按 dataset.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="只取前 N 张，用于冒烟")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    bench = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ds_cfg = yaml.safe_load(Path(args.dataset_config).read_text(encoding="utf-8"))
    classes = json.loads(Path(args.classes).read_text(encoding="utf-8"))

    model_cfg = next((m for m in bench["models"] if m["id"].lower() == args.model.lower()
                      or m["name"].lower() == args.model.lower()), None)
    if model_cfg is None:
        raise SystemExit(f"benchmark.yaml 中没有模型 {args.model}")

    index_root = Path(ds_cfg["index"]["root"])
    cur_file = index_root / "current.json"
    version = (json.loads(cur_file.read_text(encoding="utf-8"))["current"]
               if cur_file.exists() else ds_cfg["index"]["version"])
    index_dir = args.index or str(index_root / version)
    source_root = ds_cfg["source_root"]
    img_size = args.img_size or bench.get("input_size", [640, 640])[0]
    epochs = args.epochs or bench.get("epochs", 1)
    batch = args.batch or 4
    lr = args.lr or model_cfg.get("lr", 5e-4)

    set_seed(int(bench.get("seed", 42)))

    train_ds = UnifiedDetectionDataset(index_dir, "train", source_root,
                                       input_size=(img_size, img_size), max_items=args.limit)
    val_ds = UnifiedDetectionDataset(index_dir, "val", source_root,
                                     input_size=(img_size, img_size),
                                     max_items=args.limit or 64)

    backend_cls = get_backend(model_cfg["name"])
    backend = backend_cls({"input_size": (img_size, img_size),
                           "variant": model_cfg.get("variant", "m")})
    device = resolve_device(args.device)
    backend.build(len(classes["classes"]))
    backend.to(device)

    train_cfg = {
        "seed": int(bench.get("seed", 42)),
        "epochs": epochs,
        "batch_size": batch,
        "num_workers": args.workers,
        "grad_accum": args.grad_accum,
        "amp": args.amp,
        "lr": lr,
        "weight_decay": model_cfg.get("weight_decay", 5e-4),
        "optimizer": model_cfg.get("optimizer", "adamw"),
        "warmup_epochs": model_cfg.get("warmup_epochs", 1),
        "output_dir": args.out or f"runs/{model_cfg['name']}",
        "dataset_version": ds_cfg.get("dataset_version", "unknown"),
        "val_dataset": val_ds,
        "gt_json": f"data/exports/coco/instances_val.json",
    }
    summary = backend.train(train_ds, train_cfg)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
