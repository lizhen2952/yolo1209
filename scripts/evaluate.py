#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""独立评测入口：加载权重，在指定 split 上跑 COCO AP。

    python scripts/evaluate.py --model M1 --split val --limit 100
    python scripts/evaluate.py --model M3 --split test --weights runs/yolo11m/best.pt --device cuda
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
from scripts.train import resolve_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/benchmark.yaml")
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--classes", default="configs/classes.json")
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.65)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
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
    index_dir = str(index_root / version)
    img_size = args.img_size or bench.get("input_size", [640, 640])[0]
    ds = UnifiedDetectionDataset(index_dir, args.split, ds_cfg["source_root"],
                                 input_size=(img_size, img_size), max_items=args.limit)

    backend = get_backend(model_cfg["name"])({"input_size": (img_size, img_size),
                                                "variant": model_cfg.get("variant", "m")})
    backend.build(len(classes["classes"]))
    backend.to(resolve_device(args.device))
    if args.weights:
        backend.load(args.weights, resolve_device(args.device))

    ev_cfg = bench.get("evaluation", {})
    metrics = backend.validate(ds, gt_json=f"data/exports/coco/instances_{args.split}.json",
                               conf=args.conf, iou=args.iou,
                               low_confidence_classes=ev_cfg.get("low_confidence_classes"))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
