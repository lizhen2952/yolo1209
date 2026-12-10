#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""独立评测入口：加载权重，在指定 split 上跑 COCO AP + 性能指标。

    python scripts/evaluate.py --model M1 --split val --limit 20
    python scripts/evaluate.py --model M3 --split test --weights runs/yolov8s/best.pt --device cuda

GT 路径按当前索引版本推导：data/exports/coco/<index_version>/instances_<split>.json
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
from scripts.train import make_backend_config, resolve_device, resolve_index  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/benchmark.yaml")
    ap.add_argument("--dataset-config", default="configs/dataset.yaml")
    ap.add_argument("--classes", default="configs/classes.json")
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--iou", type=float, default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--index", default=None)
    ap.add_argument("--out", default=None, help="保存 metrics.json 路径")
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
    img_size = args.img_size or bench.get("input_size", [640, 640])[0]
    ds = UnifiedDetectionDataset(str(index_dir), args.split, ds_cfg["source_root"],
                                 input_size=(img_size, img_size), max_items=args.limit)

    weights_sha256 = None
    if args.weights and Path(args.weights).name == Path(model_cfg["weights"]).name:
        weights_sha256 = model_cfg.get("weights_sha256")
    backend = get_backend(model_cfg["name"])(make_backend_config(
        model_cfg, bench, img_size, weights_sha256))
    backend.build(len(classes["classes"]))
    backend.to(resolve_device(args.device))
    if args.weights:
        backend.load(args.weights, resolve_device(args.device))

    conf = args.conf if args.conf is not None else float(ev_cfg.get("val_conf", 0.001))
    iou = args.iou if args.iou is not None else float(ev_cfg.get("val_iou", 0.65))
    metrics = backend.validate(
        ds, gt_json=f"data/exports/coco/{version}/instances_{args.split}.json",
        conf=conf, iou=iou,
        low_confidence_classes=ev_cfg.get("low_confidence_classes"))

    metrics["index_version"] = version
    metrics["model"] = model_cfg["name"]
    metrics["split"] = args.split
    metrics["weights"] = args.weights
    metrics["conf"] = conf
    metrics["iou"] = iou
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
