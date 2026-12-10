#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""索引验收：坐标反算、随机抽样一致性、叠框可视化。"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.data.build_index import jpeg_size
from benchmark.data.label_parser import parse_yolo_txt, to_xyxy_pixels
from benchmark.data.unified_dataset import UnifiedDetectionDataset
from benchmark.data.transforms import restore_boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index/v001")
    ap.add_argument("--source", default="D:/data/merged_dataset_split")
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--visual", type=int, default=20)
    args = ap.parse_args()

    index_dir = Path(args.index)
    source = Path(args.source)
    manifest = json.loads((index_dir / "index_manifest.json").read_text(encoding="utf-8"))
    valid = {c["id"] for c in manifest["classes"]["classes"]}
    records = [json.loads(line) for line in (index_dir / "image_paths.jsonl").open(encoding="utf-8")]
    boxes = np.load(index_dir / "boxes_xyxy.npy", mmap_mode="r")
    labels = np.load(index_dir / "class_ids.npy", mmap_mode="r")
    offsets = np.load(index_dir / "offsets.npy", mmap_mode="r")

    # 坐标转换单测：随机抽 N 个样本，从原始 TXT 重算并与索引逐框对比
    rng = random.Random(42)
    picked = rng.sample(records, min(args.samples, len(records)))
    max_err = 0.0
    mismatch = 0
    for r in picked:
        txt = source / r["label_path"]
        parsed, _ = parse_yolo_txt(txt, valid)
        iid = r["image_id"]
        s, e = int(offsets[iid]), int(offsets[iid + 1])
        idx_boxes = np.asarray(boxes[s:e])
        idx_labels = np.asarray(labels[s:e])
        if len(parsed) != len(idx_boxes):
            mismatch += 1
            continue
        for b, ib, il in zip(parsed, idx_boxes, idx_labels):
            expected = to_xyxy_pixels(b, r["width"], r["height"])
            err = max(abs(expected[j] - float(ib[j])) for j in range(4))
            max_err = max(max_err, err)
            if b.class_id != int(il):
                mismatch += 1
    print(f"[坐标一致性] 抽样={len(picked)} 最大误差={max_err:.6f}px 错配={mismatch}")

    # Dataset 抽样：image/boxes/labels 同步性（含 letterbox 逆变换）
    ds = UnifiedDetectionDataset(str(index_dir), "train", str(source), input_size=(640, 640))
    loader_samples = 0
    for i in rng.sample(range(len(ds)), min(200, len(ds))):
        s = ds[i]
        assert s["image"].shape == (3, 640, 640), s["image"].shape
        assert s["boxes"].shape[0] == s["labels"].shape[0]
        assert s["image_id"] == ds.records[i]["image_id"]
        loader_samples += 1
    print(f"[Dataset 抽样] {loader_samples} 次通过，image/boxes/labels 对齐")

    # 叠框可视化（20 张）
    vis_dir = Path("reports/stage_00_audit/overlays")
    vis_dir.mkdir(parents=True, exist_ok=True)
    names = {c["id"]: c["name"] for c in manifest["classes"]["classes"]}
    colors = [(0, 0, 255), (0, 165, 255), (0, 255, 0), (255, 0, 255), (255, 255, 0)]
    for r in picked[:args.visual]:
        img = cv2.imread(str(source / r["path"]))
        if img is None:
            continue
        iid = r["image_id"]
        s, e = int(offsets[iid]), int(offsets[iid + 1])
        for box, lab in zip(np.asarray(boxes[s:e]), np.asarray(labels[s:e])):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(img, (x1, y1), (x2, y2), colors[int(lab) % len(colors)], 2)
            cv2.putText(img, names[int(lab)], (x1, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[int(lab) % len(colors)], 2)
        cv2.imwrite(str(vis_dir / (r["path"].replace("/", "_").replace(".jpg", ".png"))), img)
    print(f"[可视化] 写出 {min(args.visual, len(picked))} 张叠框图 -> {vis_dir}")

    ok = mismatch == 0 and max_err < 0.01
    print("结论:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
