#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""数据审计（只读）：划分泄漏、场景分布、SHA256 重复、类别分布。

    python scripts/audit_dataset.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SPLITS = ("train", "val", "test")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=None)
    ap.add_argument("--out", default="reports/data_audit")
    args = ap.parse_args()

    root = Path("data/index")
    version = json.loads((root / "current.json").read_text(encoding="utf-8"))["current"] \
        if (root / "current.json").exists() else "v002"
    index_dir = Path(args.index or root / version)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((index_dir / "index_manifest.json").read_text(encoding="utf-8"))
    classes = {c["id"]: c["name"] for c in manifest["classes"]["classes"]}
    records = [json.loads(line) for line in
               (index_dir / "image_paths.jsonl").open(encoding="utf-8") if line.strip()]

    split_scenes = defaultdict(Counter)
    scene_splits = defaultdict(set)
    scene_records = defaultdict(list)
    split_stats = Counter()
    split_boxes = Counter()
    cls_img = defaultdict(Counter)
    cls_box = defaultdict(Counter)
    empty = []
    sha_map = defaultdict(list)
    src_split = defaultdict(Counter)

    for r in records:
        s = r["split"]
        split_stats[s] += 1
        split_boxes[s] += r["num_boxes"]
        split_scenes[s][r["scene_id"]] += 1
        scene_splits[r["scene_id"]].add(s)
        scene_records[r["scene_id"]].append(r["path"])
        if r["num_boxes"] == 0:
            empty.append(r["path"])
        if r.get("image_sha256"):
            sha_map[r["image_sha256"]].append(r["path"])
        src_split[r["path"].split("_")[0]][s] += 1

    # 类别分布（来自索引 npy）
    import numpy as np
    labels = np.load(index_dir / "class_ids.npy")
    offsets = np.load(index_dir / "offsets.npy")
    for r in records:
        iid = r["image_id"]
        seg = labels[int(offsets[iid]):int(offsets[iid + 1])]
        for cid in set(int(x) for x in seg):
            cls_img[r["split"]][cid] += 1
        for cid in seg:
            cls_box[r["split"]][int(cid)] += 1

    leaked = {k: sorted(v) for k, v in scene_splits.items() if len(v) > 1}
    leaked_frames = sum(len(scene_records[k]) for k in leaked)
    sha_dups = {k: v for k, v in sha_map.items() if len(v) > 1}
    cross_split_sha = {k: v for k, v in sha_dups.items()
                       if len({p.split("/")[0] for p in v}) > 1}

    summary = {
        "index_version": version,
        "dataset_version": manifest.get("dataset_version"),
        "num_images": len(records),
        "num_boxes": int(len(labels)),
        "splits": {s: {"images": split_stats[s], "boxes": split_boxes[s],
                       "scenes": len(split_scenes[s])} for s in SPLITS},
        "scene_leak": {
            "scenes_cross_split": len(leaked),
            "frames_affected": leaked_frames,
            "examples": dict(list(leaked.items())[:20]),
        },
        "sha256_duplicates": {
            "groups": len(sha_dups),
            "files": sum(len(v) for v in sha_dups.values()),
            "cross_split_groups": len(cross_split_sha),
            "examples": dict(list(sha_dups.items())[:10]),
        },
        "empty_label_images": empty,
        "source_prefix_split": {k: dict(v) for k, v in src_split.items()},
        "class_distribution": {
            "images": {s: {classes[c]: cls_img[s][c] for c in classes} for s in SPLITS},
            "boxes": {s: {classes[c]: cls_box[s][c] for c in classes} for s in SPLITS},
        },
    }
    (out_dir / "data_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    with (out_dir / "class_distribution.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class_name", "split", "image_occurrences", "label_occurrences"])
        for cid, name in classes.items():
            for s in SPLITS:
                w.writerow([cid, name, s, cls_img[s][cid], cls_box[s][cid]])
    print(json.dumps({k: summary[k] for k in ("num_images", "num_boxes", "scene_leak",
                                              "sha256_duplicates")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
