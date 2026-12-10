#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 YOLO TXT 真源构建不可变 Dataset Index（v001）。

用法:
    python -m benchmark.data.build_index --config configs/dataset.yaml --version v001
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import struct
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from .label_parser import ParseIssue, parse_scene_id, parse_yolo_txt, to_xyxy_pixels

SPLITS = ("train", "val", "test")


def jpeg_size(path: Path) -> Tuple[int, int]:
    """纯标准库读取 JPEG 宽高，避免为建索引解码整张图。"""
    with open(path, "rb") as f:
        if f.read(2) != b"\xff\xd8":
            raise ValueError("非 JPEG 文件")
        while True:
            b = f.read(1)
            while b and b != b"\xff":
                b = f.read(1)
            if not b:
                raise ValueError("JPEG 标记缺失")
            marker = f.read(1)
            while marker == b"\xff":
                marker = f.read(1)
            if not marker:
                raise ValueError("JPEG 标记缺失")
            m = marker[0]
            if m in (0xD8, 0xD9):
                continue
            seg = f.read(2)
            if len(seg) < 2:
                raise ValueError("JPEG 段长度缺失")
            length = struct.unpack(">H", seg)[0]
            if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                     0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                data = f.read(5)
                if len(data) < 5:
                    raise ValueError("JPEG SOF 数据缺失")
                h, w = struct.unpack(">HH", data[1:5])
                return w, h
            f.seek(length - 2, 1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build(config: dict, version: str, index_root: Path, hash_images: bool = False,
          set_current: bool = False, split_assignment: str | None = None,
          allow_invalid: bool = False) -> Path:
    out_dir = index_root / version
    if out_dir.exists():
        raise FileExistsError(
            f"索引版本 {out_dir} 已存在。索引不可变；如需重建请指定新版本（如 v002），"
            f"不要覆盖历史版本。"
        )
    out_dir.mkdir(parents=True)

    source_root = Path(config["source_root"])
    classes = json.loads(Path(config.get("classes_file", "configs/classes.json")).read_text(encoding="utf-8"))
    valid_cls = {c["id"] for c in classes["classes"]}
    clip = bool(config.get("coordinate", {}).get("clip_to_image", False))
    scene_pattern = config.get("scene", {}).get("frame_pattern", "")

    # 场景级 Group Split：按 scene 覆盖目录 split，保证同一 scene 只属于一个集合
    scene_split: dict[str, str] = {}
    if split_assignment:
        sa = json.loads(Path(split_assignment).read_text(encoding="utf-8"))
        scene_split = sa.get("assignment", sa)

    records: List[dict] = []
    boxes: List[List[float]] = []
    labels: List[int] = []
    offsets: List[int] = [0]
    issues: List[ParseIssue] = []
    class_box_count = Counter()
    class_image_count = Counter()
    split_count = Counter()

    for split in SPLITS:
        img_dir = source_root / config["images"][split]
        lbl_dir = source_root / config["labels"][split]
        imgs = {p.stem: p for p in img_dir.iterdir() if p.is_file()}
        labels_map = {p.stem: p for p in lbl_dir.glob("*" + config.get("label_suffix", ".txt"))}
        only_img = sorted(set(imgs) - set(labels_map))
        only_lbl = sorted(set(labels_map) - set(imgs))
        if only_img or only_lbl:
            issues.append(ParseIssue(
                "ERROR",
                f"{split} 配对异常：有图无标注={len(only_img)} 有标注无图={len(only_lbl)}",
                0,
            ))

        for stem in sorted(set(imgs) & set(labels_map)):
            ipath, lpath = imgs[stem], labels_map[stem]
            try:
                width, height = jpeg_size(ipath)
            except Exception as exc:
                issues.append(ParseIssue("ERROR", f"图片尺寸读取失败 {ipath.name}: {exc}", 0))
                continue
            parsed, parse_issues = parse_yolo_txt(lpath, valid_cls)
            for iss in parse_issues:
                issues.append(ParseIssue(iss.severity, f"{split}/{lpath.name}: {iss.message}", iss.line_no))
            image_id = len(records)
            scene = parse_scene_id(stem)
            seen_classes = set()
            for b in parsed:
                x1, y1, x2, y2 = to_xyxy_pixels(b, width, height, clip=clip)
                boxes.append([x1, y1, x2, y2])
                labels.append(b.class_id)
                class_box_count[b.class_id] += 1
                seen_classes.add(b.class_id)
            for cid in seen_classes:
                class_image_count[cid] += 1
            offsets.append(len(boxes))
            split_count[(scene_split.get(scene, split) if scene_split else split)] += 1
            records.append({
                "image_id": image_id,
                "path": str(ipath.relative_to(source_root)).replace("\\", "/"),
                "label_path": str(lpath.relative_to(source_root)).replace("\\", "/"),
                "split": scene_split.get(scene, split) if scene_split else split,
                "source_split": split,
                "width": width,
                "height": height,
                "scene_id": scene,
                "num_boxes": len(parsed),
                "label_sha256": sha256_file(lpath),
                "image_sha256": sha256_file(ipath) if hash_images else "",
            })

    if class_box_count[3] < 100:
        issues.append(ParseIssue(
            "INFO",
            f"类别 3(lead_neck) 仅 {class_box_count[3]} 个实例，标记为低可信度评价类别",
            0,
        ))

    boxes_arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    labels_arr = np.asarray(labels, dtype=np.int64)
    offsets_arr = np.asarray(offsets, dtype=np.int64)

    np.save(out_dir / "boxes_xyxy.npy", boxes_arr)
    np.save(out_dir / "class_ids.npy", labels_arr)
    np.save(out_dir / "offsets.npy", offsets_arr)
    with (out_dir / "image_paths.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # SQLite 元数据（Dataset 取样时不查询）
    conn = sqlite3.connect(out_dir / "index.sqlite")
    conn.execute("""CREATE TABLE images (
        image_id INTEGER PRIMARY KEY, path TEXT, label_path TEXT, split TEXT,
        width INTEGER, height INTEGER, scene_id TEXT, num_boxes INTEGER,
        label_sha256 TEXT, image_sha256 TEXT, index_version TEXT, status TEXT)""")
    conn.executemany(
        "INSERT INTO images VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        [(r["image_id"], r["path"], r["label_path"], r["split"], r["width"], r["height"],
          r["scene_id"], r["num_boxes"], r["label_sha256"], r["image_sha256"], version,
          "OK" if r["num_boxes"] > 0 else "EMPTY_LABEL") for r in records],
    )
    conn.commit()
    conn.close()

    def file_sha(name):
        return sha256_file(out_dir / name) if (out_dir / name).exists() else ""

    manifest = {
        "index_version": version,
        "dataset_version": config["dataset_version"],
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_root_note": "相对路径存储；绝对路径不写入交付索引",
        "classes": classes,
        "num_images": len(records),
        "num_boxes": len(labels),
        "split_counts": dict(split_count),
        "class_box_counts": {str(k): v for k, v in sorted(class_box_count.items())},
        "class_image_counts": {str(k): v for k, v in sorted(class_image_count.items())},
        "file_sha256": {n: file_sha(n) for n in
                        ("boxes_xyxy.npy", "class_ids.npy", "offsets.npy", "image_paths.jsonl")},
        "config_snapshot": config,
        "hash_images": hash_images,
    }
    (out_dir / "index_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    severity = Counter(i.severity for i in issues)
    validation = {
        "errors": severity.get("ERROR", 0),
        "warnings": severity.get("WARNING", 0),
        "infos": severity.get("INFO", 0),
        "issues": [{"severity": i.severity, "message": i.message, "line_no": i.line_no}
                   for i in issues[:500]],
        "empty_label_images": [r["path"] for r in records if r["num_boxes"] == 0],
    }
    (out_dir / "validation_report.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")

    if validation["errors"] > 0 and set_current and not allow_invalid:
        raise SystemExit(
            f"索引存在 {validation['errors']} 个 ERROR，拒绝设为 current。"
            f"先修复标注，或显式加 --allow-invalid。输出目录保留: {out_dir}"
        )

    current = index_root / "current.json"
    if set_current or (not current.exists() and validation["errors"] == 0):
        current.write_text(json.dumps({"current": version}, indent=2), encoding="utf-8")

    print(f"索引 {version} 构建完成: images={len(records)} boxes={len(labels)} "
          f"errors={validation['errors']} warnings={validation['warnings']}")
    print(f"输出目录: {out_dir}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--version", default="v001")
    ap.add_argument("--hash-images", action="store_true", help="计算图片 SHA256（1.1GB，较慢）")
    ap.add_argument("--set-current", action="store_true", help="构建后把 current.json 指向本版本")
    ap.add_argument("--split-assignment", default=None,
                    help="场景级 Group Split 分配 JSON（make_group_split.py 产出）")
    ap.add_argument("--allow-invalid", action="store_true",
                    help="存在 ERROR 时仍允许设为 current（默认禁止）")
    args = ap.parse_args()
    cfg = load_config(Path(args.config))
    build(cfg, args.version, Path(cfg["index"]["root"]), args.hash_images,
          args.set_current, args.split_assignment, args.allow_invalid)


if __name__ == "__main__":
    main()
