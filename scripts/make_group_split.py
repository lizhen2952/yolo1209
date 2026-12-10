#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成场景级 Group Split 分配（可复现），供 build_index 覆盖目录 split。

    python scripts/make_group_split.py --index data/index/v002 \
        --out data/splits/group_v003.json

每条记录只属于 train/val/test 之一，同一 scene 不会跨集合。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index/v002")
    ap.add_argument("--out", default="configs/splits/group_v003.json")
    ap.add_argument("--train-ratio", type=float, default=0.70)
    ap.add_argument("--val-ratio", type=float, default=0.13)
    args = ap.parse_args()

    recs = [json.loads(l) for l in
            (Path(args.index) / "image_paths.jsonl").open(encoding="utf-8") if l.strip()]
    counts = Counter(r["scene_id"] for r in recs)
    total = sum(counts.values())

    # 大场景优先；train 尽量接近目标比例，val 次之，剩下给 test
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    targets = {"train": args.train_ratio * total, "val": args.val_ratio * total}
    assigned: dict[str, str] = {}
    used = {"train": 0, "val": 0, "test": 0}

    for scene, n in ordered:
        # 选择最欠缺目标量的集合；test 无下限，最后兜底
        deficits = {k: targets[k] - used[k] for k in ("train", "val")}
        best = max(deficits, key=lambda k: deficits[k])
        if deficits[best] > 0:
            assigned[scene] = best
        else:
            assigned[scene] = "test"
        used[assigned[scene]] += n

    summary = {
        "source_index": args.index,
        "total_frames": total,
        "scenes": len(counts),
        "assignment": assigned,
        "frames_per_split": used,
        "ratio": {k: round(v / total, 4) for k, v in used.items()},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"frames_per_split": used, "ratio": summary["ratio"],
                      "assignment": assigned}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
