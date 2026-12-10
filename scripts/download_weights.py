#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下载六个官方预训练权重到 pretrained/，并输出 SHA256。

GitHub 直连不稳定，优先走 gh-proxy 镜像；支持断点续传（curl -C -）。

    python scripts/download_weights.py
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEST = ROOT / "pretrained"

V5 = "https://github.com/ultralytics/yolov5/releases/download/v7.0/"
ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
MIRRORS = ("https://gh-proxy.com/", "")

FILES = {
    "yolov5s.pt": V5,
    "yolov5l.pt": V5,
    "yolov8s.pt": ASSETS,
    "yolov8l.pt": ASSETS,
    "yolo11s.pt": ASSETS,
    "yolo11l.pt": ASSETS,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, base: str) -> bool:
    url = base + name
    dest = DEST / name
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[skip] {name} 已存在 {dest.stat().st_size/1e6:.1f}MB")
        return True
    for mirror in MIRRORS:
        full = mirror + url
        print(f"[get ] {name} <- {full}")
        cmd = ["curl", "-L", "--fail", "--retry", "3", "--retry-delay", "2",
               "-C", "-", "--max-time", "600", "-o", str(dest), full]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"[ok  ] {name} {dest.stat().st_size/1e6:.1f}MB")
            return True
        print(f"[fail] {name}: {r.stderr.strip()[:120]}")
        if dest.exists():
            dest.unlink()
    return False


def verify(name: str) -> bool:
    try:
        from benchmark.models.base.weights import extract_state_dict, load_checkpoint
        state = extract_state_dict(load_checkpoint(str(DEST / name)))
        return bool(state) and all(hasattr(v, "shape") for v in list(state.values())[:5])
    except Exception as exc:
        print(f"[warn] {name} 加载校验失败: {exc}")
        return False


def main() -> None:
    DEST.mkdir(exist_ok=True)
    ok, failed = [], []
    for name, base in FILES.items():
        if download(name, base) and verify(name):
            ok.append(name)
        else:
            failed.append(name)

    lines = []
    for name in FILES:
        p = DEST / name
        if p.exists():
            lines.append(f"{sha256_file(p)}  {name}  {p.stat().st_size}")
    (DEST / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n完成 {len(ok)}/{len(FILES)}")
    if failed:
        print("失败:", ", ".join(failed))
        raise SystemExit(1)
    print("SHA256 已写入 pretrained/SHA256SUMS.txt")


if __name__ == "__main__":
    main()
