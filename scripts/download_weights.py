#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下载十个官方预训练权重到 pretrained/，并输出 SHA256。

GitHub 直连不稳定，优先走 gh-proxy 镜像；支持断点续传（curl -C -）。

    python scripts/download_weights.py
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEST = ROOT / "pretrained"
CONFIG = ROOT / "configs" / "benchmark.yaml"

V5 = "https://github.com/ultralytics/yolov5/releases/download/v7.0/"
ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
MIRRORS = ("https://gh-proxy.com/", "")

FILES = {
    "yolov5s.pt": V5,
    "yolov5l.pt": V5,
    "yolov8s.pt": ASSETS,
    "yolov8l.pt": ASSETS,
    "yolo11n.pt": ASSETS,
    "yolo11s.pt": ASSETS,
    "yolo11l.pt": ASSETS,
    "yolo26n.pt": ASSETS,
    "yolo26s.pt": ASSETS,
    "yolo26l.pt": ASSETS,
}


def expected_hashes() -> dict[str, str]:
    bench = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    out = {}
    for model in bench["models"]:
        name = Path(model["weights"]).name
        digest = str(model.get("weights_sha256", "")).lower()
        if len(digest) != 64:
            raise ValueError(f"{name} 缺少有效的 weights_sha256")
        out[name] = digest
    return out


EXPECTED = expected_hashes()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def matches_sha256(path: Path, expected: str) -> bool:
    return path.exists() and sha256_file(path) == expected.lower()


def download(name: str, base: str, expected: str) -> bool:
    url = base + name
    dest = DEST / name
    if matches_sha256(dest, expected):
        print(f"[skip] {name} 已存在 {dest.stat().st_size/1e6:.1f}MB")
        return True
    if dest.exists():
        print(f"[warn] {name} SHA256 mismatch, removing {dest}")
        dest.unlink()

    part = Path(str(dest) + ".part")
    if matches_sha256(part, expected):
        part.replace(dest)
        print(f"[skip] {name} SHA256 OK from partial file")
        return True
    for mirror in MIRRORS:
        full = mirror + url
        print(f"[get ] {name} <- {full}")
        cmd = ["curl", "-L", "--fail", "--retry", "3", "--retry-delay", "2",
               "-C", "-", "--max-time", "600", "-o", str(part), full]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and matches_sha256(part, expected):
            part.replace(dest)
            print(f"[ok  ] {name} {dest.stat().st_size/1e6:.1f}MB")
            return True
        if part.exists() and r.returncode == 0:
            print(f"[fail] {name}: SHA256 mismatch")
            part.unlink()
        else:
            print(f"[fail] {name}: {r.stderr.strip()[:120]}")
    return False


def verify(name: str, expected: str) -> bool:
    try:
        if not matches_sha256(DEST / name, expected):
            raise ValueError("SHA256 mismatch")
        from benchmark.models.base.weights import extract_state_dict, load_checkpoint
        state = extract_state_dict(
            load_checkpoint(str(DEST / name), allow_unsafe=True))
        return bool(state) and all(hasattr(v, "shape") for v in list(state.values())[:5])
    except Exception as exc:
        print(f"[warn] {name} 加载校验失败: {exc}")
        return False


def main() -> None:
    DEST.mkdir(exist_ok=True)
    ok, failed = [], []
    for name, base in FILES.items():
        expected = EXPECTED[name]
        if download(name, base, expected) and verify(name, expected):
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
