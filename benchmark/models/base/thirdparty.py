#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第三方包隔离加载：确保导入的是 third_party 内指定源码，而不是环境里同名包。"""
from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType


def ensure_package(package: str, tp_dir: str | Path) -> ModuleType:
    """把 tp_dir 置于 sys.path 首位，清理来源不符的同名包缓存，再导入。

    环境里可能已安装同名包（例如其它仓库的 ultralytics），若直接 import 会拿到
    错误实现（旧版 loss 返回值不同），因此必须按文件来源校验。
    """
    tp = Path(tp_dir).resolve()
    if not tp.exists():
        raise FileNotFoundError(f"third_party 目录不存在: {tp}")

    tp_str = str(tp)
    tp_posix = tp.as_posix()
    # 置顶（先移除再插入，避免重复项）
    while tp_str in sys.path:
        sys.path.remove(tp_str)
    sys.path.insert(0, tp_str)

    # 清理来源不符的已缓存模块（含子模块）
    stale = []
    for name, mod in list(sys.modules.items()):
        if name == package or name.startswith(package + "."):
            f = getattr(mod, "__file__", None)
            if not f or not Path(f).resolve().as_posix().startswith(tp_posix):
                stale.append(name)
    for name in stale:
        sys.modules.pop(name, None)

    mod = __import__(package)
    origin = Path(getattr(mod, "__file__", "") or "").resolve().as_posix()
    if not origin.startswith(tp_posix):
        raise ImportError(
            f"{package} 来源错误: {origin}，期望位于 {tp_posix}。"
            f"请检查 PYTHONPATH / site-packages 是否存在同名包。"
        )
    return mod
