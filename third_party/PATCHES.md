# 第三方源码补丁记录

所有补丁仅用于**集成适配**，不改变模型结构、损失函数或训练逻辑。

## yolov5_pkg（v7.0.14，AGPL-3.0）

| 文件 | 改动 | 原因 |
|---|---|---|
| `yolov5/models/yolo.py` | 删除 `sys.path.append(ROOT)` 两行 | 该注入会把 `yolov5_pkg/yolov5` 放到 `sys.path`，使顶层出现 `utils` / `models` 包，与后续加载的 `ultralytics` 包冲突（实测导致 `v8DetectionLoss` 解析到错误实现）。 |
| `yolov5/models/experimental.py` | `from models.yolo import ...` → `from yolov5.models.yolo import ...` | 配合上一条，改为包内绝对导入。 |
| `yolov5/utils/dataloaders.py` | `from utils.dataloaders import ...` → `from yolov5.utils.dataloaders import ...` | 同上。 |

补丁后，YOLOv5 可与其他包在同一进程共存，不再污染顶层命名空间。模型结构与损失代码未改动。

## ultralytics_pkg（8.4.231，AGPL-3.0）

未打补丁，仅通过 `sys.path.append`（末尾追加，非插入）导入 `DetectionModel` 与 `v8DetectionLoss`，不使用 YOLO API / Trainer / CLI / 数据加载器。

## mmdet_pkg（3.3.0，Apache-2.0）

未打补丁；因缺 `mmcv._ext` 暂不可用。

## rtdetr_official（Apache-2.0）

未打补丁。

## rfdetr_pkg（1.13.1，Apache-2.0）

未打补丁。
