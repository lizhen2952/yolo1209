# 第三方源码许可清单

本工程仅对比 YOLO 三个版本的 s/l 变体，使用官方 wheel 解包的原生 PyTorch 源码，未安装 Ultralytics Python 包、未使用其 Trainer / CLI / 数据加载器。

| 目录 | 来源 | 版本 | 许可 | 用途 |
|---|---|---|---|---|
| `yolov5_pkg/` | PyPI `yolov5` wheel | 7.0.14 | **GPL-3.0**（METADATA 标 `License: GPL`，LICENSE 文件为 GPLv3 正文） | YOLOv5 s/l 原生网络 + ComputeLoss/anchor 匹配 |
| `ultralytics_pkg/` | PyPI `ultralytics` wheel | 8.4.231 | **AGPL-3.0**（METADATA 与 LICENSE 一致） | YOLOv8 / YOLO11 s/l 官方 DetectionModel + v8DetectionLoss |

注意：
- 两个包的许可证**不同**：YOLOv5 为 GPL-3.0，Ultralytics（YOLOv8/YOLO11）为 AGPL-3.0，不可合并表述。
- 两者均为强 copyleft，闭源商业交付前必须由专业人员完成许可审查；本清单不构成法律意见。
- 不得删除原始许可声明。
