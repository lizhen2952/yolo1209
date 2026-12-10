# 第三方源码许可清单

本工程仅对比 YOLO 三个版本的 s/l 变体，使用官方 wheel 解包的原生 PyTorch 源码，未安装 Ultralytics Python 包、未使用其 Trainer / CLI / 数据加载器。

| 目录 | 来源 | 版本 | 许可 | 用途 |
|---|---|---|---|---|
| `yolov5_pkg/` | PyPI `yolov5` wheel | 7.0.14 | AGPL-3.0 | M1 YOLOv5m 原生网络 + ComputeLoss/anchor 匹配 |
| `ultralytics_pkg/` | PyPI `ultralytics` wheel | 8.4.231 | AGPL-3.0 | M2/M3 官方 DetectionModel + v8DetectionLoss（仅模型与损失模块） |

注意：AGPL-3.0 对闭源商业交付有约束。用于商业产品前需单独完成许可审查；不得删除原始许可声明。
