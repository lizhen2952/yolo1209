# 第三方源码许可清单

本工程使用官方 wheel / 官方仓库解包的原生 PyTorch 源码，未安装 Ultralytics Python 包、未使用其 Trainer / CLI / 数据加载器。

| 目录 | 来源 | 版本 | 许可 | 用途 |
|---|---|---|---|---|
| `yolov5_pkg/` | PyPI `yolov5` wheel | 7.0.14 | AGPL-3.0 | M1 YOLOv5m 原生网络 + ComputeLoss/anchor 匹配 |
| `ultralytics_pkg/` | PyPI `ultralytics` wheel | 8.4.231 | AGPL-3.0 | M2/M3 官方 DetectionModel + v8DetectionLoss（仅模型与损失模块） |
| `mmdet_pkg/` | PyPI `mmdet` wheel | 3.3.0 | Apache-2.0 | M4 RTMDet-Tiny 官方模型（当前缺完整 mmcv，未验证） |
| `rtdetr_official/rtdetrv2_pytorch/` | lyuwenyu/RT-DETR 官方仓库 | main | Apache-2.0 | M5 RT-DETRv2-R18vd 官方网络 + criterion |
| `rfdetr_pkg/` | PyPI `rfdetr` wheel | 1.13.1 | Apache-2.0 | M6 RF-DETR-Small 官方 builder + criterion |

注意：AGPL-3.0 对闭源商业交付有约束。用于商业产品前需单独完成许可审查；不得删除原始许可声明。
