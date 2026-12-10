# Universal Detection Benchmark（yolo1209）

YOLO 目标检测对比框架，独立于 Ultralytics 训练流程：TXT 为唯一标注真源，自建 Dataset Index，统一训练与 COCO 评测。

对比范围：**YOLOv5 / YOLOv8 / YOLO11 三个版本，每个版本 s 与 l 两档，共 6 个模型**。
本机无 GPU，仅做接入与冒烟；正式训练在云服务器，推理支持 CPU/GPU。

## 目录

```
benchmark/
  data/        TXT 解析、索引构建、UnifiedDataset、letterbox、COCO 导出
  models/      base 接口/后处理 + yolov5 / yolov8 / yolo11 适配器
  training/    训练管线：seed/optimizer/scheduler/AMP/梯度累积/OOM 降 batch
  evaluation/  COCO 评测（pycocotools 真实 AP + 各类别 AP/AR）
configs/       classes.json / dataset.yaml / benchmark.yaml
data/          index（不可变版本）、exports（COCO GT），均不入库
scripts/       train.py / evaluate.py / audit_dataset.py / verify_index.py
third_party/   yolov5 7.0.14 与 ultralytics 8.4.231 官方源码（AGPL-3.0）
```

## 安装

```bash
conda create -n yolo11 python=3.10 -y
conda activate yolo11
pip install torch torchvision numpy opencv-python pyyaml pycocotools
# YOLOv5 官方源码额外依赖
pip install pandas ipython seaborn thop "setuptools<81"
```

不需要安装 `ultralytics` pip 包，也不需要 mmcv / mmdet。

## 数据与索引

TXT 是唯一真源，训练不修改源文件；`__getitem__` 不读 TXT/JSON/SQLite。

```bash
# 构建不可变索引（首次 / 数据变化时）
python -m benchmark.data.build_index --config configs/dataset.yaml --version v002 --hash-images --set-current

# 导出 COCO GT（仅用于评测/交换）
python -c "from benchmark.data.coco_exporter import export_gt; [export_gt('data/index/v002', f'data/exports/coco/instances_{s}.json', split=s) for s in ('train','val','test')]"

# 索引验收：坐标一致性 + 叠框
python scripts/verify_index.py --samples 1000 --visual 20

# 数据审计：划分泄漏 / 场景 / SHA256 重复 / 类别分布
python scripts/audit_dataset.py
```

## 训练

```bash
# 本机 CPU 冒烟
python scripts/train.py --model M1 --epochs 2 --batch 2 --limit 8

# 云服务器
python scripts/train.py --model M6 --epochs 50 --batch 16 --device cuda --amp
```

产物：`runs/<model>/best.pt`、`metrics.csv`、`env.json`（dataset 版本 / git commit / torch / GPU）、`summary.json`。

## 评测

```bash
python scripts/evaluate.py --model M3 --split val --weights runs/yolov8s/best.pt --device cuda
```

输出：

- **精度**：mAP50-95 / mAP50 / AP75 / APs/APm/APl / AR1/10/100 / 各类别 AP、AR
- **分场景 Recall@0.5**：按 `scene_id` 汇总，暴露跨视频泛化差异
- **性能**：FPS、单图耗时（ms，仅推理不含读图）、参数量（M）、权重体积（MB，fp32）、CUDA 峰值显存（MB）
- **低可信类别**：`lead_neck` 等实例过少的类别单独标注，不参与模型优劣判断（配置项 `evaluation.low_confidence_classes`）

训练侧：`amp: true`（仅 CUDA 生效）+ 每模型差异化优化器（YOLOv5 SGD 0.01，YOLOv8/11 AdamW 0.001），避免 s/l 档因 batch 与收敛特性差异导致对比失真。

## 模型矩阵

| 编号 | 模型 | 规模 | 构建 | 前反向 | 推理 | COCO 评测 |
|---|---|---|---|---|---|---|
| M1 | YOLOv5s | s | ✅ | ✅ | ✅ | ✅ |
| M2 | YOLOv5l | l | ✅ | ✅ | ✅ | ✅ |
| M3 | YOLOv8s | s | ✅ | ✅ | ✅ | ✅ |
| M4 | YOLOv8l | l | ✅ | ✅ | ✅ | ✅ |
| M5 | YOLO11s | s | ✅ | ✅ | ✅ | ✅ |
| M6 | YOLO11l | l | ✅ | ✅ | ✅ | ✅ |

变体由 `configs/benchmark.yaml` 的 `variant` 决定（`s` / `l`），适配器按 `variant` 加载官方 YAML：

| 版本 | s | l |
|---|---|---|
| YOLOv5 | `yolov5s.yaml` | `yolov5l.yaml` |
| YOLOv8 | `custom/yolov8s.yaml` | `custom/yolov8l.yaml` |
| YOLO11 | `custom/yolo11s.yaml` | `custom/yolo11l.yaml` |

## 工程说明

- **命名空间隔离**：环境里可能存在其它仓库的同名 `ultralytics`。三个适配器统一通过 `benchmark/models/base/thirdparty.py::ensure_package` 校验来源，确保加载 `third_party/` 内官方源码；来源不符直接报错。
- **官方源码补丁**：`third_party/yolov5_pkg` 有 3 处最小补丁（移除 `sys.path` 注入、两处改包内绝对导入），见 `third_party/PATCHES.md`；模型结构与损失未改动。
- **权重完整性**：`load()` 计算 SHA256，可用配置 `weights_sha256` 强校验；按形状过滤不匹配层，支持 80 类官方权重加载到 5 类模型。
- **导出**：`export(dir, "onnx")`，opset 12，动态 batch。

## 已知问题

- **数据划分泄漏（P0）**：11 个场景全部跨 train/val/test，1711 帧受影响（同一视频相邻帧同时进训练与测试）。现有划分未改动；需人工确认后按场景重新划分并重建索引。
- `lead_neck` 仅 6 个实例，指标不可作模型优劣依据。
- 第三方源码为 AGPL-3.0，闭源商业交付前需许可审查。

## 训练结果可追溯

每次训练写 `runs/<model>/env.json`，含 dataset 版本、git commit、torch/CUDA、GPU、设备；checkpoint 内嵌 env。
