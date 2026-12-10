# Universal Detection Benchmark（yolo1209）

自研目标检测 Benchmark 框架，独立于 Ultralytics 训练流程：TXT 为唯一标注真源，自建 Dataset Index，六模型统一接入、训练与 COCO 评测。本机无 GPU，仅做接入与冒烟；正式训练在云服务器，推理支持 CPU/GPU。

## 目录

```
benchmark/
  data/        TXT 解析、索引构建、UnifiedDataset、letterbox、COCO 导出
  models/      base 接口/后处理 + 六个模型适配器（官方原生实现）
  training/    训练管线：seed/optimizer/scheduler/AMP/梯度累积/OOM 降 batch
  evaluation/  COCO 评测（pycocotools 真实 AP + 各类别 AP/AR）
configs/       classes.json / dataset.yaml / benchmark.yaml
data/          index（不可变版本）、exports（COCO GT），均不入库
scripts/       train.py / evaluate.py / audit_dataset.py / verify_index.py
third_party/   官方源码（AGPL-3.0 / Apache-2.0），见 LICENSES.md
```

## 安装

```bash
conda create -n yolo11 python=3.10 -y
conda activate yolo11
pip install torch torchvision numpy opencv-python pyyaml pycocotools
```

各模型额外依赖：

| 模型 | 依赖 |
|---|---|
| M1 YOLOv5m | pandas、ipython、seaborn、thop、setuptools<81 |
| M2/M3 YOLOv8m/YOLO11m | 无额外（用 `third_party/ultralytics_pkg`） |
| M4 RTMDet-Tiny | 完整 `mmcv`（含 `mmcv._ext`）、`mmengine` |
| M5 RT-DETRv2 | tensorboard、faster-coco-eval |
| M6 RF-DETR | pydantic、pyDeprecate、timm、supervision |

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
python scripts/train.py --model M3 --epochs 50 --batch 16 --device cuda --amp
```

产物：`runs/<model>/best.pt`、`metrics.csv`、`env.json`（dataset 版本 / git commit / torch / GPU）、`summary.json`。

## 评测

```bash
python scripts/evaluate.py --model M1 --split val --weights runs/yolov5m/best.pt --device cuda
```

输出 mAP50-95 / mAP50 / AP75 / APs/APm/APl / AR1/10/100 / 各类别 AP、AR。

## 模型状态

| 编号 | 模型 | 构建 | 前反向 | 推理 | COCO 评测 |
|---|---|---|---|---|---|
| M1 | YOLOv5m | ✅ | ✅ | ✅ | ✅ |
| M2 | YOLOv8m | ✅ | ✅ | ✅ | ✅ |
| M3 | YOLO11m | ✅ | ✅ | ✅ | ✅ |
| M4 | RTMDet-Tiny | ❌ 缺 mmcv._ext | — | — | — |
| M5 | RT-DETRv2-R18vd | ✅ | ✅ | ✅ | ✅ |
| M6 | RF-DETR-Small | ✅ | ✅ | ✅ | ✅ |

M4 需在云服务器安装与 CUDA/Torch 匹配的完整 `mmcv`；当前 `build()` 会明确报错，不伪装支持。

### YOLO 三模型的变体与隔离

- **变体**：默认 `m`（团队指定；开发文档原口径为 `s`，以团队决定为准）。支持切 `l`：

  ```bash
  python scripts/train.py --model M1 --epochs 50 --batch 8 --device cuda   # 默认 m
  # 切 l：把 configs/benchmark.yaml 对应条目改为 name: yolov5l / variant: l
  ```

  三档实测规模：YOLOv5 m 20.89M / l 46.16M；YOLOv8 m 25.86M / l 43.63M；YOLO11 m 20.06M / l 25.31M。

- **命名空间隔离**：环境里可能存在其它仓库的同名 `ultralytics`，直接 `import` 会拿到错误实现（实测旧版 loss 返回 tensor 而非 dict）。三个适配器统一通过 `benchmark/models/base/thirdparty.py::ensure_package` 校验来源，确保加载 `third_party/` 内官方源码；来源不符直接报错，不静默降级。
- **官方源码补丁**：`third_party/yolov5_pkg` 打了 3 处最小补丁（移除 `sys.path` 注入、两处改包内绝对导入），见 `third_party/PATCHES.md`；模型结构与损失未改动。
- **权重完整性**：`load()` 计算 SHA256，可通过配置 `weights_sha256` 强制校验，不匹配直接失败。
- **导出**：`export(dir, "onnx")` 已实现（opset 12，动态 batch），实测 YOLOv5m 83 MB、YOLO11m 80 MB。

## 已知问题

- **数据划分泄漏（P0）**：11 个场景全部跨 train/val/test，1711 帧均受影响（同一视频相邻帧同时进训练与测试）。现有划分未改动；需人工确认后按场景重新划分并重建索引。
- `lead_neck` 仅 6 个实例，指标不可作模型优劣依据。
- 第三方源码含 AGPL-3.0，闭源商业交付前需许可审查。

## 训练结果可追溯

每次训练写 `runs/<model>/env.json`，含 dataset 版本、git commit、torch/CUDA、GPU、设备；checkpoint 内嵌 env。
