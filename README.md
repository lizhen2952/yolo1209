# Universal Detection Benchmark（yolo1209）

YOLO 目标检测对比框架，独立于 Ultralytics 训练流程：TXT 为唯一标注真源，自建 Dataset Index，统一训练与 COCO 评测。

对比范围：**YOLOv5 / YOLOv8 / YOLO11 / YOLO26 四个版本，共 10 个模型，包含 s/l、YOLO11n 与 YOLO26n/s/l**。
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
scripts/       train.py / evaluate.py / download_weights.py / audit_dataset.py / verify_index.py
third_party/   yolov5 7.0.14（GPL-3.0）与 ultralytics 8.4.231（AGPL-3.0）官方源码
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
# 1) 生成场景级 Group Split（保证同一 scene 只进一个集合）
python scripts/make_group_split.py --index data/index/v002 --out configs/splits/group_v003.json

# 2) 构建不可变索引（当前索引为 v003，含场景分组与图片 SHA256）
python -m benchmark.data.build_index --config configs/dataset.yaml --version v003 \
  --hash-images --split-assignment configs/splits/group_v003.json --set-current

# 3) 导出与索引版本绑定的 COCO GT
python -c "from benchmark.data.coco_exporter import export_gt; [export_gt('data/index/v003', f'data/exports/coco/v003/instances_{s}.json', split=s) for s in ('train','val','test')]"

# 索引验收：坐标一致性 + 叠框
python scripts/verify_index.py --samples 1000 --visual 20

# 数据审计：划分泄漏 / 场景 / SHA256 重复 / 类别分布
python scripts/audit_dataset.py
```

## 预训练权重

```bash
python scripts/download_weights.py   # 下载 10 个官方权重到 pretrained/，并生成 SHA256SUMS.txt
```

来源：YOLOv5 取 `ultralytics/yolov5` v7.0；YOLOv8/YOLO11 取 `ultralytics/assets` v8.4.0。GitHub 直连不稳时脚本自动走 `gh-proxy.com` 镜像。

- 官方权重 `nc=80`，本项目 `nc=5`：backbone/neck 全量加载，分类头按形状跳过并随机初始化，**必须微调后才能用于检测**
- 加载会打印并记录匹配比例、跳过层数、SHA256；匹配比例低于 50% 直接失败
- `pretrained/SHA256SUMS.txt` 是本地受信清单；配置中的 `weights_sha256` 优先。只有哈希校验通过的官方 checkpoint 才允许回退 `weights_only=False`，未登记文件默认拒绝 unsafe pickle

## 训练

```bash
# 本机 CPU 冒烟（无预训练权重时需显式允许随机初始化）
python scripts/train.py --model M1 --epochs 1 --batch 2 --limit 4 \
  --quick-val-limit 4 --allow-random-init

# 云服务器（自动加载 benchmark.yaml 中的 pretrained 权重，缺失则报错）
python scripts/train.py --model M6 --epochs 50 --batch 16 --device cuda

# 额外的小模型 YOLO11n
python scripts/train.py --model M7 --epochs 50 --batch 16 --device cuda
```

- 初始化：默认**必须**加载 `weights`，记录 SHA256 与实际匹配参数比例；缺失时拒绝启动。
- AMP：不传 `--amp` 时继承 YAML 的 `amp: true`，`--no-amp` 强制关闭；仅 CUDA 生效。
- 验证集：默认完整 val；`--quick-val-limit N` 仅用于冒烟，此时 GT 同步过滤到同一批图像。
- 梯度累积：epoch 尾部不足一个累积窗口时补一次 step；OOM 时 batch 减半并同步放大 `grad_accum`，调整会跨 epoch 保持，同时刷新 `env.json`。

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

### NMS 配置

训练验证和独立评测都读取 `configs/benchmark.yaml` 的 `evaluation` 段。`--conf`、`--iou` 未显式传入时使用 `val_conf`、`val_iou`：

```yaml
evaluation:
  nms:
    type: hard          # hard | soft
    method: gaussian    # gaussian | linear
    sigma: 0.5
  val_conf: 0.001
  val_iou: 0.65
```

`type: hard` 保持原有 batched NMS 口径；设为 `soft` 后按类别衰减重叠框分数，仅保留高于评分阈值的框。`iou`/`val_iou` 同时作为 soft-NMS 的 IoU 阈值。

YOLO26 使用 one-to-one 端到端头，直接输出 `[B, max_det, 6]`，不经过上述 hard/soft NMS。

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
| M7 | YOLO11n | n | ✅ | ✅ | ✅ | ✅ |
| M8 | YOLO26n | n | ✅ | ✅ | ✅ | ✅ |
| M9 | YOLO26s | s | ✅ | ✅ | ✅ | ✅ |
| M10 | YOLO26l | l | ✅ | ✅ | ✅ | ✅ |

M7 使用 `custom/yolo11n.yaml`，当前 5 类结构约 2.59M 参数；官方 80 类权重加载到 5 类模型时匹配率约 98.24%。

M8/M9/M10 使用 `custom/yolo26n.yaml`、`custom/yolo26s.yaml`、`custom/yolo26l.yaml`，当前 5 类结构分别约 2.51M / 9.95M / 26.18M 参数；官方权重匹配率约 96.36% / 99.96% / 99.97%，推理均采用无 NMS 的 one-to-one 分支。

变体由 `configs/benchmark.yaml` 的 `variant` 决定（`n` / `s` / `l`），适配器按 `variant` 加载官方 YAML：

| 版本 | n | s | l |
|---|---|---|---|
| YOLOv5 | - | `yolov5s.yaml` | `yolov5l.yaml` |
| YOLOv8 | - | `custom/yolov8s.yaml` | `custom/yolov8l.yaml` |
| YOLO11 | `custom/yolo11n.yaml` | `custom/yolo11s.yaml` | `custom/yolo11l.yaml` |
| YOLO26 | `custom/yolo26n.yaml` | `custom/yolo26s.yaml` | `custom/yolo26l.yaml` |

## 工程说明

- **命名空间隔离**：环境里可能存在其它仓库的同名 `ultralytics`。三个适配器统一通过 `benchmark/models/base/thirdparty.py::ensure_package` 校验来源，确保加载 `third_party/` 内官方源码；来源不符直接报错。
- **YOLO26 接入**：`YOLO26Backend` 使用 `third_party/ultralytics_pkg` 内的 `DetectionModel` 与 `E2ELoss`，不安装也不调用 pip 版 `ultralytics`。
- **官方源码补丁**：`third_party/yolov5_pkg` 有 3 处最小补丁（移除 `sys.path` 注入、两处改包内绝对导入），见 `third_party/PATCHES.md`；模型结构与损失未改动。
- **权重完整性**：`load()` 计算 SHA256，可用配置 `weights_sha256` 强校验；按形状过滤不匹配层，支持 80 类官方权重加载到 5 类模型。
- **导出**：`export(dir, "onnx")`，opset 12，动态 batch。

## 已知问题

- **v003 已按场景分组**：`scenes_cross_split=0`、`frames_affected=0`，v002 保留未删。
- **`lead_neck` 在 train 中 0 样本**（6 个实例全部位于 test 的若干场景），任何模型的该类 AP 都不可解释，已在评测中标记低可信、不参与排名。
- 场景分布不均衡：D01 单场景占 79%，val/test 全为 D02 小场景，跨场景泛化要求偏严格。
- 第三方许可不一致：YOLOv5 为 **GPL-3.0**，Ultralytics（YOLOv8/11）为 **AGPL-3.0**，闭源商业交付前需法务审查。

## 训练结果可追溯

每次训练写 `runs/<model>/env.json`，含 dataset 版本、git commit、torch/CUDA、GPU、设备；checkpoint 内嵌 env。
