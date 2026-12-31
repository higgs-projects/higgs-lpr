# 训练与验证

从仓库根目录执行。下面用 ClearLPR 演示一次训练。想先试用已发布模型，直接[运行 Demo](../README.md#实拍演示)。没有公开数据可以跳到[快速验证](#快速验证)。

## 准备数据

1. 按[数据指南](data/README.md)下载四个原包、生成训练清单并校验。已有库只需设置 `PLATE_ROOT`。Linux 先按[服务器环境](linux/README.md#服务器环境)配置 CUDA。
2. 同步训练依赖，核对数据路径与[初始权重](../models/reference/README.md)，预览首轮抽样。以下命令不训练。

```bash
uv sync --locked --python 3.12
uv run --locked -m training paths
uv run --locked -m training.pretrained --check --model detector --model clearlpr --model cnn_ctc
uv run --locked -m training sample --recipe balanced --epoch 1 --recognition-epochs 15
```

`balanced` 每轮各抽 131,072 块实拍牌和合成牌。已安装的 [OpenITS 功能库](data/README.md#可选的-openits-与颜色库)占用实拍配额。只用基础实拍库时，预览与训练都改为 `baseline`。两份[采样配方](recipes/README.md)只影响识别训练，验证和测试使用固定清单。

## 选择模型

| 模型与完整训练命令 | 训练方式 | 主要产物 |
| --- | --- | --- |
| [YOLO26s Pose](detector/README.md#全量训练与导出) | 整车图，全网训练定位四角和单双层 | `pose26.onnx` |
| [ClearLPR](recognition/clearlpr/README.md#运行和产出) | 正式配置微调主干和空间头，训练时保留辅助 CTC | `recog_clearlpr.onnx` |
| [CNN + CTC](recognition/cnn_ctc/README.md#训练与选模) | 原版微调或 `--ctc-scratch` 从零训练 | `recog_cnn_ctc.onnx` |
| [SVTR-T](recognition/svtr/README.md) | 迁移中文预训练主干，训练车牌 CTC 头 | `recog_svtr.onnx` |

三份[正式配置](configs/README.md)先微调字符，选定最佳轮次后冻结整个读号网络，再[单独训练颜色](color/README.md)，合并导出一个双输出识别模型。先准备独立颜色清单。下方示例只跑字符实验，完成两阶段时追加 `--color --color-epochs 15`。

## 训练与评测

[增强消融实验](../experiments/ocr/README.md)通过配置组合复用本目录的训练和评测。单次训练只需本目录和模型、数据资源。

探索阶段用 `train` 直接指定参数，选定方案后可用[正式训练配置](configs/README.md)复现并自动评测。已有合格候选可直接[进入验收](../models/README.md#发布模型)。同一次训练只需选择下面一个平台。

### macOS（MPS）

```bash
uv run --locked -m training train --target recognition --run clearlpr01 \
  --recognizer clearlpr --recipe balanced --full-network --clearlpr-aux-ctc --device mps --recognition-epochs 15 --recognition-batch 32
```

`--target recognition` 只练读号。`--run` 是新的运行目录名。`--recognizer` 选网络，`--recipe` 选数据。训练 15 轮，每批 32 块，按验证集选出最佳检查点并导出 ONNX。显存不足时先减小批量。

### Linux + NVIDIA GPU（CUDA）

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked -m training train --target recognition --run clearlpr01 \
  --recognizer clearlpr --recipe balanced --full-network --clearlpr-aux-ctc --device cuda --recognition-epochs 15 --recognition-batch 32
```

这里使用第 0 张卡。需要后台运行或两张卡各跑一个模型时，用 [Linux 启动脚本](linux/README.md#单模型训练)，为不同任务指定不同运行名。

#### 裁图缓存和预取

CUDA 识别训练默认在 CPU 上预取下一批。Linux 能读取可用内存时，每个进程将可用量扣除 4 GiB 后的 20% 用作裁图缓存，最多 8 GiB。训练和验证共用这份预算。CPU 和 MPS 默认关闭加速。

| 启动命令前可加的选项 | 作用 |
| --- | --- |
| `HIGGS_CROP_CACHE_MIB=4096` | 手动指定 4 GiB 主机内存上限，设为 0 关闭缓存 |
| `HIGGS_PREFETCH=1` | 异步准备下一批，设为 0 关闭 |
| `HIGGS_CROP_WARMUP=1` | 首轮前填充缓存，增加启动时间。默认随读取逐步填充 |

单次训练退出时释放缓存。[Linux 实验队列](../experiments/ocr/README.md#跨组复用裁图)还可在多组之间复用。缓存只保存模型输入尺寸的未增强裁图，省份拼接和随机增强仍逐批执行。ClearLPR 冻结主干且无需在线增强时继续使用特征缓存。

### 单模型评测

```bash
uv run --locked -m training evaluate --run clearlpr01
```

查看 `training/output/clearlpr01/test.json` 的 `metrics.whole_plate_accuracy`。这是内部测试集标注裁图上的整牌全对率。错一个字就算整牌错误。[分来源评测](../docs/evaluation.md#分来源评测)另列 CCPD2019 六个子集、各省首字和昼夜结果。

### 与原版逐牌对照

CNN+CTC 和 ClearLPR 可用同一批标注裁图对照原版与本次的 PyTorch 权重。默认用 CPU，`--device` 也可选 `mps` 或 `cuda`。下面选择两个来源，省略 `--partitions` 时会跑全部六个分区，需备齐自采测试集。

```bash
uv run --locked -m training.evaluation.paired --run training/output/clearlpr01 \
  --partitions ccpd2019 crpd --device cpu
```

`--run` 这里传入完整任务目录。`scores/<分区>.json` 记录整牌、首字、底色、纠正、误伤与首字混淆。该对照不计定位，正式验收仍使用 ONNX 评测。

### 同时训练定位和识别

```bash
uv run --locked -m training train --target both --run both01 --device mps \
  --recognizer clearlpr --recipe balanced --detector-batch 8 --recognition-batch 32
uv run --locked -m training evaluate --run both01
```

检测器读整车图，识别器用标注四角取图。默认串行，可加 `--parallel`，用 `--detector-device` 和 `--recognition-device` 分配设备。评测另列[级联全对率](../docs/evaluation.md#指标与分母)，漏检计错。

## 产物与监控

每个任务独立写入 `training/output/<run>/`。保留该目录供复核和[发布](../models/README.md#发布模型)。

| 文件 | 用途 |
| --- | --- |
| `run.json` | 生效配置、源码、数据与权重摘要 |
| `detector/best.pt`、`recognition/recog_<模型名>.pt` | 最佳检查点 |
| `detector/fit/results.csv`、`recognition/validation.json` | 逐轮验证和选模记录 |
| `models/` | 检测或识别 ONNX，识别器配套 `interface.json` |
| `test.json`、`benchmarks/` | 内部与分来源结果，组合训练另有 [`cascade_accuracy`](../docs/evaluation.md#指标与分母) |

运行 `uv run --locked -m training.monitor`，打开[本机看板](http://127.0.0.1:8765/)查看每轮进度、网络和评测。远端任务见[服务器看板](linux/README.md#在-macos-查看远端看板)。评测后可用 `uv run --locked -m training.monitor.diagnostic --limit 1` 在 CPU 上为一个模型生成诊断图。每个公开来源的每个子集最多抽 32 块，仅用于观察错例。

在「历史训练 → 分库评测」查看独立评测结果。看板按最佳权重摘要和选中轮次关联同级 `scene-ocr-*/` 下的报告。目录中有 `plate.done` 且 7 个分区报告齐全时，已导出的单次训练显示「已完成」。Base 和 custom 仅供诊断。正式训练仍按验收流程判断完成状态。

## 快速验证

此示例会在 CPU 上训练一轮。程序生成 12 张合成牌，训练、验证和测试各 4 张。Linux 先将 `PLATE_CJK_FONT` 和 `PLATE_LATIN_FONT` 设为中文及拉丁字体文件路径。

```bash
uv sync --locked
uv run --locked -m training.data.synthetic training/output/toy-data
uv run --locked -m training train --target recognition --data training/output/toy-data \
  --run toy-ocr --recognizer clearlpr --device cpu --recognition-epochs 1 --recognition-batch 2
uv run --locked -m training evaluate --data training/output/toy-data --run toy-ocr
```

打开 `training/output/toy-ocr/test.json`。找到 `counts`，其中 `plates` 应为 **4**，`recognition_exact` 是整牌读对的张数。这里仅检查流程能否跑完，4 张图不足以判断模型好坏。
