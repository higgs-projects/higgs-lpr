# 训练一个车牌识别模型

一张整车照片要经过两步。**检测器**找出车牌的四个角，**识别器**读出裁图上的号码。这里先练第二步，用标注好的位置裁图，这样就能单独看出读号有没有进步。

直接用 `training` 训练和评测，无需 `experiments/` 目录。用 `--recipe` 选择[训练配方](recipes/README.md)或完整 TOML 路径。预览、实验和正式训练共用 [training/sampling](sampling/)。

已准备好数据集？直接跳到[用真实照片训练](#准备数据)。只想看服务器上的进度？[在 Mac 打开远端看板](../experiments/linux/README.md#在-mac-查看远端看板)。

## 快速验证

先按[第一次运行](../docs/README.md#第一次运行)进入项目目录。这次只用 CPU，程序自己画 12 张车牌。

- **4 张训练图**让模型练习读号。
- **4 张验证图**用来比较每轮成绩，选出表现最好的那一轮。这次只跑一轮。
- **4 张测试图**留到最后打分，不参与训练和选轮。

Mac 可以直接运行。Linux 先把 `PLATE_CJK_FONT` 和 `PLATE_LATIN_FONT` 分别设为中文和拉丁字体文件的路径。

```bash
uv sync --locked
uv run --locked -m training.data.synthetic training/output/toy-data
uv run --locked -m training train --target recognition --data training/output/toy-data \
  --run toy-ocr --recognizer spatial_attention --device cpu --recognition-epochs 1 --recognition-batch 2
uv run --locked -m training evaluate --data training/output/toy-data --run toy-ocr
```

打开 `training/output/toy-ocr/test.json`。找到 `counts`，其中 `plates` 应为 **4**，`recognition_exact` 是整牌读对的张数。这里仅检查流程能否跑完，4 张图不足以判断模型好坏。

`--data` 指向这 12 张图，`--target recognition` 只训练读号，`--recognizer` 选择模型。`--recognition-epochs 1` 表示一轮，`--recognition-batch 2` 表示每次更新用两张图。

训练好的模型在 `training/output/toy-ocr/models/recog_spatial_attention.onnx`。想再跑一次，跳过生成图片那行，把训练和评测命令中的 `toy-ocr` 一起换成新名字。

## 准备数据

接下来用真实照片训练 15 轮。按手里的数据选一种做法。

- **刚下载了 ZIP 文件**，先[从原包建库](data/README.md#从原包建库)，保留当前终端里设置的 `PLATE_ROOT`。
- **已经建好库**，让 `PLATE_ROOT` 指向包含 `manifests/` 的目录。Mac 默认读取 `~/Documents/data/datasets/lpr`。Linux 先按[服务器环境](../experiments/linux/README.md#服务器环境)设置路径。

在训练机器的项目根目录执行以下命令。先看 `paths` 打印的目录对不对，再检查整车数据和第一轮的抽样情况。

```bash
uv sync --locked
uv run --locked -m training paths
uv run --locked -m training check --source detection
uv run --locked -m training sample --recipe baseline
```

`baseline` 是一份[训练配方](recipes/README.md)，规定从 CCPD2019、CCPD2020 和 CRPD 里抽哪些车牌。上面的 `sample` 只预览，不会启动训练。

## 训练与评测

两种平台选一个即可。下面把这次训练叫作 `spatial01`。如果已经用过这个名字，训练和评测时都要换成同一个新名字。

### Mac 本地训练

在 Apple Silicon 的 Mac 上，`--device mps` 让训练使用本机 GPU。保持终端打开，等命令结束。

```bash
uv run --locked -m training train --target recognition --recognizer spatial_attention \
  --run spatial01 --recipe baseline --device mps --recognition-epochs 15 --recognition-batch 32
```

### Linux GPU 训练

在服务器上按[单模型训练](../experiments/linux/README.md#单模型训练)启动同一项训练。等日志显示训练和导出完成，再在服务器上执行下面的评测。

### 单模型评测

```bash
uv run --locked -m training evaluate --run spatial01
```

打开 `training/output/spatial01/test.json`，看 **`metrics.whole_plate_accuracy`**。比如 100 块牌中，99 块全部读对，另 1 块只错了首字，整牌识别率就是 99%。

这里给模型看的是按标注裁好的车牌。要知道从整车照片开始能读对多少，还要把漏检和裁歪的情况算进去，见[端到端评测](../docs/research.md#指标与分母)。

想知道模型在哪个数据集上容易出错，再跑下面这条。各来源的成绩会写到 `training/output/spatial01/benchmarks/`。

```bash
uv run --locked -m training.benchmark all --models training/output/spatial01/models \
  --by-province --workers 4 --output training/output/spatial01/benchmarks
```

`all` 表示四个公开来源，`--models` 指向模型目录，`--by-province` 增加分省统计，`--workers 4` 开四个 CPU 线程，`--output` 指定报告目录。

公开评测看 `total.exact_per_plate` 和 [来源子集](data/README.md#按原始子集和时段评测)的 `subsets`，内部测试按来源和子集分别报告。

下一步可以[比较两种抽样方法](../experiments/README.md#第一个对照实验)，或[准备正式训练和发布](configs/README.md)。训练完成后，手机上的模型不会自动更换。

## 训练看板

- **训练在 Mac 上**，另开终端进入项目目录，运行 `uv run --locked --no-sync --offline -m training.monitor`，打开[本机看板](http://127.0.0.1:8765/)。按 Ctrl+C 只关闭看板。
- **训练在 Linux 上**，在 Mac 上[连接服务器看板](../experiments/linux/README.md#在-mac-查看远端看板)。本机看板只能看到本机的训练。

## 选择模型

仓库提供 YOLO、CNN + CTC 和 SpatialAttention 的训练初始权重。SVTR-T 和 TransLPRNet 首次训练从随机参数开始。要比较不同方案，先看[基线、数据和实验脚本](../experiments/README.md)。

| 模型与完整训练命令 | 训练方式 | 主要产物 |
| --- | --- | --- |
| [YOLO26s Pose](detector/README.md#全量训练与导出) | 整车图，全网训练定位四角和单双层 | `pose26.onnx` |
| [SpatialAttention](recognition/spatial_attention/README.md#运行和产出) | 从 ClearLPR 微调上下文、分类器和颜色头 | `recog_spatial_attention.onnx` |
| [CNN + CTC](recognition/cnn_ctc/README.md#训练与选模) | 原版微调或 `--ctc-scratch` 从零训练 | `recog_cnn_ctc.onnx` |
| [SVTR-T](recognition/svtr/README.md) | 全网训练，可加邻字辅助监督 | `recog_svtr.onnx` |
| [TransLPRNet](recognition/translprnet/README.md#训练命令) | 联合训练视觉编码器和逐字解码器 | `recog_translprnet.onnx` |
| [PTN](geometry/README.md) | 先训练正视图分类器，再训练角点回归器 | `ptn.onnx` |

## 产物与监控

运行 `uv run --locked -m training.monitor`，在[本机看板](http://127.0.0.1:8765/)选择模型和任务，查看每轮进度、网络结构和分子集评测。Linux 后台部署见[日志与监控](../experiments/linux/README.md#日志与监控)。

评测完成后运行 `uv run --locked -m training.monitor.diagnostic --limit 1`，用 CPU 为一个待诊断的模型生成报告。指定已发布模型可用 `--run published-spatial_attention`。CNN+CTC、SpatialAttention 和 SVTR-T 共用固定抽样，每个公开来源的每个原始子集最多 32 块牌，仅用于可视化。完整识别率以评测报告为准。诊断默认写到 `training/output/diagnostics/`，按模型摘要隔离。

[初始权重](pretrained/README.md)放在 `training/pretrained/`。训练结果写入 `training/output/<run>/`，经[验收和人工确认](configs/README.md#确认发布)后才会更新应用使用的公共模型。

| 文件 | 用途 |
| --- | --- |
| `run.json` | 生效配置、源码、数据与权重摘要 |
| `detector/best.pt`、`recognition/recog_<模型名>.pt` | 最佳检查点 |
| `detector/fit/results.csv`、`recognition/validation.json` | 逐轮验证和选模记录 |
| `models/` | 检测或识别 ONNX，识别器配套 `interface.json` |
| `test.json`、`benchmarks/` | 内部与分来源结果，组合训练另有 [`cascade_accuracy`](../docs/research.md#指标与分母) |

<details>
<summary>同时训练检测和识别、颜色补训、续训与导出</summary>

## 组合训练与可选参数

检测器使用整车图，识别器按标注四角取图，两者可独立训练。下面使用实拍三库的 `mixed` 配方。

```bash
uv run --locked -m training train --target both --run exp01 --parallel --device mps \
  --recognizer spatial_attention --recipe mixed --detector-batch 8 --recognition-batch 32
uv run --locked -m training evaluate --run exp01
uv run --locked -m tests.demo /path/to/car.jpg --models training/output/exp01/models
```

- 去掉 `--parallel` 可串行训练。用 `--detector-device` 和 `--recognition-device` 分别指定设备。省略 `--target` 时，有配方只训识别器，无配方默认两者都训。
- `--recognition-weights` 指定初始权重，优化器重新初始化。续训 SVTR-T 见[断点恢复](recognition/svtr/README.md#查看进度与续训)。仅导出已有权重用 `training export`。
- `--color` 仅在另行配置颜色库时使用。选模后冻结读号参数，用[五色库](data/README.md#颜色辅助训练)补训颜色头 15 轮。`--color-only` 只训颜色头，需指定 `--target recognition` 并去掉 `--recipe`。

需要同时验证检测器时，复用同一份合成数据。

```bash
uv run --locked -m training train --data training/output/toy-data --run toy --parallel \
  --detector-epochs 1 --detector-size 320 --detector-batch 2 --recognition-epochs 1 --recognition-batch 2
uv run --locked -m training evaluate --data training/output/toy-data --run toy
uv run --locked -m unittest discover -s training/checks
```

</details>

<details>
<summary>检查评测数据</summary>

正式训练前用 `uv run --locked -m training.evaluation` 检查标注和字表。

[四个公开来源](data/README.md#分来源评测) · [评测方法](../docs/research.md#评测协议) · [参数说明](cli.py) · [参考模型评测](../experiments/README.md#先测现有模型) · [Mac 后台队列](../experiments/ocr/README.md#macos-后台运行)

</details>
