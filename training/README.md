# 模型训练与评测

[文档导航](../docs/README.md) · [没有数据集，先跑一次](#快速验证) · [首次建库](data/README.md#从原包建库) · [对照实验](../experiments/README.md#第一个对照实验)

YOLO 从整车图中找车牌，OCR 从车牌裁图中读号码。两者各自训练，都按下面三步走。

| 阶段 | YOLO 定位 | OCR 读号 |
| --- | --- | --- |
| 训练 train · 学习 | 用整车训练图和标注四角更新权重 | 用训练配方选中的车牌和号码更新权重 |
| 验证 val · 选权重 | 用固定验证图比较各轮定位效果 | 用固定验证牌比较各轮整牌全对率，选出权重 |
| 测试 test · 报成绩 | 在留出的整车图上报定位精确率、召回率 | 固定权重后，在留出的车牌上报整牌全对率 |

**研究目标是单模型读号：白天 ≥99.5%，夜晚 ≥98.5%。** 输入标注裁图，一块牌的号码全部读对才算成功。整车图从定位到读号的成绩单列，漏检计错。

查看每个来源的用途和数量见[数据清单](data/README.md#训练验证测试清单)。内部 test 用于项目内对照，公开基准用于逐来源比较，自采 custom 用于实拍检验。三份成绩分别报告。

## 准备数据

所有命令在仓库根目录运行。首次使用时，用 uv 同步 Python 3.12 环境。默认数据根目录为 `~/Documents/data/datasets/lpr`，可用 `PLATE_ROOT` 或 [datasets.toml](datasets.toml) 修改。

```bash
uv sync --locked
uv run --locked -m training paths
uv run --locked -m training check --source detection
uv run --locked -m training sample --recipe baseline
```

[数据清单](data/README.md)划分训练、验证和测试集。[配方](recipes/README.md)控制训练来源、采样和增强。`sample` 只预览抽样计划。下文带 `--recipe mixed --color` 的示例需要 CLPR 和独立五色库。只有公开主库时改用 `--recipe baseline` 并去掉 `--color`，或直接跑[第一个对照实验](../experiments/README.md#第一个对照实验)。

## 选择模型

| 模型与完整训练命令 | 训练方式 | 主要产物 |
| --- | --- | --- |
| [YOLO26s Pose](detector/README.md#全量训练与导出) | 整车图，全网训练定位四角和单双层 | `pose26.onnx` |
| [SpatialAttention](recognition/spatial_attention/README.md#运行和产出) | 从 ClearLPR 微调上下文、分类器和颜色头 | `recog_spatial_attention.onnx` |
| [CNN + CTC](recognition/cnn_ctc/README.md#训练与选模) | 原版微调或 `--ctc-scratch` 从零训练 | `recog_cnn_ctc.onnx` |
| [SVTR-T](recognition/svtr/README.md) | 全网训练，可加邻字辅助监督 | `recog_svtr.onnx` |
| [TransLPRNet](recognition/translprnet/README.md#训练命令) | 联合训练视觉编码器和逐字解码器 | `recog_translprnet.onnx` |
| [PTN](geometry/README.md) | 先训练正视图分类器，再训练角点回归器 | `ptn.onnx` |

## 训练与评测

[统一评测](../docs/research.md#评测协议)区分原裁图、标注版式和预测版式。正式训练前用 `uv run --locked -m training.evaluation` 检查各来源的标注和字表上限。

### Mac 本地训练

在 Mac 终端进入项目根目录，先完成[数据准备](#准备数据)。以下前台命令逐条执行，训练完成后再做评测。需要关掉终端继续跑四组消融时，使用 [Mac 后台队列](../experiments/ocr/spatial_attention/context/README.md#mac-后台队列)。

以 SpatialAttention 为例。每次新训练使用不同的 `--run` 名称。`--device mps` 使用 Mac GPU，省略时默认 CPU。CTC 损失和 ONNX 验证在 CPU 上执行。

```bash
uv run --locked -m training train --target recognition --recognizer spatial_attention \
  --run spatial01 --recipe baseline --device mps --recognition-epochs 15 --recognition-batch 32
```

### Linux GPU 训练

在服务器上[准备 CUDA 环境并提交训练](../experiments/linux/README.md)。启动器用物理卡号分配任务，每张卡独立训练。`context-06` 队列会自动评测并汇总。

### 单模型评测

普通训练完成后，在训练机器的项目根目录执行。将下方的 `spatial01` 换成实际运行名。

```bash
uv run --locked -m training evaluate --run spatial01
uv run --locked -m training.benchmark all --models training/output/spatial01/models \
  --by-province --workers 4 --output training/output/spatial01/benchmarks
```

`evaluate` 评内部留出集。`benchmark all` 用标注裁图逐一评测[五个公开来源](data/README.md#分来源评测)，`--by-province` 另列各省首字和整牌全对率。要对照原版，使用 `--recognizer clearlpr` 或 `--recognizer cnn_ctc_ref` 替代 `--models`。

## 组合训练与可选参数

检测器使用整车图，识别器按标注四角取图，两者可独立训练。需要同时验证定位和读号时运行以下命令。

```bash
uv run --locked -m training train --target both --run exp01 --parallel --device mps \
  --recognizer spatial_attention --recipe mixed --detector-batch 8 --recognition-batch 32
uv run --locked -m training evaluate --run exp01
uv run --locked -m tests.demo /path/to/car.jpg --models training/output/exp01/models
```

- 去掉 `--parallel` 可串行训练。用 `--detector-device` 和 `--recognition-device` 分别指定设备。省略 `--target` 时，有配方只训识别器，无配方默认两者都训。
- `--recognition-weights` 指定初始权重，优化器重新初始化。续训 SVTR-T 见[断点恢复](recognition/svtr/README.md#查看进度与续训)。仅导出已有权重用 `training export`。
- `--color` 选模后冻结读号参数，默认用[五色库](data/README.md#颜色辅助训练)补训颜色头 15 轮。`--color-only` 只训颜色头，需指定 `--target recognition` 并去掉 `--recipe`。

## 产物与监控

[初始权重](pretrained/README.md)放在 `training/pretrained/`。训练结果写入 `training/output/<run>/`，经[验收和人工确认](configs/README.md#确认发布)后才会更新应用使用的公共模型。

| 文件 | 用途 |
| --- | --- |
| `run.json` | 生效配置、源码、数据与权重摘要 |
| `detector/best.pt`、`recognition/recog_<模型名>.pt` | 最佳检查点 |
| `detector/fit/results.csv`、`recognition/validation.json` | 逐轮验证和选模记录 |
| `models/` | 检测或识别 ONNX，识别器配套 `interface.json` |
| `test.json`、`benchmarks/` | 内部与分来源结果，组合实验另有 [`cascade_accuracy`](../docs/research.md#指标与分母) |

## 训练看板

**Mac 本地训练**时，另开终端在项目根目录运行 `uv run --locked --no-sync --offline -m training.monitor`，再打开[本机看板](http://127.0.0.1:8765/)。每 5 秒刷新一次，按 Ctrl+C 只关闭此看板。

**Linux 服务器训练**时，通过 [SSH 转发](../experiments/linux/README.md#在-mac-查看远端看板)访问服务器的 `18765`。本机看板只读本机的 `training/output/`。

「任务队列」显示当前阶段、等待条件和已完成组数。「展开明细」可查看各实验组，手动切换后点「跟随任务」返回当前实验。基线只评测，不计入训练组数。队列状态以运行锁和阶段记录为准，独立实验超过 5 分钟未写入记录时显示「等待更新」。

## 快速验证

从[示例识别](../docs/README.md#第一次运行)进入仓库后，用 CPU 训练一轮 SpatialAttention。以下命令不依赖共享库。Mac 默认使用系统字体，Linux 需先将 `PLATE_CJK_FONT` 和 `PLATE_LATIN_FONT` 分别设为本机支持中文和拉丁字符的字体文件路径。

```bash
uv sync --locked
uv run --locked -m training.data.synthetic training/output/toy-data
uv run --locked -m training train --target recognition --data training/output/toy-data \
  --run toy-ocr --recognizer spatial_attention --device cpu --recognition-epochs 1 --recognition-batch 2
uv run --locked -m training evaluate --data training/output/toy-data --run toy-ocr
```

训练、验证、测试各 4 张。检查 `training/output/toy-ocr/` 下的 `recognition/validation.json`、`models/recog_spatial_attention.onnx` 和 `test.json`。测试报告的 `counts.plates` 应为 4。这里只验证流程，整牌正确数为零也可能正常。再次运行可复用已有的 `toy-data`，跳过生成命令，换一个新的运行名并同步更改评测命令。

需要同时验证检测器时，复用同一份合成数据。

```bash
uv run --locked -m training train --data training/output/toy-data --run toy --parallel \
  --detector-epochs 1 --detector-size 320 --detector-batch 2 --recognition-epochs 1 --recognition-batch 2
uv run --locked -m training evaluate --data training/output/toy-data --run toy
uv run --locked -m unittest discover -s training/checks
```

[参数定义](cli.py) · [模型原理](recognition/README.md) · [训练消融](../experiments/ocr/README.md) · [推理消融](../experiments/inference/README.md)
