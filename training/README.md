# 模型训练与评测

[识别模型总览](recognition/README.md)收录每条路线的架构图、张量尺寸、参数量、训练方法和选模规则。从项目根目录运行。手机默认使用 **YOLO26s Pose + SpatialAttention**。只研究裁图读号时，可以跳过检测器训练。

| 模型 | 数据与输入（宽 × 高） | 本项目更新的参数 | 主要产物 |
| --- | --- | --- | --- |
| [YOLO26s Pose](detector/README.md) | 整车图，默认长边 640 | 检测主干、特征融合层、预测头 | `pose26.onnx` |
| [SpatialAttention](recognition/spatial_attention/README.md) | 160 × 64 RGB 裁图 | 字符上下文层、分类器、颜色头 | `recog_spatial_attention.onnx` |
| [CNN + CTC](recognition/cnn_ctc/README.md) | 168 × 48 BGR 裁图 | 全部卷积、序列头、颜色头 | `recog_cnn_ctc.onnx` |
| [SVTR-T](recognition/svtr/README.md) | 168 × 48 BGR 裁图 | 局部与全局混合、CTC 读号、底色分类 | `recog_svtr.onnx` |
| [TransLPRNet](recognition/translprnet/README.md) | 224 × 224 RGB 裁图 | 视觉编码器、适配器、文本解码器、底色分类 | `recog_translprnet.onnx` |
| [PTN](geometry/README.md) | 整车标注生成的 94 × 24 RGB 粗框 | 正视图分类器与角点回归器分两阶段训练 | `ptn.onnx` |
| [双尺度 Transformer](recognition/dual_scale_transformer/README.md) | 同一原图裁出 160 × 64 和 320 × 128 两种视图 | 共享主干、空间头、Transformer 和启用的颜色头 | PyTorch `recog_dual_scale_transformer.pt` |

## 数据和输出

```bash
uv sync --locked
uv run --locked -m training paths
uv run --locked -m training check
```

[datasets.toml](datasets.toml) 默认读取 `~/Documents/data/datasets/lpr`，可用 `PLATE_ROOT` 切换。检测器、PTN 和双尺度教师读取 `manifests/detection`，单尺度识别器读取 `manifests/recognition`。`train` 更新参数，`val` 选模，固定模型后再评测 `test`。详见[数据划分和校验](data/README.md)。

每个实验使用新的 `--run` 名称。下文产物路径均相对 `training/output/<run>/`，初始权重放在 [training/pretrained/](pretrained/)。识别模型的初始权重和最佳检查点都用 `recog_<模型名>.pt`，导出文件用 `recog_<模型名>.onnx`。

**Mac GPU**　各训练器均可用 `--device mps` 启用 GPU，省略时使用 CPU。联合训练时该选项同时应用于两项任务，也可以用 `--detector-device` 和 `--recognition-device` 分别指定。识别器的颜色补训沿用所选设备。检测器中 MPS 暂不支持的算子可回退到 CPU。模型导出和 ONNX 验证在 CPU 上执行。

- `training train` 和 `training export` 生成 `run.json`，记录参数、依赖、源码与权重摘要。通过检查后写入 `training/output/<run>/models/`。
- `uv run --locked -m training publish --run exp01` 将该实验发布到[项目级 models/](../models/README.md)。指定 `--target recognition` 可只更新识别器。默认选择由 [selection.json](../models/selection.json) 控制。
- `training evaluate` 校验模型并生成 `test.json`。[指标定义](../docs/research.md#指标与分母)区分定位、裁图读号和整车级联。
- 双尺度 Transformer 使用独立的训练和评测入口，文件位置见[教师模型](#双尺度-transformer)。

## YOLO26s Pose

```bash
uv run --locked -m training train --target detector --run det01 \
  --device mps --detector-epochs 30 --detector-batch 8 --detector-size 640
uv run --locked -m training evaluate --run det01
```

[训练器](detector/train.py)从 [detector.pt](pretrained/README.md#检测权重来源) 初始化。将训练和验证图暂存到实验目录，根据四角计算外接框，生成归一化角点与单双层标签。每轮使用全部训练图，更新整个网络，按 YOLO 验证结果选模。结束后自动清理暂存图片和标签。

**产出**　`detector/fit/results.csv` 记录每轮指标，`detector/best.pt` 保存最佳权重，`models/pose26.onnx` 输出框、角点和布局。单独评测检测器时查看 `precision`、`recall` 和 `layout_accuracy`。

## SpatialAttention

默认端侧识别器同时输出号码和五类底色。第一组命令用于微调和评测，第二组用于直接导出预训练权重作为对照。

```bash
uv run --locked -m training train --target recognition --recognizer spatial_attention --run spatial01 --device mps \
  --recognition-epochs 15 --recognition-batch 192
uv run --locked -m training evaluate --run spatial01
```

[训练器](recognition/spatial_attention/train.py)从已带五色头的 [recog_spatial_attention.pt](pretrained/README.md#识别权重来源) 初始化。8 个字符位置通过并行空间注意力读取图像，底色分支复用卷积特征。先冻结主干与注意力，将字符特征、颜色特征和初始预测缓存在主存，按批送入所选设备，再用 AdamW 微调三个输出模块。初始模型读对的位置增加分布约束，降低遗忘风险。验证时要求 8 个位置含补位全部正确，平分时比较底色正确数。

**产出**　`recognition/validation.json` 记录每轮结果与选中轮次，`recognition/recog_spatial_attention.pt` 保存最佳权重。`models/recog_spatial_attention.onnx` 输出 8 组字符分数和 5 类底色分数，与 `models/interface.json` 一起使用。

```bash
uv run --locked -m training export --target recognition --recognizer spatial_attention --run spatial_base
uv run --locked -m training evaluate --run spatial_base
uv run --locked -m training.benchmark all --models training/output/spatial_base/models
```

## CNN + CTC

```bash
uv run --locked -m training train --target recognition --recognizer cnn_ctc --run cnn_ctc01 \
  --device mps --recognition-epochs 15 --recognition-batch 64
uv run --locked -m training evaluate --run cnn_ctc01
```

[训练器](recognition/train.py)默认从 [recog_cnn_ctc.pt](pretrained/README.md#识别权重来源) 初始化。若从零训练，增加 `--ctc-scratch` 并换用新实验名。每轮打乱训练清单，每块车牌使用一次。联合优化 CTC 损失和权重为 0.2 的底色损失。MPS 模式下卷积在 GPU 运行，CTC 损失在 CPU 计算并回传梯度。验证时合并相邻重复字符、去掉空白，按整牌全对数选模，平分时比较底色正确数。

**产出**　`recognition/recog_cnn_ctc.pt` 和 `recognition/validation.json` 保存权重、训练损失和验证记录。`models/recog_cnn_ctc.onnx` 输出 21 个时间步和 5 类底色分数。Python 评测和 Demo 根据 `models/interface.json` 选择 CTC 解码器。两端均支持项目 86 类字表和 CTC 解码。

## SVTR 与 TransLPRNet

[SVTR](recognition/svtr/README.md)保留 42 个水平时间步并用 CTC 解码。[TransLPRNet](recognition/translprnet/README.md)采用 MobileViTv3 和因果解码器。两者完整更新所有网络层。未提供匹配的预训练权重时随机初始化。示例轮数用于配置实验，准确率需以训练后实测为准。

```bash
uv run --locked -m training train --target recognition --recognizer svtr --run svtr01 \
  --device mps --recognition-epochs 30 --recognition-batch 32
uv run --locked -m training evaluate --run svtr01
uv run --locked -m training train --target recognition --recognizer translprnet --run trans01 \
  --device mps --recognition-epochs 200 --recognition-batch 32
uv run --locked -m training evaluate --run trans01
```

两组分别保存 `recog_svtr.pt` 和 `recog_translprnet.pt`，并自动导出配套 ONNX。重用检查点时传入 `--recognition-weights 路径`，训练将重新初始化优化器。只导出已有权重可使用 `training export --target recognition` 并指定同名识别器和检查点。

## 可选 PTN 校正

[PTN](geometry/README.md)先训练正视图分类器，再冻结分类器训练角点回归器。分类器只在训练阶段使用。校正模块与识别权重分开保存，可单独比较矩形框、矩形框加 PTN 和原始四角。

```bash
uv run --locked -m training.geometry.train --run ptn01 --device mps --batch 32 \
  --classifier-epochs 5 --epochs 100
uv run --locked -m training.benchmark all --models training/output/trans01/models \
  --ptn training/output/ptn01/models/ptn.onnx --output training/output/trans01/benchmarks
```

## 双尺度 Transformer

```bash
uv run --locked -m training.recognition.dual_scale_transformer.train --run dual_scale01 --device mps --epochs 4 --batch 32
uv run --locked -m training.recognition.dual_scale_transformer.evaluate \
  --folder training/output/dual_scale01/recognition --device mps > training/output/dual_scale01/test.json
```

[教师训练器](recognition/dual_scale_transformer/train.py)从 `recog_spatial_attention.pt` 加载视觉主干、空间头和颜色头，单独初始化 Transformer。每块车牌从原图按标注四角裁出两种分辨率，同步增强。低分辨率提供字符位置，高分辨率补充笔画。每轮遍历全部车牌，联合优化主读号、辅助读号和底色损失，检查主干各阶段均有更新。按验证集整牌正确数选模，平分时比较底色正确数。

**产出**　`recognition/recog_dual_scale_transformer.pt` 是教师权重，`recognition/fit.json` 记录配置、数据摘要、训练曲线和选中轮次，`recognition/layout.json` 保存训练组字符格式统计。评测默认向终端输出 JSON，上述命令通过重定向保存 `test.json`。教师暂不导出手机 ONNX。纯读号对照和难例强化见 [双尺度 Transformer 实验说明](recognition/dual_scale_transformer/README.md)。

## 组合训练与可选参数

同时训练检测器和 SpatialAttention 时，两项任务各用独立进程。移除 `--parallel` 可顺序执行。改用 CNN + CTC 时把 `--recognizer spatial_attention` 换成 `--recognizer cnn_ctc`。两进程共用 GPU 时可调低各自批量。

```bash
uv run --locked -m training train --run exp01 --parallel --device mps --recognizer spatial_attention
uv run --locked -m training evaluate --run exp01
uv run --locked -m tests.demo /path/to/car.jpg --models training/output/exp01/models
```

组合实验的 `models/` 包含两份 ONNX 和识别接口文件，`test.json` 增加整车定位并读对号码的 `cascade_accuracy`。只导出初始权重可用 `uv run --locked -m training export --run initial`。

| 参数 | 适用模型 | 作用与附加产物 |
| --- | --- | --- |
| `--recognition-width 512` | 空间注意力 | 调整字符上下文层宽度，可选 128、512、1024、4096，默认 128 |
| `--recognition-prefix-cap 5000` | 四种单尺度识别模型 | 按首字限制训练样本数，分布写入 `prefix-counts.json` |
| `--cblprd` | 四种单尺度识别模型 | 从合成训练组按类别抽样，默认每类最多 200 张，清单写入 `cblprd.jsonl` |
| `--color` | 五种识别模型 | 选模后冻结读号参数，在所选设备上用[独立五色库](data/README.md#颜色辅助训练)补训颜色头。默认 15 轮，按宏平均召回率选轮，更新 `recognition/recog_<模型名>.pt` 并写入 `recognition/color.json` |
| `--color-only` | 四种单尺度识别模型 | 配合 `--target recognition`，从初始权重出发只训练颜色头，跳过读号训练和 `validation.json` |

## 快速验证

以下命令用 12 张合成图检查训练、导出和评测。合成结果仅用于验证流程。

```bash
uv run --locked -m training.data.synthetic training/output/toy-data
uv run --locked -m training train --data training/output/toy-data --run toy --parallel \
  --detector-epochs 1 --detector-size 320 --detector-batch 2 --recognition-epochs 1 --recognition-batch 2
uv run --locked -m training evaluate --data training/output/toy-data --run toy
uv run --locked -m unittest discover -s training/checks
```

[完整参数](cli.py) · [权重来源](pretrained/README.md#识别权重来源) · [模型原理](../docs/research.md) · [Demo](../tests/README.md)
