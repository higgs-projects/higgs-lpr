# 推理策略消融

固定已发布的 YOLO26、SpatialAttention 和补读权重，逐项关闭[识别规则](../../apps/shared/inference/settings.md)，在同一批整车图上比较正确数、误伤和耗时。回放使用 Apple C++ 引擎和单线程 ONNX Runtime CPU，无需训练或 MPS。

## 复现评测

在 Mac 仓库根目录使用已同步的 uv 环境。缺少 Apple 原生库时先运行 `python3 apps/ios/prepare.py`。

```bash
uv run --locked --no-sync python -B -m unittest experiments.inference.test_ablation
uv run --locked --no-sync bash experiments/inference/run.sh experiments/inference/build/study-01 --per-source 96
```

`study-01` 是本次运行目录名。`--per-source 96` 表示从 CCPD2019、CCPD2020、CRPD、CLPD 各抽取最多 96 张主评测图片。

[脚本](run.sh)校验规则、编译[回放程序](Replay.cpp)并准备模型。输出目录默认是 `experiments/inference/build/run`，重复实验请换新目录。用 `--root /path/to/lpr` 指定数据集。

| 子目录 | 对照方法 | 正确条件 |
| --- | --- | --- |
| `photo/` | 单牌照片，对比标注裁图、关闭八项、默认流程和逐项关闭 | 端到端取首个有效读数，四边形 IoU ≥ 0.5 且整牌全对 |
| `multi/` | CRPD 多车图，预选一块双行牌、警牌或第二位 O 的车牌 | 按返回顺序取首个 IoU ≥ 0.5 的框，号码与目标完全一致 |
| `static/` | 默认三帧、两帧、四帧、关闭中心补扫、关闭警牌确认 | 每次将模拟时间推进 300 毫秒，同一画面最多输入四次，确认即停。首个有效结果须匹配目标和号码 |

每个子目录的 `summary.md` 是报告，`protocol.json` 和 `sample.txt` 记录实验条件与样本顺序，`scores.jsonl` 保存逐图得分。已有得分可用[报告脚本](report.py)重新汇总。

```bash
uv run --locked --no-sync python -B -m experiments.inference.report experiments/inference/build/study-01/photo
```

## 抽样与计分

[抽样器](ablation.py)以种子 3912 从 CLPD 留出集和 CRPD、CCPD2019、CCPD2020 测试集默认各抽最多 96 张有效单牌图，额外特殊牌单列。按号码、图像和父图摘要排除本地检测与识别训练集、验证集及 CLPR、GLPD 索引和 custom 的索引、散图、各来源清单与已发布采集批次，再跨来源去重。精确查重无法排除近重复帧和未知的预训练重叠。

- **单模型**　`ocr` 用标注四角直接读号，跳过检测、格式过滤、补读和 0/O 修正。
- **端到端**　`full` 使用默认流程。`base` 保留常规 640、960 定位和格式筛选，关闭强光补扫、暗牌提亮、扩框、强光 CTC 补读、单行补读、警牌补读、格式异常补读和 0/O 修正。其余组各关一项。未返回有效读数计错，待核对裁图不算成功。
- **专项**　多车图排除已选号码和图片，触发次数按整图统计。静态回放复用引导框内每来源最多 8 张主样本和额外特殊牌，无法衡量真实视频的运动、串号或温升。
- **计时**　前两张各额外预热一次，每图轮换实验顺序。计入预处理、检测、读号、按需加载补读模型和后处理，排除解压、图片解码、主模型初始化、绘制及帧间等待。

## 如何读报告

以关闭某项为参照，开启后由错变对算**救回**，由对变错算**误伤**。误伤率以关闭时正确数为分母，新增错误读数只统计无输出变为错读。净增百分点为 `100 × (救回 − 误伤) / 样本数`。耗时差取默认流程减去关闭后的配对均值。零触发缺少判断依据，单项收益不能相加。

[历史回放](results.md)只测了七项，未测格式异常补读。新实验以 `protocol.json` 中的 `arms` 为准。

[引擎流程](../../docs/architecture.md) · [真机验证](../../docs/validation.md) · [实验指南](../README.md)

## 单模型评测后端对照

[compare_backends.py](compare_backends.py) 在相同的原图、标注四角和 ONNX 权重上，对照历史 Python 评测和共享 C++ 引擎。每个来源独立按固定种子抽图，多牌图逐牌计数。OCR 使用真值四角；640 单次定位只比较候选框，与 OCR 计分独立。C++ 直接调用 `detectOnly` 和 `recognize`，关闭第二位字符替换，跳过应用补扫、补读、候选筛选和多帧确认。

```bash
uv run --locked --no-group train -m experiments.inference.compare_backends \
  --models training/output/ocr-05-spatial-attention-f/models --seed 3912 --per-source 64
```

报告包含来源索引、样本和权重摘要。对照另一识别模型时可加 `--ocr-only` 跳过相同检测器的复测。`python_exact` 和 `native_exact` 的分母均为 `plates`；`different_text` 统计预测不一致，`gained`、`lost` 分别统计改对、改错。`same_input_disagree` 统计把原生裁图像素送回 Python 后仍不同的读数。实测见[历史权重配对结果](backend-comparison.md)。
