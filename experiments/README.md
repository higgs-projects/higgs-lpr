# 怎样把车牌识别率提高到 99.5%？

先看整块车牌。假设白天和夜晚各测 1,000 块实拍车牌，**白天要读对 995 块（99.5%），夜晚要读对 985 块（98.5%）**。只错一个汉字也算整牌错误。这里按人工标注裁好车牌，单独测读号。相机能否拍到、YOLO 能否找到，另外评测。

**建议顺序**　[查训练起点](#哪些模型需要从头训练) → [选数据](#基线和实验分别用哪些数据) → [测现有模型](#先测现有模型) → [按错误选实验](#按错误选实验) → [做第一次对照](#第一个对照实验) → [验收](#怎样确认达到目标)。

复现已有研究，直接看[专项实验和运行命令](#专项实验需要什么)。用[基础配方](../training/recipes/README.md)选数据，用[实验增量配方](ocr/recipes/README.md)定义各组改动。验证通过后可[导出完整配方](ocr/recipes/README.md#把实验配方交给正式训练)，交给正式训练。

## 哪些模型需要从头训练

| 模型 | 刚克隆仓库，训练从哪里开始 | 拿谁作对照 |
| --- | --- | --- |
| [CNN + CTC](../training/recognition/cnn_ctc/README.md#训练与选模) | 用 we0091234 的 plate_color 权重微调，字表从 78 类扩到 86 类 | 原版 `cnn_ctc_ref`。加 `--ctc-scratch` 可另训一组，检查预训练的价值 |
| [SpatialAttention](../training/recognition/spatial_attention/README.md#运行和产出) | 用 ClearLPR 的读号权重微调，颜色头从头训练 | 原版 `clearlpr`，只比号码 |
| [SVTR-T](../training/recognition/svtr/README.md#训练与评测) | **从头训练**。可另加 `--svtr-guidance`，观察相邻字符监督是否有用 | 自己训练的第一版。历史 A–F 用的是上一轮最佳权重 |
| [TransLPRNet](../training/recognition/translprnet/README.md#训练命令) | **从头训练**。可单独训练 [PTN](../training/geometry/README.md#训练评测和-demo) 做透视矫正 | [固定识别器，比较矩形裁图和 PTN 校正](ocr/README.md#ptn-裁图对照) |

[训练初始权重](../training/pretrained/README.md)是 `.pt` 文件。另有一个 `detector.pt` 用于[定位训练](../training/detector/README.md#全量训练与导出)。仓库里的 SVTR-T 和 TransLPRNet 已有能直接读号的 **ONNX 快照**，要继续训练则需自己保存的同架构 `.pt`。

## 基线和实验分别用哪些数据

基线就是用来比较的那一组。比如要研究省份均衡，基线和实验组都看同一批车牌，只改每块牌被抽到的次数。要研究新增数据的作用，就固定训练步数，只换补充来源。

| 做什么 | 训练用什么 | 用什么选模型 | 最后测什么 |
| --- | --- | --- | --- |
| 原版及仓库模型作参考 | 不训练，直接读取现有权重 | 不重新选轮 | 同一批公开测试牌，按来源分开报 |
| 第一个对照实验 | CCPD2019、CCPD2020、CRPD 的 train，比较自然补抽与省份均衡 | 三库固定 val | 内部 test 和公开评测分开报 |
| 补充实拍或合成牌 | 上述三库加 CLPR、GLPD 或 CBLPRD，具体见[配方表](#换数据做实验) | 沿用三库 val | 与对照组完全相同 |
| 检查实际使用效果 | 不拿自采测试图训练 | 不用自采测试图调参数 | 最后用独立的 [custom](../training/data/README.md#custom) 复核 |

**公开评测**逐个测 CCPD2019（保留 Blur）、CCPD2020、CRPD、CLPD。CBLPRD 的合成验证集单列。CLPR 用来补训练图，CLPD 整库留作测试。[各划分数量](../training/data/README.md#训练验证测试清单)和[各来源评测数量](../training/data/README.md#分来源评测)不同，不能把两张表相加。

<details>
<summary>旧实验到底用了哪些训练图？为什么同叫 mixed，数量却不同？</summary>

| 保存的运行记录 | 读号训练池 | 选模型 |
| --- | --- | --- |
| 三模型 mixed-01 基线、spatial-02、ocr-05 的 B–F | [324,216 块，含历史 custom](ocr/README.md#复现-ocr-05-实验) | 22,438 块验证牌 |
| spatial-03、spatial-04 | 从上面划出 16,312 块做开发集，剩下 307,904 块训练 | 固定验证集和开发集共同选轮 |
| context-06 的 frozen 组 | 310,102 块。CCPD2019 141,109、CCPD2020 1,985、CRPD 23,472、CLPR 143,536，不含 custom | 按验证集整牌正确数选轮 |

数字来自各组的 `run.json`。训练池大小是可选样本数，每轮实际抽取 262,144 次。三批数据都没有加入合成训练图。旧组与新组相差的不止网络结构，不能将跨轮涨跌全部归因于某一层。

</details>

## 先测现有模型

### 1. 检查数据

从仓库根目录运行。首次使用先[从 ZIP 建库](../training/data/README.md#从原包建库)。已有数据时，确认 `PLATE_ROOT` 指向包含 `manifests/` 的目录。

```bash
uv sync --locked
uv run --locked -m experiments.run check
```

确认打印的目录正确，`training_overlap` 的两项都是 0。[脚本](run.py)调用现有训练器和评测器。每条命令末尾加 `--help` 查看中文参数说明。除只读的 `compare` 外，都可加 `--dry-run` 预览命令。

### 2. 用两张图试跑

```bash
uv run --locked -m experiments.run reference --model all --source crpd --limit 2 --output training/output/check-01
uv run --locked -m experiments.run compare training/output/check-01
```

`--model all` 依次试六个现成模型。只看原版时填 `cnn_ctc_ref` 或 `clearlpr`。`--source crpd` 选 CRPD，`--limit 2` 只读前两张图，一张图可以有多块牌。`--output` 是新建的报告目录，已有目录不会被覆盖。

<details>
<summary>3. 保存完整的参考成绩（全量评测，耗时较长）</summary>

以原版 ClearLPR 和原版 CNN + CTC 为例。去掉 `--limit` 后会完整评测，耗时较长。两个模型要用相同的评测来源。直接调用 [training.benchmark](../training/benchmark.py) 时，用 `--recognizer clearlpr` 或 `--recognizer cnn_ctc_ref` 替换 `--models` 参数及其路径，为每个模型指定独立的 `--output` 目录。

```bash
uv run --locked -m experiments.run reference --model clearlpr --source all --output training/output/ref-clear
uv run --locked -m experiments.run reference --model cnn_ctc_ref --source all --output training/output/ref-ctc
uv run --locked -m experiments.run compare training/output/ref-clear training/output/ref-ctc
```

`--source all` 指五个公开来源。也可以只选 `ccpd2019`、`ccpd2020`、`crpd`、`clpd` 或 `cblprd`。`--workers` 控制 CPU 并行数，默认 1。上游模型的训练样本未逐张核实，排名只说明这些权重在指定数据上的表现。

</details>

## 按错误选实验

先用验证集和开发集找原因。一次只改一个因素。测试集留到方案确定后再报成绩。

| 看到了什么 | 先试什么 | 怎样判断有用 |
| --- | --- | --- |
| 号码后半段对，首字常错，比如皖读成川 | [省份均衡](#第一个对照实验)，再看[首字单独训练](ocr/spatial_attention/province/README.md#数据与执行) | 看各省首字准确率、皖川双向混淆和其他省份新增错误 |
| 模糊牌、弱光牌错得多 | [按清晰度分组](ocr/quality/README.md)，比较[补充数据与难例](#换数据做实验) | 同一清晰度下看整牌准确率，检查清晰牌是否退步 |
| 连续两个 8 只读出一个，或七位变八位 | [SVTR-T 解码检查](ocr/svtr/README.md#长度与重复字符诊断)或 [SpatialAttention 长度实验](ocr/spatial_attention/README.md#全量消融与选模) | 看长度错误数和含连续重复字符的整牌全对率 |
| 人工裁图读得准，整车照片读错 | [比较裁图和 PTN](ocr/README.md#ptn-裁图对照)，再[逐项关闭应用规则](inference/README.md#复现评测) | 另算漏检、救回、误伤和耗时，单模型成绩保持独立 |

## 第一个对照实验

**让模型多见一些少见省份的车牌，首字会读得更准吗？** 用 SpatialAttention 做两次独立微调，均从 ClearLPR 开始。每组 15 轮，每轮抽 262,144 次，批量 32，种子 3912。

### 1. 先看抽到了什么

```bash
uv run --locked -m experiments.run sample --recipe baseline
uv run --locked -m experiments.run sample --recipe balanced
```

`--recipe` 选[采样配方](../training/recipes/README.md)。对比时先看 `sources` 和 `real` 是否相同，再看 `epochs[0].prefixes`。以下是一次实际预览，表里的出现次数包含重复抽样。

| 第一轮 | 可选训练牌 | 抽取总次数 | 皖 | 川 |
| --- | ---: | ---: | ---: | ---: |
| baseline | 166,566 | 262,144 | 218,657 | 15,677 |
| balanced | 166,566 | 262,144 | 155,243 | 18,712 |

两组看的是同一批牌。皖牌少抽了 63,414 次，川牌多抽了 3,035 次。模型能否读得更准，要看下一步的验证结果。

### 2. 训练两组

[Mac](../training/README.md#mac-本地训练) 执行 `device=mps`。[Linux](linux/README.md#服务器环境) 执行 `export device=cuda CUDA_VISIBLE_DEVICES=0`，把 0 换成空闲卡号。然后在同一终端逐条执行。第一行只预览，不训练。确认参数后执行后两条，第一组成功后再跑第二组。

```bash
uv run --locked -m experiments.run train --model spatial_attention --recipe baseline --run sa-base --device "$device" --dry-run
uv run --locked -m experiments.run train --model spatial_attention --recipe baseline \
  --run sa-base --device "$device" --epochs 15 --batch 32
uv run --locked -m experiments.run train --model spatial_attention --recipe balanced \
  --run sa-balanced --device "$device" --epochs 15 --batch 32
```

| 参数 | 填什么 |
| --- | --- |
| `--model` | 选择网络，支持 `spatial_attention`、`cnn_ctc`、`svtr`、`translprnet` |
| `--recipe` | 决定训练数据和抽样方式。它不改变验证集和测试集 |
| `--run` | 给本次训练取一个新名字。结果保存在 `training/output/名字/`，后续评测用同一个名字 |
| `--device` | `mps` 使用 Mac GPU，`cuda` 使用 NVIDIA GPU，`cpu` 用于小规模验证 |
| `--epochs`、`--batch` | 默认训练 15 轮，每次更新用 32 块牌。比较抽样方式时两组保持一致 |

<details>
<summary>换成 CNN + CTC、SVTR-T 或 TransLPRNet 怎么跑？</summary>

下面每条命令是一次独立训练，按需选用。先设置上文的 `device`，都使用相同的三库训练集。

```bash
uv run --locked -m experiments.run train --model cnn_ctc --recipe baseline --device "$device" --run ctc-base
uv run --locked -m experiments.run train --model cnn_ctc --recipe baseline --device "$device" --run ctc-random --ctc-scratch
uv run --locked -m experiments.run train --model svtr --recipe baseline --device "$device" --run svtr-base
uv run --locked -m experiments.run train --model svtr --recipe baseline --device "$device" --run svtr-neighbor --svtr-guidance
uv run --locked -m experiments.run train --model translprnet --recipe baseline --device "$device" --run trans-base
```

`--ctc-scratch` 让 CNN + CTC 从随机参数开始。训练器同时改变初始学习率，因此这组比较的是两套训练方案。`--svtr-guidance` 给 SVTR-T 加邻字监督，导出时去掉辅助头。TransLPRNet 这里先跑同等步数，另有 [200 轮训练示例](../training/recognition/translprnet/README.md#训练命令)。

</details>

### 3. 验证选轮，再测试

训练时每轮自动验证。打开 `training/output/sa-base/recognition/validation.json` 和另一组的同名文件，用验证结果选轮。确定方案后再运行以下命令。

```bash
uv run --locked -m experiments.run evaluate --run sa-base
uv run --locked -m experiments.run evaluate --run sa-balanced
uv run --locked -m experiments.run benchmark --run sa-base --source all --output training/output/test-base
uv run --locked -m experiments.run benchmark --run sa-balanced --source all --output training/output/test-balanced
uv run --locked -m experiments.run compare training/output/ref-clear training/output/test-base training/output/test-balanced
```

`evaluate` 测内部测试集，写入运行目录的 `test.json`。`benchmark` 按来源分别打分。`compare` 接收一个或多个报告目录，打印同一来源的正确数、总数、整牌和首字成绩。如果没跑原版，去掉 `training/output/ref-clear`。

**怎样下结论？** 如果各省首字平均提高，但整牌全对率下降，先在报告的 `provinces` 查哪些省份退步，再看 `confusion` 里的首字混淆。不要只凭一个指标替换应用模型。[记录本次结果](../docs/experiment-template.md)。

## 换数据做实验

复用上面三步。先换 `--recipe` 预览，再换 `--run` 训练，最后用新的 `--output` 目录评测。下表中的“主库”指 CCPD2019、CCPD2020 和 CRPD。

| 想知道什么 | 基线配方 → 实验配方 | 实验组如何选数据 |
| --- | --- | --- |
| 省份均衡有用吗 | `baseline` → `balanced` | 主库不变。前者按图等概率补抽，后者提高少见省份的权重，并限制同号重复 |
| 合成图有用吗 | `balanced` → `synthetic` | 主库加每轮 43,008 张 CBLPRD 训练裁图 |
| 多练错题有用吗 | `synthetic` → `hard_examples` | 数据不变。把参考模型在训练集上读错的样本补抽权重乘 5 |
| 有更多实拍图后，合成图还有用吗 | `mixed` → `mixed_glpd` 或 `mixed_cblprd` | 两边都用主库和 CLPR。实验组每轮加入 15,500 张 GLPD 或 14,336 张 CBLPRD |

需要小规模预试时，可在 `training train` 中去掉 `--recipe`，改用 `--recognition-prefix-cap 5000 --seed 3912`。在上述主清单中会保留 31,077 张。训练步数会改变，结果应单列。

补充源需[单独准备](../training/data/README.md#clpr-与-glpd)，用 CBLPRD 训练还需准备 `datasets/cblprd/crops/`。`mixed` 还限制单省最多占 30%，直接和 `balanced` 比会同时改变数据来源和采样方式。要单独看 GLPD 的影响，用 `mixed` 和 `mixed_glpd`，保持验证集、测试集和训练步数一致，按省报告结果。[查看全部配方](../training/recipes/README.md)。

<details>
<summary>如何比较是否补抽困难样本</summary>

先准备 CBLPRD 训练裁图，按上文设置 `device`。两组共用同样的合成图配额。这里用 `synthetic` 作基线，`hard_examples` 作实验组。

```bash
uv run --locked -m experiments.run sample --recipe synthetic
uv run --locked -m experiments.run sample --recipe hard_examples
uv run --locked -m experiments.run train --recipe synthetic --run sa-synthetic --device "$device" --model spatial_attention
uv run --locked -m experiments.run train --recipe hard_examples --run sa-hard --device "$device" --model spatial_attention
```

两组验证完成后，复用上面的评测步骤，把运行名换成 `sa-synthetic` 和 `sa-hard`。需要单独看模糊场景时，用 `--source ccpd2019`，查看报告中 `subsets` 下的 Blur 子集。

</details>

## 专项实验需要什么

以下是已有研究。点击最后一列可直接找到运行命令。旧队列会核对历史文件，单独克隆 Git 仓库无法复现全部实验。

| 实验 | 做了哪些对照 | 数据和前置条件 | 如何运行 |
| --- | --- | --- | --- |
| spatial-02 | 6 组，对比只练颜色、上下文、分类器、长度、重复及组合 | 与上一轮完全相同的 mixed 样本和顺序，另需五色库、原版报告 | [Mac 准备和启动](ocr/spatial_attention/README.md#全量消融与选模) |
| spatial-03 | 3 组，依次扩大可训练的网络范围 | 从上一阶段的实拍数据划出开发集，需 02 完成日志和颜色权重 | [Mac 解冻实验](ocr/spatial_attention/vision/README.md#运行与恢复) |
| spatial-04 | 4 组，分别尝试首字监督、易混淆字、裁框扰动及组合 | 复用 03 的划分和抽样顺序 | [Mac 首字实验](ocr/spatial_attention/province/README.md#数据与执行) |
| ocr-05 | 三个模型各做 A–F，A 只测，B–F 独立训练 | [旧 mixed-01 样本池](ocr/README.md#复现-ocr-05-实验)含历史 custom，依赖 04 的计划和上轮权重 | [分组](ocr/README.md#对照设计) · [Mac 运行](ocr/README.md#运行三模型队列) |
| context-06 | 冻结上下文、降低学习率、隔离首字、首字加门控 | 当前 mixed 加字符形变，需五色库、D 组记录和逐牌 CSV | [前置文件](ocr/spatial_attention/context/README.md#启动前) · [Mac](ocr/spatial_attention/context/README.md#mac-后台队列) · [Linux 双卡](linux/README.md#双卡实验队列) |

## 怎样确认达到目标

本机恢复的 `custom` 批次中，5,143 张有牌图里能确认白天的有 166 张，夜晚 0 张，时段未知 4,977 张。另有 46 张无牌图。这个批次无法验证夜晚 98.5% 的目标。白天可用于独立评测的数量还取决于具体模型。

先按[自采测试说明](../training/data/README.md#custom)核查每个模型的训练、验证和调参历史。以下示例中的 `sa-balanced` 是已导出模型的运行名。

```bash
uv run --locked -m training.data.custom_history --model models/reference/SunlifeV/recog_clearlpr.onnx
uv run --locked -m training.data.custom_history --model training/output/sa-balanced/models/recog_spatial_attention.onnx
```

只有两边都有 `ocr_roles.test` 时才做独立评测。比较命令会核对实际图片和标注是否相同。独立样本不同的报告分开看。

```bash
uv run --locked -m experiments.run reference --model clearlpr --source custom --output training/output/road-ref
uv run --locked -m experiments.run benchmark --run sa-balanced --source custom --output training/output/road-new
uv run --locked -m experiments.run compare training/output/road-ref training/output/road-new
```

原版权重缺少完整历史时，可以这样看排错结果。报告的 `custom_history.roles` 分开统计已知重叠和待核实图，排错成绩不参与验收。

```bash
uv run --locked -m experiments.run reference --model clearlpr --source custom --diagnostic --output training/output/road-check
```

在各来源的报告里，`total.exact_per_plate` 是整体成绩。昼夜要分别看 `time_of_day.day` 和 `time_of_day.night` 中的 `plates`、`exact` 和 `meets_target`。没有可靠时段的样本归入 `unknown`。没有样本时只能写“未测”。

旧报告里的 `required_995`、`additional_exact`、`gap_pp` 分别表示按统一 99.5% 目标所需的正确数、还需读对的块数和差距（百分点）。昼夜分别按[当前目标](../docs/research.md#判断是否达标)判定。

注意 [CRPD 的 34 条未决标注](../docs/research.md#评测协议)。当前 SpatialAttention 在完整集上的理论上限为 4,330 / 4,364，约 **99.22%**。保留完整集成绩，复核子集另报。这个上限不能替代昼夜成绩。正式发布另有[验收条件](../training/configs/README.md#选择候选模型)。
