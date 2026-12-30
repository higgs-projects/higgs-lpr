# 评测与结果解读

**目标是实拍车牌的单模型整牌全对率白天 ≥99.5%、夜晚 ≥98.5%。** 号码长度和每个字符都必须正确。底色、首字和端到端结果分别报告。网络结构与损失函数见[识别模型](../training/recognition/README.md)。

## 分来源评测

在仓库根目录执行。第一条用原版 ClearLPR 试读 CRPD 的前两张图，不需要训练。第二条使用[训练指南](../training/README.md#训练与评测)导出的模型跑四个公开来源。

```bash
uv run --locked -m training.benchmark crpd --recognizer clearlpr_ref --limit 2

run=clearlpr01
uv run --locked -m training.benchmark all --models "training/output/$run/models" \
  --by-province --workers 4 --output "training/output/$run/benchmarks"
```

- `all` 可换为下表任一来源。`--models` 指向候选目录，省略时读取[公共模型](../models/README.md)。原版 CNN + CTC 用 `--recognizer cnn_ctc_ref`。
- `--workers 4` 使用四路 CPU。`--limit` 限制图像条目数，一张图可有多块牌。限量结果仅用于排错。
- `--output` 按来源写 JSON，例如 `crpd.annotated.province.json`。不同模型用不同目录。`--by-province` 增加各省样本数、首字和整牌准确率、宏平均及混淆矩阵。

| 来源 | 评测范围 | 图像条目 | 车牌分母 |
| --- | --- | ---: | ---: |
| `ccpd2019` | test 六个子集，含 Blur | 141,982 | 141,982 |
| `ccpd2020` | green/test | 5,006 | 5,006 |
| `crpd` | single、double、multi 的 test | 2,507 | 4,364 |
| `cblprd` | 合成 val，按七种牌型统计 | 17,105 | 17,105 |

[评测器](../training/benchmark.py)保留原始清单的重复项。上表对应当前 [lpr/v2 数据库](../training/data/README.md)，版本与数量见 `metadata/release.json`。自采 `custom` 单独按[每个模型的使用历史](../training/data/README.md#custom)判定独立性，`--diagnostic` 的结果不能用作独立测试。

自采测试先查模型历史，再按样本角色选择命令。第一条只统计独立样本，没有符合条件的样本时会停止。第二条只统计已知重叠或历史不全的样本。

```bash
uv run --locked -m training.benchmark custom --recognizer clearlpr
uv run --locked -m training.benchmark custom --recognizer clearlpr --diagnostic
```

## 指标与分母

[内部评测](../training/README.md#单模型评测)用 `uv run --locked -m training evaluate --run clearlpr01` 读取该次运行的测试划分。分来源评测直接读标注裁图，跳过检测、格式修正和补读。两个报告的分母不同。

| 测量对象 | 指标 | 正确条件与分母 |
| --- | --- | --- |
| [分来源单模型](#分来源评测) | `total.exact_per_plate` | 标注四角裁图或来源自带裁图，整牌正确数 / 该来源全部车牌标注数 |
| [内部读号](../training/evaluate.py) | `metrics.whole_plate_accuracy` | 标注四角校正和独立裁图合计。分项看 `recognition_accuracy` 和 `crop_accuracy` |
| 内部定位 | `precision`、`recall` | 四边形 IoU ≥ 0.5 的匹配数，分别除以预测数、真值牌数 |
| 内部级联 | `cascade_accuracy` | 定位匹配且号码全对的数量 / 整车图全部真值牌数，漏检计错 |
| 底色 | `color_accuracy` | 底色预测正确数 / 有底色标注且模型输出底色的样本数 |
| [应用回放](validation.md#双端重放) | 端到端整牌全对率 | 按每张图的目标计分，定位和号码均须正确。无结果、待核对均计错 |

内部定位按检测分降序一对一匹配，分母为零时指标为 `null`。应用还会排序、筛选和补读。单牌照片只看首个有效读数，多车专项看预选目标。真实视频按会话统计误确认、超时和首次正确确认耗时。

## 评测协议

[评测模块](../training/evaluation/)统一公开评测和发布中的版式、分母、首字及混淆矩阵。新报告的 `evaluation` 固定 `ocr/v2`、版式模式和复核表摘要。

| 口径 | 读取方式 |
| --- | --- |
| 原裁图 | `total.raw_crop` 直接读标注裁图，供历史对照。指定 `--layout raw` 可仅跑此口径 |
| 标注版式 | 默认 `--layout annotated`。仅原版 CNN + CTC 在明确标注双层时拆行拼接，版式未知时直接读。完整成绩在 `total` |
| 预测版式 | 用检测器输出的四角与单双层预测，按内部级联或应用回放分别统计 |

**CRPD 的计分上限。** 原包有 34 块牌含字表外的“字”，其中 29 块缺首字、5 块缺其他位置。`official` 保留全部 4,364 块，理论最多答对 4,330 块（99.221%）。`total.reviewed.accuracy` 仅排除[复核清单](../training/evaluation/crpd_review.json)中的这 34 块，同图其他车牌继续计分。复核集达到 99.5% 至少要答对 4,309 块。两套成绩须同时标明分母。

以下命令检查缺号、无效四角和字表，生成标注上限与本机复核图册。它不运行模型，图册仅供本地复核。

```bash
mkdir -p training/output/audit-ocr-v2
uv run --locked -m training.evaluation --recognizer clearlpr \
  --output training/output/audit-ocr-v2/limits.json --review-html training/output/audit-ocr-v2/crpd.html
```

## 按来源子集和时段统计

内部 test 使用维护后的标注，按 `来源/子集` 统计。公开测试按原始标注计数。`subsets` 保留各子集结果，汇总时相加正确数和分母。以 CCPD2019 为例，单位为车牌记录。

| 口径 | FN | Challenge | Blur | DB | Rotate | Tilt | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 官方 test | 20,967 | 50,003 | 20,611 | 10,132 | 10,053 | 30,216 | 141,982 |
| 内部 test | 20,200 | 40,770 | 7,164 | 3,715 | 6,244 | 19,129 | 97,222 |

错误按互斥类别统计。先记录缺号、解码失败与无效四角。参与推理的标注若含字表外字符，计入 `outside_vocabulary`。其余错误按长度不符、仅首字符错误、仅其他一位错误、同长度多位错误分别计入 `wrong_length`、`wrong_prefix`、`wrong_single`、`wrong_multiple`。没有出现的错误项按零处理。

## 判断是否达标

[发布验收](../models/README.md#阅读验收报告)对各来源逐一检查 99.5% 门槛。研究目标按实拍时段分开判断。

按来源和拍摄时段分别报告整牌正确数 `C`、全部真值牌数 `N` 和 `C/N`。白天允许错 `floor(N/200)` 块，夜晚允许错 `floor(3N/200)` 块。两组分别判断，空组记为未测。无效四角、解码失败和缺号保留在完整分母。例如 CCPD2019 来源基准有 141,982 条，某次实际送入 OCR 的 141,967 条仅表示成功进入推理的数量。

公开实拍库在 `datasets/<来源>/time_of_day.jsonl` 中按图像 `sha256` 关联 `time_of_day`，一图多牌共用同一时段。报告查看 `time_of_day.day` 和 `time_of_day.night`，未核实的归入 `unknown`。合成验证单列。公开测试时段标注仅覆盖部分场景，限量运行、诊断样本或仍有未知时段时，`meets_target` 留空。不能用全库均值推断昼夜均达标。

## 怎么判断改动有效

- **训练消融**　同一模型固定起始权重、样本池、步数和选模规则。只用验证集及事先划出的开发集选模。按省统计首字正确率与整牌全对率，宏平均只含有样本的省份。`prefix_macro_accuracy` 平均各省首字准确率，`province_macro_accuracy` 平均各省整牌全对率。混淆矩阵按行看真实省份、按列看预测首字。
- **推理消融**　同一张图分别跑默认流程和关闭单项的流程。逐图统计救回、误伤和新增误读，同设备测配对耗时。多项同时改变时只报告整体效果。
- **定位诊断**　对同一批匹配成功的牌，固定识别器，分别用标注四角和预测四角裁图。比较逐牌变化，再把漏检纳入级联指标。两种全对率之差不能直接当作漏检率。
- **数据隔离**　记录来源、划分摘要、独立号码数和实际覆盖数。按车牌号或拍摄会话分组估计区间。精确排重无法排除相邻帧及上游预训练重叠，调参后用独立盲测复核。

[数据与划分](../training/data/README.md) · [验证与排错](validation.md)
