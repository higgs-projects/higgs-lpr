# 识别模型训练消融

比较省份配额、场景分层、字符形变和特殊牌补抽对整牌及首字的影响。用标注裁图评测单个模型，定位和补读另做[推理策略消融](../inference/README.md)。

[分组与配方](#对照设计) · [历史训练池](#复现-ocr-05-实验) · [运行命令](#运行三模型队列) · [训练产物](#产物)

## 按模型查看

[CNN + CTC](cnn_ctc/README.md) · [SpatialAttention](spatial_attention/README.md) · [SVTR-T](svtr/README.md)

各模型目录提供实验配置和结果路径。三者共用[训练器](paired.py)、[评测器](evaluation.py)和[分组配置](study.toml)。结果由队列写入训练机器。首次使用且没有历史产物时，从[第一个对照实验](../README.md#第一个对照实验)开始。

## 专项实验

- [PTN 裁图对照](#ptn-裁图对照)固定识别模型，比较外接矩形和透视校正。
- [清晰度、模糊类型和昼夜](quality/README.md)按同一批裁图对比三个 D 组的整牌、首字、长度错误和皖川混淆，附原版对照及错例。
- [字符上下文四组消融](spatial_attention/context/README.md)用 D 组和模块交叉替换结果做对照，支持 Mac 串行或 Linux 双卡并行。
- SpatialAttention 按[长度与重复字符](spatial_attention/README.md) → [逐层解冻](spatial_attention/vision/README.md) → [省份首字](spatial_attention/province/README.md)运行。后一阶段复用前一阶段的结果。
- [SVTR-T 诊断](svtr/README.md)区分 CTC 解码错误和模型打分错误。

[统一评测](../../docs/research.md#评测协议)输出标注版式和原裁图两个成绩。原版 CNN + CTC 遇到标注双层时拆行。旧基线复现校验使用 `total.raw_crop.exact`。历史实验使用冻结代码，比较新旧结果时先核对协议。

## 对照设计

[实验表](study.toml)按 CNN + CTC → SpatialAttention → SVTR-T 串行执行。每个模型的 A 组只评测，B–F 各从该模型的起点独立训练。共 **15 次训练、18 组结果**。

| 模型 | A 组与训练起点 | B–F 读号训练 |
| --- | --- | --- |
| CNN + CTC | we0091234 原版，A 用 78 类 ONNX | 扩至 86 类，168 × 48 BGR，全网微调，学习率 1e-4 |
| SpatialAttention | 原版 ClearLPR，训练另载入 `spatial-02-color` 颜色头 | 160 × 64 RGB，按 [full 组](spatial_attention/vision/README.md)解冻，固定 BN 统计和颜色头 |
| SVTR-T | `svtr-mixed-01-r2` 最佳权重，同时作为上一轮结果 | 168 × 48 BGR，全网微调，学习率 5e-5，不加载辅助头 |

| 组 | 增量配方 | 相对 [mixed](../../training/recipes/mixed.toml) 的变化 | 如何比较 |
| --- | --- | --- | --- |
| A | 无 | 固定基线 | 与 B–F 比较整体微调收益 |
| B | [province_balanced](recipes/province_balanced.toml) | 单省上限从 30% 降到 10% | 对照上一轮，查看各省首字变化 |
| C | [scene_balanced](recipes/scene_balanced.toml) | 在 B 上增加来源与成像质量分层 | C 减 B，衡量场景分层收益 |
| D | [deformation](recipes/deformation.toml) | 保留原采样顺序，增加字符形变 | 对照上一轮，检查低清晰度和重复字符 |
| E | [special_plate](recipes/special_plate.toml) | 保留原省份配额，补抽特殊牌 | 对照上一轮，同时检查普通牌 |
| F | [combined](recipes/combined.toml) | 合并 C、D、E | F 减 C，衡量形变和补抽的合计收益 |

具体参数见[增量配方](recipes/README.md)。A 与训练组还相差训练步数，历史轮次的训练方式也有变化。判断单项作用时，优先使用只差一项的同模型对照。

### 修改实验配方

在 [study.toml](study.toml) 的 `[arms]` 中指定增量配方。[实验入口](recipe.py)调用[通用解析器](../../training/sampling/recipe.py)，按名称加载 `recipes/` 下的 TOML。比如在[增量配方目录](recipes/README.md)复制 `province_balanced.toml` 为 `province_15.toml`，改成 `max_province_share = 0.15`，再设置 `B = "province_15"`。这只改 B 组。C 和 F 仍按各自文件的 `include` 继承原来的 10% 上限。若要继续用 C 减 B 衡量场景分层收益，C 的引用也要同步调整。

用新运行名执行下方 `plan`，核对 `plan.json` 的 `recipes` 和 `orders.json` 中的逐轮采样摘要。三种模型共用同组的逐轮索引。

## 数据与复现

### 复现 ocr-05 实验

`ocr-05` 三个模型的 B–F 组共用 `mixed-01` 冻结的 **324,216 块训练牌**。其中包括首字专项曾留作开发集的 16,312 块。另用 22,438 块验证牌选轮，测试集只用于最终报告。

| CCPD2019 | CCPD2020 | CRPD | CLPR | 历史 custom | GLPD、CBLPRD 合成图 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 141,109 | 1,985 | 24,447 | 143,489 | 13,186 | 0 |

旧实验产物已清空。精确复现需要原运行的 `plan.json`、`orders.json`、冻结清单和代码快照为准。当前 [mixed 配方](../../training/recipes/mixed.toml)只选择 CCPD2019、CCPD2020 和 CRPD。`custom` 现仅用于测试，不能把这批旧权重在重叠样本上的结果计入独立成绩。

### 运行三模型队列

**第一次使用请先确认数据版本。** 此处运行的是依赖历史文件的 Mac 队列。只有公开数据时可以直接[跑一组新的基线与对照](../README.md#第一个对照实验)。要在当前数据上单独训练 B–F 中的一组，先[导出完整配方](recipes/README.md#把实验配方交给正式训练)，再交给 `training`。

- **预算**　种子 3912，批量 32，每轮抽取 262,144 次，共 15 轮。SpatialAttention 复用 `spatial-03` 像素缓存，两款 CTC 共用约 8.4 GB 的 BGR 缓存。
- **选模**　[训练器](paired.py)在 MPS 上更新参数。SpatialAttention 用八位置交叉熵，两款 CTC 在 CPU 计算 CTC 损失，有颜色标注时加 0.2 倍颜色损失。按验证集整牌正确数、底色正确数、较早轮次依次选优，再单独补训颜色头 15 轮。无蒸馏，不自动发布。

历史对照、上轮权重和配方保存在 `training/output/baselines/`。每个模型的 `study.toml` 指定 `previous_run`，公共配置指定 `reference`，路径均相对 `training/output/`。实验自己的 `<run>/baselines/` 只存该实验的对照评测。

从仓库根目录运行。示例依赖本机已有的 `spatial-04` 计划、上轮缓存和各模型指定的起始权重。首次训练单个模型请用[训练指南](../../training/README.md)。

```bash
uv run --offline --locked --no-sync python -Bu -m experiments.ocr plan --run ocr-next --after spatial-04
uv run --offline --locked --no-sync python -Bu -m experiments.ocr queue --run ocr-next --after spatial-04
```

`--run` 是新实验名称，`--after` 指向已完成的首字实验。若沿用各页的示例名称，两条命令都改为 `--after spatial-04-next`。

`plan` 在 CPU 上核对数据、权重和采样顺序。`queue` 每分钟检查前置任务，待其完成并释放锁后核验 48 份评测，再启动训练。[评测器](scoring.py)在 CPU 上运行 ONNX。

### 从数据集到一个训练批次

以已冻结的 `ocr-05 / SVTR-T / F` 为例。每个训练样本对应一块车牌，同一辆车的不同图片可以对应不同样本。

```mermaid
flowchart TD
    M["识别清单 · 车牌号、图片位置、划分"] --> P["按冻结 mixed 配方筛来源并隔离留出数据"]
    P --> T["训练池 · 324,216 条车牌样本，行号固定"]
    T --> S["F 组采样 · 省份配额 → 场景分层 → 特殊牌补抽"]
    S --> O["sampling/F/1.npy · 第 1 轮的 262,144 个行号"]
    T --> C["按相同行号准备裁图、号码和颜色"]
    O --> B["每批取 32 个行号，读取对应裁图和标签"]
    C --> B
    B --> F["字符形变与归一化 → SVTR-T 更新权重"]
    M --> V["固定验证集 · 22,438 条"]
    F --> E["每轮验证整牌准确率，选择权重"]
    V --> E
```

[基础采样器](../../training/sampling/sampler.py)构建样本池。[样本分组](../../training/sampling/cohort.py)隔离开发集，[质量分层](../../training/sampling/quality.py)计算成像标记，[分组采样器](../../training/sampling/orders.py)写逐轮索引，[训练器](paired.py)按索引取图。

## 队列与恢复

新实验换用新名称。中断后重跑原 `queue` 命令，从最近完整轮次恢复，跳过已验证的导出和评测。同一时间只运行一个同名队列。保留前置实验、配方、数据和 `training/output/.snapshots/<run>/`，已有快照的任务会校验并使用对应代码。

[实验清单](sources.py)记录所用代码和增量配方的摘要，包括 `include` 引用的文件。复现时保留原文件。Linux 自动队列会从工作目录启动下一组，等训练和评测都结束后再同步新版代码。

### macOS 后台运行

在 macOS「终端」的项目根目录安装后台队列和[本机看板](http://127.0.0.1:8765/)。每个队列需已有 `training/output/<run>/start.sh`。项目位于「文稿」时，首次启动可能需要授权 Python 访问。

```bash
uv run --locked --no-sync -m experiments.launch install monitor ocr-next
uv run --locked --no-sync -m experiments.launch cleanup-after ocr-next
uv run --locked --no-sync -m experiments.launch status monitor ocr-next
```

看板在训练和评测完成、队列退出并释放锁后移除已登记的训练服务。中断时会从上一完整轮恢复，15 分钟内最多尝试启动 3 次。若停止重试，查看 `training/output/.services/<队列>.log`，修复后执行 `start`。

## 产物

以 `training/output/ocr-next/` 为例，先看 `status.json` 确认进度，再读以下文件。

| 文件 | 内容 |
| --- | --- |
| `comparison.md`、`comparison.json` | 各来源的 A–F、上一轮及 SpatialAttention 首字专项结果。破折号表示未完成或无样本，差值单位为百分点 |
| `provinces.csv` | 各省样本数、首字和整牌准确率、误读为皖的次数 |
| `matrices/<来源>/<网络>/<组名>.csv` | 行为真实省份，列为预测首字，含其他字符、空读和无有效裁图 |
| `plan.json`、`orders.json` | 配方参数、输入摘要、每轮样本分布和顺序摘要 |

CCPD2019、CCPD2020、CRPD、CBLPRD 合成验证集和内部测试集分别计分。各训练组与汇总目录同级。例如 `ocr-next-cnn-ctc-b.log` 记录进度，`ocr-next-cnn-ctc-b/` 下的 `run.json`、`recognition/` 和 `models/` 分别保存配置、断点与最佳权重、ONNX。

用验证集选定方案后，可直接验收该组的全量权重。要在新数据上重训，可[导出该组完整配方](recipes/README.md#把实验配方交给正式训练)。逐层解冻、首字监督等网络训练策略需单独确认。

例如事先选择了复核子集口径，可对已有的 SpatialAttention B 组补齐评测并执行[正式验收](../../training/configs/README.md#选择候选模型)。

```bash
uv run --locked -m training accept --run ocr-05-spatial-attention-b --score-set reviewed --measure
```

## PTN 裁图对照

固定同一份识别权重和同一批标注，检查矩形框加 PTN 后，整牌读对的比例是否提高。先按 [TransLPRNet](../../training/recognition/translprnet/README.md#训练命令) 和 [PTN](../../training/geometry/README.md#训练评测和-demo) 的说明导出模型。也可以把 `models` 换成其他识别器的导出目录。

```bash
models=training/output/trans01/models
ptn=training/output/ptn01/models/ptn.onnx
out=training/output/trans01/benchmarks
uv run --locked -m training.benchmark all --models "$models" --output "$out"
uv run --locked -m training.benchmark all --models "$models" --output "$out" --box
uv run --locked -m training.benchmark all --models "$models" --output "$out" --ptn "$ptn"
```

| 取图方式 | 报告文件 | 用途 |
| --- | --- | --- |
| 标注四角 | `<来源>.annotated.json` | 观察已知角点时的读号表现 |
| `--box` | `<来源>.box.annotated.json` | 从标注外接矩形直接裁图 |
| `--ptn` | `<来源>.ptn.annotated.json` | 从相同矩形预测四角，再校正 |

按来源比较后两组的 `total.exact_per_plate`，差值衡量 PTN 的收益。CBLPRD 只有独立裁图，三组都跳过几何校正，记为 `original_crop`。真实漏检另做[整车评测](../inference/README.md#抽样与计分)。

[分来源评测](../../training/data/README.md#分来源评测) · [指标与分母](../../docs/research.md#指标与分母) · [实验指南](../README.md)
