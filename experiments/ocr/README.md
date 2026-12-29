# 识别模型训练消融

比较省份配额、场景分层、字符形变和特殊牌补抽对整牌及首字的影响。用标注裁图评测单个模型，定位和补读另做[推理策略消融](../inference/README.md)。

每组的角色很简单。**A** 保留原来的读数，**B** 限制单省占比，**C** 在 B 上加场景分层，**D** 改字符形状，**E** 多抽特殊牌，**F** 把 C、D、E 的做法放在一起。F 从同一份起始权重重新训练。想看场景分层是否有用，就比较同一模型的 C 和 B。

## 按模型查看

[CNN + CTC](cnn_ctc/README.md) · [SpatialAttention](spatial_attention/README.md) · [SVTR-T](svtr/README.md)

各模型目录提供实验配置和结果路径。三者共用[训练器](paired.py)、[评测器](evaluation.py)和[分组配置](study.toml)。结果由队列写入训练机器。首次使用且没有历史产物时，从[第一个对照实验](../README.md#第一个对照实验)开始。

## 专项实验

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

| 组 | 相对 [mixed](../../training/recipes/mixed.toml) 的变化 | 如何比较 |
| --- | --- | --- |
| A | 固定基线 | 与 B–F 比较整体微调收益 |
| B | 单省上限从 30% 降到 10% | 对照上一轮，查看各省首字变化 |
| C | 在 B 上增加来源与成像质量分层 | C 减 B，衡量场景分层收益 |
| D | 保留原采样顺序，增加字符形变 | 对照上一轮，检查低清晰度和重复字符 |
| E | 保留原省份配额，补抽特殊牌 | 对照上一轮，同时检查普通牌 |
| F | 合并 C、D、E | F 减 C，衡量形变和补抽的合计收益 |

具体参数见[消融配方](../../training/recipes/ablation/README.md)。A 与训练组还相差训练步数，历史轮次的训练方式也有变化。判断单项作用时，优先使用只差一项的同模型对照。

## 数据与复现

**第一次使用请先确认数据版本。** 此处运行的是依赖历史文件的 Mac 队列。只有公开数据时可以直接[跑一组新的基线与对照](../README.md#第一个对照实验)。B–F 是实验表里的分组，不能当作基础配方传给 `--recipe`。

- **样本**　`ocr-05` 使用 `mixed-01` 的 324,216 个训练样本和 22,438 个验证样本。前者包含 SpatialAttention 专项曾留作开发集的 16,312 个样本。测试集仅用于最终报告。
- **预算**　种子 3912，批量 32，每轮抽取 262,144 次，共 15 轮。三种模型共用同组逐轮索引。SpatialAttention 复用 `spatial-03` 像素缓存，两款 CTC 共用约 8.4 GB 的 BGR 缓存。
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

当前源码的[基础采样器](../../training/recipes/sampling.py)负责构建样本池，[分组采样器](../../training/recipes/ablation/orders.py)写逐轮索引，[训练器](paired.py)按索引取图。复现旧实验以其 `plan.json`、`orders.json` 和冻结快照为准。历史 `ocr-05` 的训练池含旧 `custom` 来源，当前 [mixed 配方](../../training/recipes/mixed.toml)仅选择 CCPD2019、CCPD2020、CRPD、CLPR。

## 队列与恢复

新实验换用新名称。中断后重跑原 `queue` 命令，从最近完整轮次恢复，跳过已验证的导出和评测。同一时间只运行一个同名队列。保留前置实验、配方、数据和 `training/output/.snapshots/<run>/`，已有快照的任务会校验并使用对应代码。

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

CCPD2019、CCPD2020、CRPD、CLPD、CBLPRD 合成验证集和内部测试集分别计分。各训练组与汇总目录同级。例如 `ocr-next-cnn-ctc-b.log` 记录进度，`ocr-next-cnn-ctc-b/` 下的 `run.json`、`recognition/` 和 `models/` 分别保存配置、断点与最佳权重、ONNX。

用验证集选定方案后，针对具体组名执行[正式验收](../../training/configs/README.md)。单组可复用最佳权重，组合方案需另行训练。

[分来源评测](../../training/data/README.md#分来源评测) · [指标与分母](../../docs/research.md#指标与分母) · [实验指南](../README.md)
