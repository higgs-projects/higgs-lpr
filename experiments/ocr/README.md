# 识别模型训练消融

比较省份配额、场景分层、字符形变和特殊牌补抽对整牌及首字的影响。用标注裁图评测单个模型，定位和补读另做[推理策略消融](../inference/README.md)。

## 专项实验

- SpatialAttention 按[长度与重复字符](spatial_attention/README.md) → [逐层解冻](spatial_attention/vision/README.md) → [省份首字](spatial_attention/province/README.md)运行。后一阶段复用前一阶段的结果。
- [SVTR-T 诊断](svtr/README.md)区分 CTC 解码错误和模型打分错误。

[统一评测](../../docs/research.md#评测协议)输出标注版式和原裁图两个成绩。原版 CNN + CTC 遇到标注双层时拆行。旧基线复现校验使用 `total.raw_crop.exact`。旧队列使用冻结代码，比较新旧结果时先核对协议。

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

- **样本**　已排队实验锁定旧版 `mixed-01` 的 324,216 张训练图和 22,438 张验证图。前者包含 SpatialAttention 专项曾留作开发集的 16,312 张图。测试集仅用于最终报告。
- **预算**　种子 3912，批量 32，每轮抽取 262,144 次，15 轮覆盖训练池。三种模型共用同组逐轮索引。SpatialAttention 复用 `spatial-03` 像素缓存，两款 CTC 共用约 8.4 GB 的 BGR 缓存。
- **选模**　[训练器](paired.py)在 MPS 上更新参数。SpatialAttention 用八位置交叉熵，两款 CTC 在 CPU 计算 CTC 损失，有颜色标注时加 0.2 倍颜色损失。按验证集整牌正确数、底色正确数、较早轮次依次选优，再单独补训颜色头 15 轮。无蒸馏，不自动发布。

从仓库根目录运行。示例依赖本机已有的 `spatial-04` 计划、上轮缓存及 [study.toml](study.toml) 指定的基线。首次训练单个模型请用[训练指南](../../training/README.md)。

```bash
uv run --offline --locked --no-sync python -Bu -m experiments.ocr plan --run ocr-next --after spatial-04
uv run --offline --locked --no-sync python -Bu -m experiments.ocr queue --run ocr-next --after spatial-04
```

`plan` 在 CPU 上核对数据、权重和采样顺序。`queue` 每分钟检查前置任务，待其完成并释放锁后核验 48 份评测，再启动训练。[评测器](scoring.py)在 CPU 上运行 ONNX。

## 队列与恢复

新实验换用新名称。中断后重跑原 `queue` 命令，从最近完整轮次恢复，跳过已验证的导出和评测。同一时间只运行一个同名队列。保留前置实验、配方、数据和 `training/output/.snapshots/<run>/`，已有快照的任务会校验并使用对应代码。

### macOS 后台运行

在 macOS **终端** 中进入项目根目录，独立启动已有 `training/output/<队列>/start.sh` 的队列和[本机看板](http://127.0.0.1:8765/)。避免从 Codex 内直接提交，macOS 退出应用时可能一并卸载关联任务。首次使用时，若项目在“文稿”目录，需在 macOS 弹窗允许 Python 访问。

```bash
uv run --locked --no-sync -m experiments.launch install monitor spatial-03 spatial-04 ocr-05
uv run --locked --no-sync -m experiments.launch cleanup-after spatial-03 spatial-04 ocr-05
uv run --locked --no-sync -m experiments.launch status monitor spatial-03 spatial-04 ocr-05
curl -fsS http://127.0.0.1:8765/api/runs -o /dev/null
```

已有进程持有队列锁或占用监控端口时，后台服务等待其释放。训练进度以 `<实验名>.log` 和 `queue.log` 为准。异常退出后从上一完整轮恢复，15 分钟内最多尝试启动 3 次。达到上限后检查 `training/output/.services/<队列>.log`，处理错误再执行 `start`。正常完成的队列不会重跑。

`install` 在 `~/Library/LaunchAgents/` 写入各自的 `dev.higgs.lpr.*.plist` 并启动，下次登录时自动加载。`start` 只启动，`stop` 只停止当前服务。外部单独启动的 tmux 任务不受影响。

`cleanup-after` 把队列名单写入 `training/output/.services/cleanup.json`。看板的 Python 守护进程每分钟检查一次，无需打开网页。整组训练和评测成功、队列锁释放且进程正常退出后，自动卸载对应的训练服务并删除其登录配置。看板、模型、日志和评测结果保留。中断或失败时保留队列，清理进度记录在 `training/output/.services/monitor.log`。

省略 `cleanup-after` 时保留登录配置。手动执行 `uninstall` 会立即停止所选服务并移除其登录配置。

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
