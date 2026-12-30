# 正式训练与发布

从仓库根目录执行。先用验证集选定方案，冻结配置后再做[独立验收](../../docs/research.md)。已有全量训练权重可以直接验收。变更训练方案后需要重新训练和验收。

三份配置默认使用 Mac 的 MPS。P40 在同一命令中加 `--device cuda`，例如下面的只读预览。配置原文存入 `formal.toml`，实际设备记录在 `run.json` 的 `args.recognition_device`。

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-sync -m training formal --profile clearlpr --device cuda --run clearlpr-final-01 --score-set reviewed --plan
```

## 选择候选模型

先用 `uv run --locked -m training.evaluation` 核对[评测协议](../../docs/research.md#评测协议)。[昼夜研究目标](../../docs/research.md#判断是否达标)按场景报告。现有自动发布门槛沿用完整集协议，默认 `--score-set official` 要求每个完整来源达到 99.5%。本版 CRPD 有 34 条未决标注，完整集上限为 99.221%。正式训练会在启动前提示不可达并退出，普通训练不受影响。

若研究方案预先确定采用复核子集，在 `formal` 和每次 `accept` 时显式加 `--score-set reviewed`。以下示例使用该口径。报告保留两套正确数、分母和排除数。复核子集通过不能宣称官方完整集达标。

**复用已有权重。** `--run` 指向含 `run.json`、`recognition/` 和 `models/` 的训练目录。把下面的 `clearlpr01` 换成实际运行名。`--measure` 用 CPU 补齐缺失的评测，正式评测保存在 `benchmarks/v2/`，按协议校验后复用，保留旧版报告。省略它只检查已有结果。

```bash
run=clearlpr01
uv run --locked -m training accept --run "$run" --score-set reviewed --measure
```

**按配置新训练。** `--plan` 只打印生效参数。去掉该参数后，依次完成数据检查、训练、导出、内部评测、四来源评测和验收。已有同名目录会拒绝覆盖。中途停在评测阶段，可用上面的 `accept --measure` 续评。

```bash
run=clearlpr-final-01
uv run --locked -m training formal --profile clearlpr --run "$run" --score-set reviewed --plan
uv run --locked -m training formal --profile clearlpr --run "$run" --score-set reviewed
```

| 配置 | 训练起点与策略 |
| --- | --- |
| [clearlpr](clearlpr.toml) | ClearLPR，冻结主干，微调上下文和分类器 |
| [cnn_ctc](cnn_ctc.toml) | 原版 CNN + CTC，全网微调 |
| [svtr](svtr.toml) | SVTR-T，默认随机初始化，开启训练期邻字辅助监督。迁移主干时[先转换权重](../../models/reference/README.md#使用)，再加 `weights = "../pretrained/transfer/recog_svtr.pt"` |

**换用验证过的配方。** 三个配置默认使用 `synthetic`，每轮从实拍三库抽样并加入 43,008 张 CBLPRD 合成裁图。只有实拍清单时可选 `balanced`。若已有完整的 `training/recipes/mixed_enhanced.toml`，把所选配置中的一行改为 `recipe = "mixed_enhanced"`，再执行上面的 `--plan` 核对。也可以写 `recipe = "../recipes/mixed_enhanced.toml"`。

- `--profile` 接受内置名称或 TOML 路径。必填 `recognizer`、`recipe`、`device`、`epochs`、`batch`。选填 `weights`、`seed`、`color_epochs`、`width`、`ctc_scratch`、`svtr_guidance`。指定 `color_epochs` 会补训颜色头。
- `recipe` 引用[完整训练配方](../recipes/README.md)，`weights` 和自定义配方路径相对配置文件解析。数据目录沿用 [datasets.toml](../datasets.toml)，可用 `--config` 或 `--root` 指定。训练与验收使用同一份数据。
- `training/output/<run>/` 保存 `formal.toml`、`recipe.toml`、`run.json` 和[训练产物](../README.md#产物与监控)。启动前确认所选设备空闲。

## 阅读验收报告

[验收器](../acceptance.py)生成 `acceptance.json`。`failed` 表示未通过，命令返回非零。`awaiting_review` 等待真机与盲测结果，`ready` 才能人工确认发布。

| 检查 | 判定 |
| --- | --- |
| 权重和数据 | 核对训练轮次、验证选模、检查点、ONNX、接口、测试划分和来源索引。拒绝抽样评测、分母变化或其他权重的报告 |
| 单模型整牌 | 内部留出、CRPD、CCPD2020、CCPD2019、CBLPRD 合成验证分别达到 99.5%。每个来源最多错 `floor(N/200)` 块，不合并计分 |
| 重复字符、七位、八位 | 在同一内部留出集分别比较正确数，任何有样本的分组回退即拦截。CNN + CTC 和 SVTR-T 对照原版 CNN + CTC，其余对照 ClearLPR |
| 分项复核 | `scores.<来源>.prefix` 按省列出首字正确数和样本数，`color` 单列颜色。人工检查薄弱省份 |
| 检测与级联 | 检测器核验完整测试、匹配数、精确率和召回率。组合训练另列级联正确数，漏检计错。检测和端到端指标单独复核 |

仅发布组合训练中的某一部分时，`accept` 和 `publish` 均指定相同的 `--target recognition` 或 `--target detector`。仅导出初始权重的运行不能作为已训练候选。

## 试用与人工复核

```bash
candidate="$PWD/training/output/$run"
uv run --locked -m tests.demo --models "$candidate/models" --detector-models models
uv run --locked -m training.checks.mobile_parity --candidate "$candidate"
(cd apps/android && ./gradlew assembleDebug -PLPR_CANDIDATE="$candidate")
```

以上以识别器为例。iOS、macOS 用 Xcode 的 Debug 配置，设置 `LPR_CANDIDATE` 为候选目录的绝对路径。菜单选带“候选”的模型。Android 的 Release 构建会拒绝候选参数，Apple 的 Release 构建只读取公共模型。[双端重放](../../docs/validation.md#双端重放)比较 JNI 调用与 C++ 直接调用的结果。

自动检查通过后，将 `review.template.json` 另存为同目录的 `review.json`。保留 `candidate`，填写复核人、独立数据集版本 `dataset`，核实与训练、调参数据的号码、图片和拍摄会话隔离后设置 `independent=true`。在运行目录提交逐牌结果，程序重新计数。

| 文件 | 必填字段 | 当前验收条件 |
| --- | --- | --- |
| `blind.jsonl` | `id`、`expected`、`predicted` | 识别器独立盲测至少 1,000 块，整牌 ≥99.5% |
| `end_to_end.jsonl` | 同上，另加 `baseline` | 所有发布至少 200 块，候选与已发布默认组合在相同目标上各有正确读数，候选正确数不能下降 |

每行对应一块目标牌。`id` 为原图 SHA-256 小写十六进制，多牌图附加 `:牌序`，同文件不得重复。`expected` 为真值，`predicted` 为候选读数，`baseline` 为当前默认组合读数。端到端按[端到端口径](../../docs/research.md#指标与分母)匹配，漏检、框不匹配和无效读数填空字符串。两份文件和设备数据由复核人提供，不能用训练集或演示样本替代。

`devices` 分别填写 Android、iOS、macOS 的 P95 毫秒、峰值内存 MB、`parity_ok` 与 `thermal_ok`。按默认推理设置复核。报告绑定检测、主识别、两种 CTC 补读权重、规则和逐牌文件摘要。重放与真机验证见[验证指南](../../docs/validation.md)。

## 确认发布

```bash
uv run --locked -m training accept --run "$run" --score-set reviewed
```

检查 `acceptance.json` 的运行名、目标、分项成绩及复核人。确认后将终端显示的完整 SHA-256 填入下方命令。

```bash
uv run --locked -m training publish --run "$run" --confirm '<已复核报告的 SHA-256>'
```

[发布器](../publish.py)重新计算验收结果，校验模型和报告，再更新[公共模型](../../models/README.md)。`source.json` 记录来源、复核人和报告摘要。保留完整运行目录，便于追溯和回滚。默认选择、已安装的应用和正在运行的队列保持原样。
