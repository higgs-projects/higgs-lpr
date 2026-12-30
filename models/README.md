# Higgs LPR 公共模型

[默认配置](selection.json)只选识别器，检测器固定为 YOLO26s Pose。Python、Android、iOS 和 macOS 从同一目录读取已发布权重。点顶部模型名切换，应用会在本机记住选择。首次安装或已选模型不再随包提供时，使用构建指定的默认值。

| 目录 | 用途 |
| --- | --- |
| [reference/we0091234/pose26](reference/we0091234/pose26/source.json) | 上游车牌定位初始权重 `pose26.pt` 和直接导出的 `pose26.onnx` |
| [recognition/clearlpr](recognition/clearlpr/) | 默认识别器。160 × 64 RGB 输入，八位置解码 |
| [recognition/cnn_ctc](recognition/cnn_ctc/) | 168 × 48 BGR 输入，21 步 CTC 解码 |
| [reference/we0091234](reference/we0091234/) | 原版 CNN + CTC，78 类字表，配置值 `cnn_ctc_ref` |
| [reference/SunlifeV](reference/SunlifeV/) | 原版 ClearLPR，只读号码，配置值 `clearlpr_ref` |
| [reference/sirius-ai](reference/sirius-ai/) | LPRNet 单牌对照，仅用于研究 |
| [reference/PaddleOCR](reference/PaddleOCR/) | SVTR-T 中文预训练包，用于迁移视觉主干 |
| [licenses](licenses/) | 各客户端随包分发的许可与来源 |

每个发布目录的 `source.json` 记录运行名、训练或导出操作、检查点与文件 SHA-256。识别器的 `interface.json` 绑定字表、空白索引、归一化和底色顺序。[检测与识别初始权重](reference/README.md)按来源存放。客户端打包时仅选用已登记的推理文件。训练产物由 [training](../training/README.md) 管理。

当前检测器使用上游权重的 ONNX 导出。自主训练的检测器经确认发布到 `models/detector/` 后，Demo 与应用打包优先使用该目录，上游文件保留在 `reference/`。包内文件名始终为 `pose26.onnx`。

## 发布模型

从仓库根目录执行。报告与人工复核文件均在 `training/output/<run>/`。使用已有训练结果时，`run` 取[普通训练](../training/README.md#训练与评测)的运行名。[正式训练](../training/configs/README.md)已自动执行验收，直接查看对应目录的报告。训练和验收不会自动更新公共模型。

以下示例沿用预先选定的[复核子集协议](../docs/evaluation.md#评测协议)。若使用官方完整集，两次验收均改为 `--score-set official`。`--measure` 用 CPU 补齐缺失评测，按协议复用 `benchmarks/v2/` 下的分省报告和 `reference.json`。省略它只检查已有结果。

```bash
run=clearlpr01
uv run --locked -m training accept --run "$run" --score-set reviewed --measure
```

## 阅读验收报告

[验收器](../training/acceptance.py)生成 `acceptance.json`。`failed` 表示未通过，命令返回非零。`awaiting_review` 等待真机与盲测结果，`ready` 才能人工确认发布。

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

以上以识别器为例。iOS、macOS 用 Xcode 的 Debug 配置，设置 `LPR_CANDIDATE` 为候选目录的绝对路径。菜单选带“候选”的模型。Android 的 Release 构建会拒绝候选参数，Apple 的 Release 构建只读取公共模型。[双端重放](../docs/validation.md#双端重放)比较 JNI 调用与 C++ 直接调用的结果。

自动检查通过后，将 `review.template.json` 另存为同目录的 `review.json`。保留 `candidate`，填写复核人、独立数据集版本 `dataset`，核实与训练、调参数据的号码、图片和拍摄会话隔离后设置 `independent=true`。在运行目录提交逐牌结果，程序重新计数。

| 文件 | 必填字段 | 当前验收条件 |
| --- | --- | --- |
| `blind.jsonl` | `id`、`expected`、`predicted` | 识别器独立盲测至少 1,000 块，整牌 ≥99.5% |
| `end_to_end.jsonl` | 同上，另加 `baseline` | 所有发布至少 200 块，候选与已发布默认组合在相同目标上各有正确读数，候选正确数不能下降 |

每行对应一块目标牌。`id` 为原图 SHA-256 小写十六进制，多牌图附加 `:牌序`，同文件不得重复。`expected` 为真值，`predicted` 为候选读数，`baseline` 为当前默认组合读数。端到端按[端到端口径](../docs/evaluation.md#指标与分母)匹配，漏检、框不匹配和无效读数填空字符串。两份文件和设备数据由复核人提供，不能用训练集或演示样本替代。

`devices` 分别填写 Android、iOS、macOS 的 P95 毫秒、峰值内存 MB、`parity_ok` 与 `thermal_ok`。按默认推理设置复核。报告绑定检测、主识别、两种 CTC 补读权重、规则和逐牌文件摘要。重放与真机验证见[验证指南](../docs/validation.md)。

## 确认发布

```bash
uv run --locked -m training accept --run "$run" --score-set reviewed
```

检查 `acceptance.json` 的运行名、目标、分项成绩及复核人。确认后将终端显示的完整 SHA-256 填入下方命令。

```bash
uv run --locked -m training publish --run "$run" --confirm '<已复核报告的 SHA-256>'
```

[发布器](../training/publish.py)重新计算验收结果，校验模型和报告，再更新公共模型。`source.json` 记录来源、复核人和报告摘要。保留完整运行目录，便于追溯和回滚。回滚时用原运行目录重新验收并确认发布。默认识别器由 [selection.json](selection.json) 单独指定。重新构建并安装应用后才能使用新权重。

## 覆盖运行或构建的默认值

| 使用位置 | 覆盖方式 |
| --- | --- |
| [本机 Demo 和测速](../tests/README.md) | `--recognizer cnn_ctc` |
| [按来源评测](../docs/evaluation.md#分来源评测) | `uv run --locked -m training.benchmark crpd --recognizer cnn_ctc` |
| [Android](../apps/android/README.md) | `./gradlew :app:assembleDebug -PLPR_RECOGNIZER=cnn_ctc` |
| [iOS](../apps/ios/README.md) | 在 `xcodebuild` 命令中加入 `LPR_RECOGNIZER=cnn_ctc` |
| [macOS](../apps/macos/README.md) | `LPR_RECOGNIZER=cnn_ctc bash apps/macos/build.sh` |

[打包脚本](../training/bundle.py)的 `--mobile` 和 `--macos` 模式共用已发布识别器和两款原版。包内共用 `models/pose26.onnx`，每个识别器保留 `recog_<模型名>.onnx` 文件名。`models/recognizers.json` 列出默认值、菜单名称、文件、字表和权重摘要。构建参数只改默认值，用户选择优先。省略平台参数时导出单个 `recog.onnx` 和配套的 `interface.json`。
