# Higgs LPR 公共模型

[默认配置](selection.json)只选识别器，检测器固定为 YOLO26s Pose。Python、Android、iOS 和 macOS 从同一目录读取已发布权重。点顶部模型名切换，应用会在本机记住选择。首次安装或已选模型不再随包提供时，使用构建指定的默认值。

| 目录 | 用途 |
| --- | --- |
| [detector](detector/) | `pose26.onnx` 检测框、角点和布局 |
| [recognition/clearlpr](recognition/clearlpr/) | 默认识别器。160 × 64 RGB 输入，八位置解码 |
| [recognition/cnn_ctc](recognition/cnn_ctc/) | 168 × 48 BGR 输入，21 步 CTC 解码 |
| [reference/we0091234](reference/we0091234/) | 原版 CNN + CTC，78 类字表，配置值 `cnn_ctc_ref` |
| [reference/SunlifeV](reference/SunlifeV/) | 原版 ClearLPR，只读号码，配置值 `clearlpr_ref` |
| [reference/sirius-ai](reference/sirius-ai/) | LPRNet 单牌对照，仅用于研究 |
| [reference/PaddleOCR](reference/PaddleOCR/) | SVTR-T 中文预训练包，用于迁移视觉主干 |
| [licenses](licenses/) | 各客户端随包分发的许可与来源 |

每个发布目录的 `source.json` 记录运行名、训练或导出操作、检查点与文件 SHA-256。识别器的 `interface.json` 绑定字表、空白索引、归一化和底色顺序。[原版识别权重](reference/README.md)按来源存放。客户端打包时仅选用已登记的推理文件。训练产物由 [training](../training/README.md) 管理。

## 发布模型

[正式训练与发布](../training/configs/README.md)支持复用已有最佳权重和按配置重新训练。训练、评测、生成候选包均不会替换公共权重。

1. `training accept --run <run> --measure` 补齐评测，生成 `acceptance.json`。
2. 自动验收通过后完成盲测和真机复核，填写 `review.json`，重新执行 `training accept --run <run>`。
3. 检查 `ready` 报告，使用 `training publish --run <run> --confirm <报告摘要>` 手动发布。发布时重新校验文件和成绩。

组合训练默认发布两类模型。仅更新一类时，验收和发布都传入同一 `--target`。保留原运行目录，回滚时按同一流程重新验收发布。[默认选择](selection.json)单独管理。

## 覆盖运行或构建的默认值

| 使用位置 | 覆盖方式 |
| --- | --- |
| [本机 Demo 和测速](../tests/README.md) | `--recognizer cnn_ctc` |
| [按来源评测](../training/data/README.md) | `uv run --locked -m training.benchmark crpd --recognizer cnn_ctc` |
| [Android](../apps/android/README.md) | `./gradlew :app:assembleDebug -PLPR_RECOGNIZER=cnn_ctc` |
| [iOS](../apps/ios/README.md) | 在 `xcodebuild` 命令中加入 `LPR_RECOGNIZER=cnn_ctc` |
| [macOS](../apps/macos/README.md) | `LPR_RECOGNIZER=cnn_ctc bash apps/macos/build.sh` |

[打包脚本](../training/bundle.py)的 `--mobile` 和 `--macos` 模式共用已发布识别器和两款原版。包内共用 `models/pose26.onnx`，每个识别器保留 `recog_<模型名>.onnx` 文件名。`models/recognizers.json` 列出默认值、菜单名称、文件、字表和权重摘要。构建参数只改默认值，用户选择优先。省略平台参数时导出单个 `recog.onnx` 和配套的 `interface.json`。
