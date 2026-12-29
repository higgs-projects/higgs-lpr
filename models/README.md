# Higgs LPR 公共模型

[默认配置](selection.json)只选识别器，检测器固定为 YOLO26s Pose。Python、Android、iOS 和 macOS 从同一目录读取已发布权重。点顶部模型名切换，应用会在本机记住选择。首次安装或已选模型不再随包提供时，使用构建指定的默认值。

| 目录 | 用途 |
| --- | --- |
| [detector](detector/) | `pose26.onnx` 检测框、角点和布局 |
| [recognition/spatial_attention](recognition/spatial_attention/) | 默认识别器。160 × 64 RGB 输入，八位置解码 |
| [recognition/cnn_ctc](recognition/cnn_ctc/) | 168 × 48 BGR 输入，21 步 CTC 解码 |
| [experimental](experimental/) | Mac 实验模型和已完成验证的训练快照，独立于手机发布目录 |
| [reference/we0091234](reference/we0091234/) | 原版 CNN + CTC，78 类字表，配置值 `cnn_ctc_ref` |
| [reference/SunlifeV](reference/SunlifeV/) | 原版 ClearLPR，只读号码，配置值 `clearlpr` |
| [licenses](licenses/) | 各客户端随包分发的许可与来源 |

每个发布目录的 `source.json` 记录实验名、训练或导出操作、检查点与文件 SHA-256。识别器的 `interface.json` 绑定字表、空白索引、归一化和底色顺序。部署目录只存放推理所需的 ONNX 和说明文件。训练数据、优化器及 PyTorch 权重由 [training](../training/README.md) 管理。

## 发布一次实验

[正式训练与发布](../training/configs/README.md)支持复用实验组最佳权重和按配置重新训练。训练、评测、生成候选包均不会替换公共权重。

1. `training accept --run <run> --measure` 补齐评测，生成 `acceptance.json`。
2. 自动验收通过后完成盲测和真机复核，填写 `review.json`，重新执行 `training accept --run <run>`。
3. 检查 `ready` 报告，使用 `training publish --run <run> --confirm <报告摘要>` 手动发布。发布时重新校验文件和成绩。

组合训练默认发布两类模型。仅更新一类时，验收和发布都传入同一 `--target`。保留原运行目录，回滚时按同一流程重新验收发布。[默认选择](selection.json)单独管理。

## Mac 实验模型

[Mac 构建](../apps/macos/README.md#识别模型)以 `--macos` 打包六个识别器。优先使用 `recognition/` 下同名正式发布版。SVTR-T 和 TransLPRNet 正式发布前使用 `experimental/` 的快照，菜单显示验证集选中的轮次。原版 CNN + CTC 和 ClearLPR 来自 `reference/`。缺文件、摘要错误或接口不匹配会中止构建。

构建已附带的模型只需要 Xcode 和系统 Python。要更新快照，在有对应实验目录的机器上按需运行以下命令，再执行 `bash apps/macos/build.sh`。

```bash
uv run --locked -m training.experimental svtr training/output/svtr-mixed-01
uv run --locked -m training.experimental translprnet training/output/trans01
```

[快照工具](../training/experimental.py)只读训练输出，记录来源和 SHA-256。新导出的 ONNX 在固定输入上与 PyTorch 核对字符和底色。

## 覆盖运行或构建的默认值

| 使用位置 | 覆盖方式 |
| --- | --- |
| [本机 Demo 和测速](../tests/README.md) | `--recognizer cnn_ctc` |
| [按来源评测](../training/data/README.md) | `uv run --locked -m training.benchmark clpd --recognizer cnn_ctc` |
| [Android](../apps/android/README.md) | `./gradlew :app:assembleDebug -PLPR_RECOGNIZER=cnn_ctc` |
| [iOS](../apps/ios/README.md) | 在 `xcodebuild` 命令中加入 `LPR_RECOGNIZER=cnn_ctc` |
| [macOS](../apps/macos/README.md) | `LPR_RECOGNIZER=cnn_ctc bash apps/macos/build.sh` |

[打包脚本](../training/bundle.py)的 `--mobile` 模式包含正式发布的端侧识别器和两款原版，`--macos` 模式额外包含实验模型。包内共用 `models/pose26.onnx`，每个识别器保留 `recog_<模型名>.onnx` 文件名。`models/recognizers.json` 列出默认值、菜单名称、文件、字表和权重摘要。构建参数只改默认值，用户选择优先。省略平台参数时导出单个 `recog.onnx` 和配套的 `interface.json`。
