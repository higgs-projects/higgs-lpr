# Higgs LPR 公共模型

[默认配置](selection.json)只选识别器，检测器固定为 YOLO26s Pose。Python、Android 和 iOS 从同一目录读取已发布权重。修改 `recognizer` 后重新打包即可切换两端的识别器。

| 目录 | 用途 |
| --- | --- |
| [detector](detector/) | `pose26.onnx` 检测框、角点和布局 |
| [recognition/spatial_attention](recognition/spatial_attention/) | 默认识别器。160 × 64 RGB 输入，八位置解码 |
| [recognition/cnn_ctc](recognition/cnn_ctc/) | 168 × 48 BGR 输入，21 步 CTC 解码 |
| [reference](reference/) | Android 可选的 78 类原版对照，独立于项目的 86 类 CTC 模型 |
| [licenses](licenses/) | 两端随包分发的许可与来源 |

每个发布目录的 `source.json` 记录实验名、训练或导出操作、检查点与文件 SHA-256。识别器的 `interface.json` 绑定字表、空白索引、归一化和底色顺序。部署目录只存放推理所需的 ONNX 和说明文件。训练数据、优化器及 PyTorch 权重由 [training](../training/README.md) 管理。

## 发布一次实验

在项目根目录执行。`--run` 指向 `training/output/<run>/` 中已完成的训练或导出。以下示例先试用再发布。

```bash
uv run --locked -m tests.demo --models training/output/cnn_ctc01/models --detector-models models
uv run --locked -m training publish --run cnn_ctc01 --target recognition
uv run --locked -m tests.demo --recognizer cnn_ctc
uv run --locked -m training.checks.mobile_parity --recognizer cnn_ctc
```

[发布命令](../training/publish.py)校验 `run.json`、文件摘要和实际推理输出，再替换对应模型目录。省略 `--target` 会发布该次实验的全部模型。仅替换检测器可用 `--target detector`。发布不会改写默认选择。可用之前的实验名重新发布以回退权重。

当前检测器和 SpatialAttention 由 `mobile-base` 从项目预训练权重导出，CNN + CTC 由 `mobile-cnn-ctc` 从 `lpr-mps-v2-ctc` 的训练检查点导出。SVTR-T 和 TransLPRNet 在训练、评测并发布后可用 `svtr` 和 `translprnet` 选择。未发布的名称会报错。双尺度 Transformer 使用 [PyTorch 演示入口](../tests/README.md#试用千万参数教师)。

## 只切换本次运行或构建

| 使用位置 | 覆盖方式 |
| --- | --- |
| [本机 Demo 和测速](../tests/README.md) | `--recognizer cnn_ctc` |
| [按来源评测](../training/data/README.md) | `uv run --locked -m training.benchmark clpd --recognizer cnn_ctc` |
| [Android](../android/README.md) | `./gradlew :app:assembleDebug -PLPR_RECOGNIZER=cnn_ctc` |
| [iOS](../ios/README.md) | 在 `xcodebuild` 命令中加入 `LPR_RECOGNIZER=cnn_ctc` |

两端构建调用[同一打包脚本](../training/bundle.py)，校验选中的权重和接口，复制到生成目录。普通包只含 `models/pose26.onnx`、`models/recog.onnx`、`models/interface.json` 及许可文件。包内固定文件名，模型身份看 `interface.json` 的 `recognizer` 和 `weights_sha256`。选择在构建时生效，运行时离线加载。
