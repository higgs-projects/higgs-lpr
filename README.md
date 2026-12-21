# Higgs LPR · 中国车牌离线识别

应用标识为 `dev.higgs.lpr`，项目域名为 `higgs.dev`。Android 和 iOS 在本机完成车牌定位、号码识别和底色分类。照片支持多牌切换，相机通过连续帧复核后定格，用户可以核对、修改和复制结果。

```text
整车图 → YOLO26s Pose → 车牌四角 → 透视校正 → 所选识别器 → 号码与底色
```

本机 Demo 和两端构建共用[公共模型目录](models/README.md)，[默认配置](models/selection.json)选择识别器。手机加载两份 ONNX 权重。检测器 `pose26.onnx` 给出四角和单双层布局，所选识别器 一次读出号码和五类底色。默认的 [SpatialAttention](training/README.md#spatialattention) 基于 ClearLPR 的并行空间注意力微调。训练代码还提供 [CNN + CTC](training/recognition/cnn_ctc/README.md)、[SVTR](training/recognition/svtr/README.md)、[TransLPRNet](training/recognition/translprnet/README.md) 和[双尺度 Transformer](training/recognition/dual_scale_transformer/README.md)。

## 运行 Demo

在项目根目录用 uv 运行。不传照片时生成合成蓝牌，可按名称选择识别器。

```bash
uv run --locked --no-group train -m tests.demo
uv run --locked --no-group train -m tests.demo /path/to/car.jpg --recognizer cnn_ctc
```

| 想了解 | 入口 |
| --- | --- |
| 图像如何变成车牌号码 | [系统架构](docs/architecture.md) · [训练原理与评测](docs/research.md) |
| 每个模型的网络结构与设计原理 | [检测器](training/detector/README.md) · [识别模型](training/recognition/README.md) · [PTN 校正](training/geometry/README.md) |
| 各模型的训练命令、过程和产物 | [数据划分](training/data/README.md) · [训练指南](training/README.md) |
| 如何运行和验证客户端 | [Android](android/README.md) · [iOS](ios/README.md) · [Demo 与双端重放](tests/README.md) |
| 定位正确却读错号码时怎么查 | [验证与排错](docs/validation.md) |

[权重来源](training/pretrained/README.md) · [项目许可](LICENSE) · [检测器许可](training/detector/LICENSE) · [识别器许可](training/recognition/spatial_attention/LICENSE) · [组件来源](models/licenses/NOTICE.txt)
