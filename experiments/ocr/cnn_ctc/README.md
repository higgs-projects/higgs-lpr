# CNN + CTC 实验

A 组评测原版 CNN + CTC，B–F 从原版参数开始独立微调。 [模型实验配置](study.toml)记录上一轮运行和优化器设置；轮数、批量及 B–F 采样方案见[共用实验表](../study.toml)。

**本机 ocr-05 结果**　[A 基线](../../../training/output/ocr-05/baselines/cnn_ctc/A/) · [B](../../../training/output/ocr-05-cnn-ctc-b/) · [C](../../../training/output/ocr-05-cnn-ctc-c/) · [D](../../../training/output/ocr-05-cnn-ctc-d/) · [E](../../../training/output/ocr-05-cnn-ctc-e/) · [F](../../../training/output/ocr-05-cnn-ctc-f/)

看识别率打开[按数据集对比表](../../../training/output/ocr-05/comparison.md)中的 CNN+CTC 行。各训练组目录内，`recognition/validation.json` 记录逐轮验证，`benchmarks/` 保存完成后的分来源整牌 OCR 成绩。

[网络结构与常规训练](../../../training/recognition/cnn_ctc/README.md)
