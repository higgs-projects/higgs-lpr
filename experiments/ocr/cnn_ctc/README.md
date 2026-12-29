# CNN + CTC 实验

A 组评测原版 CNN + CTC，B–F 从原版参数开始独立微调。 [模型实验配置](study.toml)记录上一轮运行和优化器设置；轮数、批量及 B–F 采样方案见[共用实验表](../study.toml)。

**ocr-05 结果位置**　相对训练机器的 `training/output/`，A 组在 `ocr-05/baselines/cnn_ctc/A/`，B–F 组在 `ocr-05-cnn-ctc-{b,c,d,e,f}/`。首次实验见[入门对照](../../README.md#第一个对照实验)。

按数据集对比时查看 `ocr-05/comparison.md` 中的 CNN+CTC 行。各训练组目录内，`recognition/validation.json` 记录逐轮验证，`benchmarks/` 保存完成后的分来源整牌 OCR 成绩。

[网络结构与常规训练](../../../training/recognition/cnn_ctc/README.md)
