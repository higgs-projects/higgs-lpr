# SVTR-T 实验

A 组评测上一轮最佳权重，B–F 均从该权重起步。 [模型实验配置](study.toml)记录上一轮运行和优化器设置；轮数、批量及 B–F 采样方案见[共用实验表](../study.toml)。

**本机 ocr-05 结果**　[A 基线](../../../training/output/ocr-05/baselines/svtr/A/) · [B](../../../training/output/ocr-05-svtr-b/) · [C](../../../training/output/ocr-05-svtr-c/) · [D](../../../training/output/ocr-05-svtr-d/) · [E](../../../training/output/ocr-05-svtr-e/) · [F](../../../training/output/ocr-05-svtr-f/)

看识别率打开[按数据集对比表](../../../training/output/ocr-05/comparison.md)中的 SVTR-T 行。各训练组目录内，`recognition/validation.json` 记录逐轮验证，`benchmarks/` 保存完成后的分来源整牌 OCR 成绩。

## 长度与重复字符诊断

[诊断工具](diagnose.py)在 CPU 上按公开来源的子集等量随机抽图。多车图保留图中所有有效车牌，因此抽图数与读号数可以不同。先将 42 步贪心路径与独立的连续分组实现核对，再对字符表内的错误预测用 CTC 前向算法分别累加真值和预测串的所有路径概率。空白分开的相同字符保留两次。若真值总概率仍更低，单靠更精确地搜索同一个 CTC 分布无法让真值胜过该预测。

```bash
uv run --locked --no-sync --offline -m experiments.ocr.svtr.diagnose \
  --models training/output/baselines/svtr-mixed-01-r2/models --per-subset 160 --seed 3912 \
  --output training/output/ctc-analysis-02/sample.json
```

报告里的 `too_short`、`too_long` 按长度方向统计。`lost_repeat`、`added_repeat` 要求仅增删一个连续重复字符即可完全匹配。`length_truth_scores_higher` 是长度错误中真值概率更高的数量。字符表外单列，分层抽样结果只作诊断，整牌率以全量评测为准。

[SVTR-T 训练](../../../training/recognition/svtr/README.md) · [三模型 A–F](../README.md)
