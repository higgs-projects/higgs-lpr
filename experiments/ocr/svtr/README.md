# SVTR-T 实验

A 组评测 `svtr-mixed-01-r2` 的最佳权重，B–F 分别从该权重微调，均不加载邻字辅助头。[模型实验配置](study.toml)记录上一轮运行和优化器设置；轮数、批量及 B–F 采样方案见[共用实验表](../study.toml)。

**ocr-05 结果位置**　相对训练机器的 `training/output/`，A 组在 `ocr-05/baselines/svtr/A/`，B–F 组在 `ocr-05-svtr-{b,c,d,e,f}/`。首次实验见[入门对照](../../README.md#第一个对照实验)。

按数据集对比时查看 `ocr-05/comparison.md` 中的 SVTR-T 行。各训练组目录内，`recognition/validation.json` 记录逐轮验证，`benchmarks/` 保存完成后的分来源整牌 OCR 成绩。

## 比较编码器和邻字监督

[单模型命令](../../README.md#第一个对照实验)中的 `ctc-random` 和 `svtr-base` 都从随机参数开始。比较时同时报告参数量、CTC 时间步数和优化器设置。两者的编码器和读出步数都不同，准确率差异不能全部归因于编码器。

要测邻字监督，比较 `svtr-base` 和 `svtr-neighbor`。后者记作 **SVTR-T + 邻字辅助监督**，模型细节见[辅助分支](../../../training/recognition/svtr/README.md#可选的左右邻字辅助监督)。

## 长度与重复字符诊断

[诊断工具](diagnose.py)在 CPU 上按公开来源的子集等量随机抽图。多车图保留图中所有有效车牌，因此抽图数与读号数可以不同。先将 42 步贪心路径与独立的连续分组实现核对，再对字符表内的错误预测用 CTC 前向算法分别累加真值和预测串的所有路径概率。空白分开的相同字符保留两次。若真值总概率仍更低，单靠更精确地搜索同一个 CTC 分布无法让真值胜过该预测。

这条命令使用仓库附带的 SVTR-T 快照。`--models` 指向含 ONNX 和 `interface.json` 的目录。复现上轮时换成 `training/output/baselines/svtr-mixed-01-r2/models`。`--per-subset` 限制每个子集抽图数，`--seed` 固定抽样，`--output` 指定新报告路径。

```bash
uv run --locked -m experiments.ocr.svtr.diagnose \
  --models models/experimental/svtr --per-subset 160 --seed 3912 \
  --output training/output/ctc-analysis-02/sample.json
```

报告里的 `too_short`、`too_long` 按长度方向统计。`lost_repeat`、`added_repeat` 要求仅增删一个连续重复字符即可完全匹配。`length_truth_scores_higher` 是长度错误中真值概率更高的数量。字符表外单列，分层抽样结果只作诊断，整牌率以全量评测为准。

[SVTR-T 训练](../../../training/recognition/svtr/README.md) · [三模型 A–F](../README.md)
