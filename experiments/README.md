# 实验指南

消融实验用同一批样本做对照，观察改变某个因素后，哪些车牌读对了，哪些反而读错了。

| 想验证什么 | 改动 | 保持不变 | 看哪份报告 |
| --- | --- | --- | --- |
| [识别模型训练消融](ocr/README.md) · 省份均衡能否减少首字误读 | 换训练配方，分别训练 | 同一模型的初始权重、训练预算、评测样本 | `training/output/<run>/comparison.md` |
| [推理策略消融](inference/README.md) · 扩框能否找回被裁掉的笔画 | 逐项关掉规则，重放原图 | 模型权重、输入画面、其余规则 | `experiments/inference/build/<run>/photo/summary.md` |

**实拍单模型整牌全对率目标为白天 ≥99.5%、夜晚 ≥98.5%。** 用标注四角测模型，用整车原图测端到端效果。漏检、误读和未通过校验都会影响后者。

## 从哪里开始

- **Linux 双 GPU**　[指定显卡、并行跑实验和查看监控](linux/README.md)。

- **训练三种模型**　[配方](../training/recipes/ablation/README.md)定义采样和增强，[实验表](ocr/study.toml)安排 A–F 组，[队列](ocr/README.md#数据与复现)负责训练和评测。
- **研究 SpatialAttention**　分别对照[长度与重复字符](ocr/spatial_attention/README.md#全量消融与选模)、[解冻范围](ocr/spatial_attention/vision/README.md)和[省份首字监督](ocr/spatial_attention/province/README.md)。这些专项各有独立分组。
- **评估应用规则**　先核对[识别设置](../apps/shared/inference/settings.md)，再看[历史回放结果](inference/results.md)。单项收益可能重叠，整套效果须单独测量。

[指标与分母](../docs/research.md#指标与分母) · [实验记录模板](../docs/experiment-template.md) · [训练单个模型](../training/README.md)
