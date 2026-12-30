# 按图像质量分析 OCR

读取 ocr-05 的 CNN+CTC、SpatialAttention、SVTR-T 三个 D 组及两套原版对照。识别用原始公开索引的标注四角，合成裁图直接缩放。三个实拍来源参与汇总，CBLPRD 合成验证另列。无需启动训练，CPU 推理和结果写入均独立于 context-06。

从项目根目录运行。Mac 上用低优先级进程限制额外负荷。scan 也可指定单个或多个来源名重算。

```sh
taskpolicy -b nice -n 18 .venv/bin/python -Bu -m experiments.ocr.quality.scan
.venv/bin/python -B -m experiments.ocr.quality.report
```

本机报告 `training/output/ocr-05/quality/report.html` 可切换来源、时段、指标和去重口径。输入依赖 ocr-05 的 ONNX 与各来源原始评测报告，以及 module-swap 逐牌 CSV 和协议摘要。以原始索引行号、牌序、摘要、标注和可裁状态核对上轮读号。每个模型回验来源总数、可裁数、整牌全对数、词表内首字正确数及长度错误数。

- [scan.py](scan.py) 从原图提取场景光照和统一尺寸的裁图特征。每个来源的原始输出保留在同名 CSV。
- [grade.py](grade.py) 在查看 OCR 成败前按图像特征分五档。类型可重叠，方向性拖影、整体软化、暗部高频及块效应是图像特征，不能单独证明相机运动、失焦、感光噪声或编码来源。L4 表示细节极少，未作人工不可读判定。
- [summarize.py](summarize.py) 写入 *.graded.csv 和 metrics.csv。分级使用有效裁图，空读算长度错误。首字按首字符精确匹配，另列 31 省简称子集。protocol 行的整牌分母保留无效记录。unique 视图按同来源照片摘要、牌序和真值去重。实拍汇总按样本加权。
- [examples.py](examples.py) 固定按摘要选择例图，识别分歧图另用模型结果筛选。光照估计使用整车画面，时段不确定者单列。缺少可信时段真值，不能直接验收昼夜目标。

报告中的同分布比较取估计白天和夜晚合并后的 L0–L4 样本比例，分别加权两个时段的分档整牌识别率。只调整清晰度构成，未控制省份、来源及其他差异。CSV 中 `wan_chuan` 是皖误读为川的数量，`wan_chuan_only` 还要求后续字符全部正确。

这些图像特征仅用于历史实验。当前评测按[来源子集和已核实时段](../../../docs/research.md#按来源子集和时段统计)统计。
