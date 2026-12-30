# SpatialAttention 实验

A 组评测原版 ClearLPR，B–F 从 ClearLPR 起步，复用已训练的颜色头。 [模型实验配置](study.toml)记录上一轮运行和优化器设置；轮数、批量及 B–F 采样方案见[共用实验表](../study.toml)。

**ocr-05 结果位置**　相对训练机器的 `training/output/`，A 组在 `ocr-05/baselines/spatial_attention/A/`，B–F 组在 `ocr-05-spatial-attention-{b,c,d,e,f}/`。首次实验见[入门对照](../../README.md#第一个对照实验)。

按数据集对比时查看 `ocr-05/comparison.md` 中的 SpatialAttention 行。各训练组目录内，`recognition/validation.json` 记录逐轮验证，`benchmarks/` 保存完成后的分来源整牌 OCR 成绩。

## 对照原版 ClearLPR

[官方联合训练版](https://github.com/SunlifeV/ClearLPR/tree/ea25fb4a07aca54c319b4c0c23a0a7d0d225f988/runs/ccpd_cblprd_spatial_auxctc_20261217-222454/weights)的 `best.onnx` 保持原始字节，文件摘要见[来源记录](../../../models/reference/SunlifeV/source.json)。两版使用相同的 RGB 输入、83 类字表和八位置解码。原版仅输出号码。下列命令在同一份 CRPD 测试集上按标注四角裁正，比较原版与仓库已发布模型的整牌正确率 `total.exact_per_plate`。

```bash
uv run --locked --no-group train -m training.benchmark crpd --recognizer clearlpr \
  --workers 4 --output training/output/compare/clearlpr
uv run --locked --no-group train -m training.benchmark crpd --recognizer spatial_attention \
  --workers 4 --output training/output/compare/spatial_attention
```

`--workers 4` 使用四个评测线程。可将 `crpd` 换为 `all` 逐一评测[五个来源](../../../training/data/README.md#分来源评测)。加 `--by-province` 可查看各省首字识别率和混淆矩阵。比较自己的训练结果时，把第二次调用的 `--recognizer spatial_attention` 换成 `--models training/output/spatial01/models`，另设报告目录。结果不含定位误差、强光补读或底色评分。官方模型联合训练使用过 CCPD 和 CBLPRD，报告时应区分同来源评测和跨来源评测。

## 困难场景消融

[robust-07 五组实验](robust/README.md)在固定验证集上比较模糊、光照和同省质量分层。

## 字符上下文消融

[SlotContextBlock 四组消融](context/README.md)比较冻结、低学习率、首字独立和首字残差门控。`training/output/context-06/comparison.md` 随每组全量评测更新。

## 长度与重复字符消融

[模型与常规训练](../../../training/recognition/spatial_attention/README.md) · [逐层解冻](vision/README.md) · [省份首字](province/README.md) · [三模型 A–F](../README.md)

## 全量消融与选模

本专项只研究长度与重复字符。[六组实验](study.py)固定 ClearLPR 初始化、`mixed`、种子 3912、批量 32 和 15 轮。冻结主干及注意力，缓存位置与颜色特征。[训练损失](ablation.py)使用真值监督，关闭常规微调中的 KL 项。

| 组 | 可训练的读号模块 | 读号损失 |
| --- | --- | --- |
| `color` | 全部冻结 | 只训练颜色头，随后用额外颜色集补训 |
| `context` | 位置上下文 | 八位置交叉熵 |
| `heads` | 位置上下文、共享分类器 | 八位置交叉熵 |
| `length` | 同 heads | 另加 0.5 倍位置占用损失 |
| `repeat` | 同 heads | 另加 0.5 倍相邻重复损失 |
| `both` | 同 heads | 同时加上以上两项 |

除 `color` 外，各组使用同一冻结颜色头。位置占用损失判断该位是否为空，相邻重复损失判断后一位是否等于前一位真值。以 `heads` 为对照，分别观察两种损失和组合效果。按验证集八位置全对数选模，同分依次看底色正确数和较早轮次。

从仓库根目录运行，需要已有的基线和原版报告。`--previous` 接收运行名，先查 `training/output/`，再查 `training/output/baselines/`。新实验换用新名称。日志末尾的完成标记供[解冻实验](vision/README.md)读取。

```bash
module=experiments.ocr.spatial_attention
out=training/output
run=spatial-02-next
uv run --locked --no-sync --offline -m "$module" prepare --run "$run" --previous spatial-attention-mixed-01
uv run --locked --no-sync --offline -m "$module" queue --run "$run" \
  --reference "$out/baselines/reference-comparison-mixed-01/clearlpr" --svtr "$out/baselines/svtr-mixed-01-r2" \
  >> "$out/$run/queue.log" 2>&1
```

`prepare` 比对样本并缓存特征，`queue` 执行六组训练和评测。`--run` 指定新实验名，`--previous` 指定要匹配的旧训练名。`--reference` 是原版 ClearLPR 的报告目录，`--svtr` 是上一轮 SVTR-T 的运行目录。

中断后只重跑 `queue`，从最近完整轮次恢复。汇总见 `training/output/<run>/comparison.md`，各组断点见 `<run>-<组名>/recognition/last.pt`。将 `queue` 换为 `report` 可重建汇总，换为 `replay` 可复算历史分项，单独执行时去掉日志重定向。
