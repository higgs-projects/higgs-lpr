# SpatialAttention 实验

A 组评测原版 ClearLPR，B–F 从 ClearLPR 起步，复用已训练的颜色头。 [模型实验配置](study.toml)记录上一轮运行和优化器设置；轮数、批量及 B–F 采样方案见[共用实验表](../study.toml)。

**本机 ocr-05 结果**　[A 基线](../../../training/output/ocr-05/baselines/spatial_attention/A/) · [B](../../../training/output/ocr-05-spatial-attention-b/) · [C](../../../training/output/ocr-05-spatial-attention-c/) · [D](../../../training/output/ocr-05-spatial-attention-d/) · [E](../../../training/output/ocr-05-spatial-attention-e/) · [F](../../../training/output/ocr-05-spatial-attention-f/)

看识别率打开[按数据集对比表](../../../training/output/ocr-05/comparison.md)中的 SpatialAttention 行。各训练组目录内，`recognition/validation.json` 记录逐轮验证，`benchmarks/` 保存完成后的分来源整牌 OCR 成绩。

## 字符上下文消融

[SlotContextBlock 四组消融](context/README.md)比较冻结、低学习率、首字独立和首字残差门控。[本机按数据集对比](../../../training/output/context-06/comparison.md)随每组全量评测更新。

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

中断后只重跑 `queue`，从最近完整轮次恢复。汇总见 `training/output/<run>/comparison.md`，各组断点见 `<run>-<组名>/recognition/last.pt`。将 `queue` 换为 `report` 可重建汇总，换为 `replay` 可复算历史分项，单独执行时去掉日志重定向。
