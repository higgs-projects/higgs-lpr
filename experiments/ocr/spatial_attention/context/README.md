# SlotContextBlock 消融

[四组配置](study.toml) · [全量比较](../../../../training/output/context-06/comparison.md) · [分省首字](../../../../training/output/context-06/provinces.csv) · [误伤与救回](../../../../training/output/context-06/harm.csv)

检验相邻字符槽对首字的影响。每组独立载入原版 ClearLPR 和同一颜色头。全网按 D 组分层学习率微调，固定 BN 统计量。颜色头在读号选模后单独训练。

| 组 | 字符上下文 | 初始学习率 |
|---|---|---:|
| frozen | 冻结两层卷积及其 BN 参数，梯度仍传回视觉主干 | 0 |
| slow | 上下文参数以常规值的十分之一更新 | 1e-6 |
| isolated | 首槽单独经过两层共享卷积，其余槽保留上下文 | 1e-5 |
| gated | 首槽特征预测残差倍率 2 × sigmoid(Wx + b)，初值为 1 | 1e-5 |

首槽隔离只作用于字符槽之间的卷积，视觉主干与注意力仍然可以看到整牌。门控可以减弱或增强残差。四组均用当前 [mixed](../../../../training/recipes/mixed.toml) 实拍训练池与 [D 组形变](../../../../training/recipes/ablation/deformation.toml)，共享 15 轮采样顺序。各轮 262,144 次采样，批量 32。按验证集整牌正确数选模，同分优先颜色正确数，再取较早轮次。

每组导出 ONNX 后在原始标注裁图上跑完整公开划分。用来源索引、图像摘要、牌序及真值与 [上轮逐牌结果](../../../../training/output/ocr-05/module-swap/) 对齐。分省首字和皖川混淆率以真实省份计分母。其他省份误伤率以对应对照原先读对的非皖非川牌为分母，首字与整牌分开算。主表取四个实拍来源等权均值，CBLPRD 合成验证单列。历史 D 和换回上下文的模型用过旧训练池，跨轮差异包含数据变化。

## 运行

Linux 上通过[单卡启动器](../../../linux/README.md)指定分组。两张 GPU 各跑一个进程，分组共享数据池与实验计划，独立保存断点和日志。以下命令适用于 Mac。

在仓库根目录首次执行。需要历史 D 组、交叉替换预测、原版权重和 spatial-02-color。首次启动自动生成缓存。已有快照时直接用最后一条命令恢复，按整轮断点续训。监控服务运行时可用 cleanup-after 在评测全部结束后自动注销该队列。

```bash
uv run --locked python -m experiments.ocr.spatial_attention.context.check
uv run --locked python -m experiments.ocr.spatial_attention.context.stage
.venv/bin/python -m experiments.launch install context-06
```
