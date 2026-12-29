# SlotContextBlock 消融

[四组配置](study.toml) · [实验前置条件](../../../README.md#专项实验需要什么)

每组评测结束后，在训练机器的 `training/output/context-06/` 查看全量比较 `comparison.md`、分省首字 `provinces.csv` 和误伤与救回 `harm.csv`。

检验相邻字符槽对首字的影响。每组独立载入原版 ClearLPR 和同一颜色头。全网按 D 组分层学习率微调，固定 BN 统计量。颜色头在读号选模后单独训练。

| 组 | 字符上下文 | 初始学习率 |
|---|---|---:|
| frozen | 冻结两层卷积及其 BN 参数，梯度仍传回视觉主干 | 0 |
| slow | 上下文参数以常规值的十分之一更新 | 1e-6 |
| isolated | 首槽单独经过两层共享卷积，其余槽保留上下文 | 1e-5 |
| gated | 首槽特征预测残差倍率 2 × sigmoid(Wx + b)，初值为 1 | 1e-5 |

首槽隔离只作用于字符槽之间的卷积，视觉主干与注意力仍然可以看到整牌。门控可以减弱或增强残差。四组均用当前 [mixed](../../../../training/recipes/mixed.toml) 实拍训练池与 [D 组形变](../../../../training/recipes/ablation/deformation.toml)，共享 15 轮采样顺序。各轮 262,144 次采样，批量 32。按验证集整牌正确数选模，同分优先颜色正确数，再取较早轮次。

每组导出 ONNX 后在原始标注裁图上跑完整公开划分。用来源索引、图像摘要、牌序及真值与上轮逐牌结果 `training/output/ocr-05/module-swap/` 对齐。分省首字和皖川混淆率以真实省份计分母。其他省份误伤率以对应对照原先读对的非皖非川牌为分母，首字与整牌分开算。主表取四个实拍来源等权均值，CBLPRD 合成验证单列。历史 D 和换回上下文的模型用过旧训练池，跨轮差异包含数据变化。

## 启动前

两种平台都需要原版权重、`training/output/baselines/spatial-02-color/`、`training/output/ocr-05-spatial-attention-d/run.json` 和 `training/output/ocr-05/module-swap/*.csv`。Git 不包含这些历史实验产物。首次启动自动生成训练池。每次实验选一个平台，已迁出的队列不要在原机器重新提交。

## Mac 后台队列

在 Mac 的项目根目录用 MPS 串行执行四组。首次运行先自检并创建源码快照。已有快照时跳过这一步。

```bash
uv run --locked python -m experiments.ocr.spatial_attention.context.check
uv run --locked python -m experiments.ocr.spatial_attention.context.stage
```

启动或恢复队列并打开[本机看板](http://127.0.0.1:8765/)。`cleanup-after` 在全部评测结束后注销训练自启动项，保留监控服务。

```bash
.venv/bin/python -m experiments.launch install monitor context-06
.venv/bin/python -m experiments.launch cleanup-after context-06
.venv/bin/python -m experiments.launch status monitor context-06
```

手动停止并取消登录自启用 `.venv/bin/python -m experiments.launch uninstall context-06`。若也要关闭本地看板，将最后的 `context-06` 换成 `monitor`。

## Linux 双卡队列

在 Linux 上，`experiments/linux/run start 0 context slow gated` 表示交给后台，在物理卡 0 上先跑 slow 再跑 gated。末尾可选 `frozen`、`slow`、`isolated`、`gated`，含义见上表。

在服务器上按[双卡实验队列](../../../linux/README.md#双卡实验队列)为每张卡指定分组。两卡共享训练池和采样顺序，各自保存断点。服务器重启恢复需单独启用[开机续训](../../../linux/README.md#context-06-开机续训)。在 Mac 上只需[打开远端看板](../../../linux/README.md#在-mac-查看远端看板)。
