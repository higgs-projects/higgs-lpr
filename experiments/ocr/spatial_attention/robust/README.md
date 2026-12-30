# robust-07 · SpatialAttention 困难场景

只看标注裁图的单模型整牌 OCR。固定初始 ClearLPR、颜色头、全网络解冻、批量 32、随机种子 3912。每组独立训练 15 轮，每轮抽取 262,144 次。15 轮合计必须覆盖整个训练池，每省每轮最多占 30%。

| [分组](study.toml) | 相对本轮 A 的改动 | 索引 |
|---|---|---|
| A | 复用 ocr-05 D 的字符形变，在新划分上重训 | A |
| B | 35% 概率模拟运动模糊、离焦、低分辨率或压缩 | A |
| C | 35% 概率模拟弱光噪声、过曝或局部眩光 | A |
| D | 保留每张图首次访问，同省内对后续访问以 50% 概率按来源和画质重采样 | D |
| E | 同时开启 B、C、D，模糊和光照独立抽取 | D |

## 验证和选模

从 mixed 的实拍训练数据按完整车牌号、图像和父图关联分组，排除与保留集冲突的组，再固定留出约 5%。本次训练 294,462 块，新留出 15,640 块，原验证集 15,693 块。custom 只作测试隔离。每轮按以下加权总分选最高轮，公开测试集不参与选模。

- 40% 原验证集整牌正确率。
- 30% 新留出集的九项困难场景整牌正确率均值。低细节、垂直边缘弱、暗、亮、高光截断、低对比、小牌、倾斜和透视形变可重叠。阈值只从各来源训练样本估计。
- 15% 新留出集各省首字正确率的宏平均，每省至少 30 块。所有省的明细均保留。
- 15% 从新留出集固定抽 4,096 块，各施加一次模糊和光照扰动，两项整牌正确率取均值。

## P40 运行

先按 [Linux 环境](../../../linux/README.md) 准备数据与依赖。沿用服务器上的 `baselines/spatial-02-color`、`ocr-05/module-swap`、`context-06/plan.json`。只在首次部署时执行下列命令，已有同名快照时停止，避免覆盖运行中实验。

```bash
cd /work/higgs/higgs-lpr
source experiments/linux/env.sh
experiments/linux/stage-robust
install -Dm644 experiments/linux/higgs-lpr-robust@.service ~/.config/systemd/user/higgs-lpr-robust@.service
systemctl --user daemon-reload
systemctl --user enable --now higgs-lpr-robust@{0,1}.service
```

两卡共用一份验证集和采样计划。首次启动自动依次执行 `experiments.ocr.spatial_attention.robust.prepare` 和 `experiments.ocr.spatial_attention.robust --plan`。卡 0 依次跑 A、C、D，卡 1 依次跑 B、E。每组用 `--arm` 指定小写组名，完成训练、导出和五个来源评测后再跑下一组。重启后从最后完整轮恢复，已完成组跳过。

```bash
systemctl --user status higgs-lpr-robust@{0,1}.service --no-pager
journalctl --user -u 'higgs-lpr-robust*' -n 20 --no-pager
cd /work/higgs/higgs-lpr/training/output
tail -n 4 robust-07-?.log
```

## 看结果

每组逐轮成绩在 `robust-07-<组>/recognition/validation.json`。共享目录 `robust-07/` 下的 `pool/seal.json` 保存样本数和阈值，`orders/A.toml` 到 `E.toml` 可直接交给正式训练的 `--recipe`。配方复用采样和增强，实验留出划分及选模方法单独保存在本实验。

每组评测完成后更新 `comparison.md`。查看 `summary.csv` 的整牌正确率和皖川双向混淆次数、分母及比例，`provinces.csv` 的各省首字正确率，`harm.csv` 的其他省份误伤和纠正数，`subsets.csv` 的来源子集，`lighting.csv` 的分时段结果。原版、历史 D、换回上下文及已有 context-06 冻结和门控结果仅供参考。白天目标 99.5%，夜间 98.5%，无可靠时段真值的样本记未知。合成和压力测试结果单列。
