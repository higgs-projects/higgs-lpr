# 识别训练配方

CNN+CTC、ClearLPR 和 SVTR-T 共用这两份配方。[正式训练配置](../configs/README.md)中 ClearLPR 和 SVTR-T 用 `balanced`。CNN+CTC 使用 `baseline` 的来源并指定 `--ctc-upstream`，每轮只打乱并遍历一次，覆盖下表的固定样本量。预览命令为 `uv run --locked -m training sample --recipe baseline --ctc-upstream`。

| 配方 | 每轮实拍 | 每轮合成 | 抽样方式 |
| --- | ---: | ---: | --- |
| [baseline](baseline.toml) | 262,144 | 0 | 先遍历实拍训练牌，再等概率有放回补足 |
| [balanced](balanced.toml) | 131,072 | 131,072 | 两池分别抽样，实拍配额可包含 OpenITS |

基础实拍池合并 CCPD2019、CCPD2020 和 CRPD 的训练牌。合成池只取 CBLPRD 的训练牌。表中统计主样本抽取次数，拼接辅助图不额外计数。`balanced` 每轮可能重复或漏抽个别图片，不给省份设硬配额。两份配方共用[数据隔离规则](../data/README.md)，`custom` 只做测试。验证、测试和 YOLO 定位训练不使用这些抽样与拼接策略。

## 预览采样

在项目根目录运行。预览只在临时目录生成索引，不训练。命令行的 `--seed` 可覆盖配方种子 3912。CBLPRD 默认目录为 `$PLATE_ROOT/datasets/cblprd`。若在其他位置，用 `--cblprd PATH` 指向包含 `train/` 和 `val/` 的目录。

```bash
uv run --locked -m training sample --recipe baseline --epoch 11 --recognition-epochs 15
uv run --locked -m training sample --recipe balanced --epoch 1
uv run --locked -m training sample --recipe balanced --epoch 11 --recognition-epochs 15
```

`real` 和 `synthetic` 是隔离后可用的池大小。每轮看 `epochs[]` 中的 `draws` 和 `prefixes`。`balanced` 另列实拍与合成次数、来源分组 `groups`、实际拼接次数 `cutmix`。训练时将同一个 `--recipe` 传给 [training train](../README.md)，总轮数与预览保持一致。

## OpenITS 如何补充实拍

`balanced` 的 `[openits]` 在共享库已[导入 OpenITS](../data/README.md#可选的-openits-与颜色库)时生效。独立 `--data`、未安装补充库或移除该节时沿用基础采样。CNN+CTC 的 `--ctc-upstream` 对照保留 `baseline`，研究均衡采样时用 `--recipe balanced` 并去掉该开关。

1. 再次排除与主库、当前验证集或测试集重合的号码和文件。合格功能牌每轮各取一次，保留完整号码，不参与省份拼接。
2. 剩余实拍名额从基础池抽取。每帧权重除以同号帧数，再乘以该首字的不同号码数的 `−province_alpha` 次幂。默认指数 0.30，每轮同一实拍号码最多作为主样本抽取 `max_per_number = 5` 次。两项参数均不限制合成数据和拼接辅助图。
3. 保持合成配额和每轮总量不变。查看 `openits.included`、`distinct_per_province` 和 `epochs[].prefixes`，分别核对补充量、实拍不同号码数和全轮首字次数。抽样改善覆盖，仍允许省份之间有数量差异。

## balanced 如何降低皖牌占比

参考 ClearLPR 的[联合训练配置](https://github.com/SunlifeV/ClearLPR/blob/ea25fb4a07aca54c319b4c0c23a0a7d0d225f988/configs/ccpd_cblprd.yaml)和[采样实现](https://github.com/SunlifeV/ClearLPR/blob/ea25fb4a07aca54c319b4c0c23a0a7d0d225f988/data/dataset.py)。本项目把 CRPD 并入实拍池，固定每池一半预算，模型结构、损失与优化器由各训练器负责。

[采样器](../sampling/balanced.py)按实拍来源及场景子集、合成牌类型分组。每块牌的权重为 `组内样本数 ^ (−组指数) × 牌内最低字符频次 ^ (−字符指数) × 双行系数`。字符频次从两个训练池一起统计，双行系数为 1.8，其他为 1。无 OpenITS 时每池分别归一化。有 OpenITS 时，基础实拍池还按上面的同号帧数和首字权重调整，抽满上限的号码退出本轮候选。CRPD 的 double 子集表示一图多牌，双行加权看单块牌的标注。

| 默认 15 轮 | 组指数 | 字符指数 | 省份拼接 |
| --- | ---: | ---: | --- |
| 1–10 | 0.25 | 0 | 关闭 |
| 11–12 | 0.30 | 0.20 | 以 35% 概率尝试 |
| 13–15 | 0.30 | 0.20 | 关闭 |

第一阶段轮数取 Python 的 `round(总轮数 × 0.70)`。第二阶段提高含低频字符的车牌权重。最后三轮停用拼接，保留第二阶段权重。总轮数很短时可能没有拼接轮次。

[省份拼接](../sampling/samples.py)保留主图首字，后续字符取同类型、同长度的单行训练牌，接缝混合两列像素，目标同步改成 `A[0] + B[1:]`。双行、类型不明、无合适搭档或新号码命中保留名单时跳过。三种模型按自己的输入尺寸执行拼接，使用同一组图片索引和号码。

## 采样和图像增强

自定义配方可用 `[province_color]` 和 `alpha = 0.35` 开启[省份与底色联合加权](../sampling/joint.py)。仅适用于 `source_balanced`，在实拍、合成池中分别按该组合出现次数的 `−alpha` 次幂调整权重。两池的抽样次数不变，底色未知单列。

[配方解析](../sampling/recipe.py)校验配置，[采样器](../sampling/sampler.py)先隔离留出数据，再按 `natural` 或 `source_balanced` 生成索引。自定义配方可选用[训练图像增强](../recognition/README.md#训练图像增强)。这些增强只在训练读取图片时执行，不改变预览统计。

## 复现

- `training/output/<run>/recipe.toml` 保存配方原文。`run.json` 的 `sampling` 保存种子、清单和隔离摘要、各轮统计及索引摘要。
- `sampling/<轮次>.npy` 的索引从 0 开始，依次为基础实拍、可选的 OpenITS 功能牌和合成牌。拼接轮有两列，第二列是辅助图索引，−1 表示原图。对照模型时核对清单、种子、总轮数及每轮 `sha256`。
- `recognition/validation.json` 保存每轮验证指标。首字准确率看 `province_accuracy`，各省整牌准确率等权平均看 `province_macro_accuracy`。详见[统计代码](../evaluation/metrics.py)。
