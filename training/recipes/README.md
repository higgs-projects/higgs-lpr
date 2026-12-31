# 识别训练配方

CNN+CTC、ClearLPR 和 SVTR-T 共用这两份配方。[正式训练配置](../configs/README.md)默认用 `balanced`。没有 CBLPRD 或要做实拍对照时用 `baseline`。

| 配方 | 每轮实拍 | 每轮合成 | 抽样方式 |
| --- | ---: | ---: | --- |
| [baseline](baseline.toml) | 262,144 | 0 | 先遍历实拍训练牌，再等概率有放回补足 |
| [balanced](balanced.toml) | 131,072 | 131,072 | 从两池分别加权、有放回抽取，合并打乱 |

实拍池合并 CCPD2019、CCPD2020 和 CRPD 的训练牌。合成池只取 CBLPRD 的训练牌。表中统计主样本抽取次数，拼接辅助图不额外计数。`balanced` 每轮可能重复或漏抽个别图片，不给省份设硬配额。两份配方共用[数据隔离规则](../data/README.md)，`custom` 只做测试。验证、测试和 YOLO 定位训练不使用这些抽样与拼接策略。

## 预览采样

在项目根目录运行。预览只在临时目录生成索引，不训练。命令行的 `--seed` 可覆盖配方种子 3912。CBLPRD 默认目录为 `$PLATE_ROOT/datasets/cblprd`。若在其他位置，用 `--cblprd PATH` 指向包含 `train/` 和 `val/` 的目录。

```bash
uv run --locked -m training sample --recipe baseline --epoch 11 --recognition-epochs 15
uv run --locked -m training sample --recipe balanced --epoch 1
uv run --locked -m training sample --recipe balanced --epoch 11 --recognition-epochs 15
```

`real` 和 `synthetic` 是隔离后可用的池大小。每轮看 `epochs[]` 中的 `draws` 和 `prefixes`。`balanced` 另列实拍与合成次数、来源分组 `groups`、实际拼接次数 `cutmix`。训练时将同一个 `--recipe` 传给 [training train](../README.md)，总轮数与预览保持一致。

本机 lpr/v2 预览示例，种子 3912，取 15 轮中的第 11 轮。两份配方都抽 262,144 次，`baseline` 的皖牌有 212,782 次（81.17%），`balanced` 有 86,058 次（32.83%），后者实际拼接 78,400 次。更换清单或种子后应重新预览。

## balanced 如何降低皖牌占比

参考 ClearLPR 的[联合训练配置](https://github.com/SunlifeV/ClearLPR/blob/ea25fb4a07aca54c319b4c0c23a0a7d0d225f988/configs/ccpd_cblprd.yaml)和[采样实现](https://github.com/SunlifeV/ClearLPR/blob/ea25fb4a07aca54c319b4c0c23a0a7d0d225f988/data/dataset.py)。本项目把 CRPD 并入实拍池，固定每池一半预算，模型结构、损失与优化器由各训练器负责。

[采样器](../sampling/balanced.py)按实拍来源及场景子集、合成牌类型分组。每块牌的权重为 `组内样本数 ^ (−组指数) × 牌内最低字符频次 ^ (−字符指数) × 双行系数`。字符频次从两个训练池一起统计，双行系数为 1.8，其他为 1。每池分别归一化。CRPD 的 double 子集表示一图多牌，双行加权看单块牌的标注。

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
- `sampling/<轮次>.npy` 的索引从 0 开始，先实拍后合成。拼接轮有两列，第二列是辅助图索引，−1 表示原图。对照模型时核对清单、种子、总轮数及每轮 `sha256`。
- `recognition/validation.json` 保存每轮验证指标。首字准确率看 `province_accuracy`，各省整牌准确率等权平均看 `province_macro_accuracy`。详见[统计代码](../evaluation/metrics.py)。
