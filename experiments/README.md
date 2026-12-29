# 实验指南

消融实验用同一批样本做对照，观察改变某个因素后，哪些车牌读对了，哪些反而读错了。

| 想验证什么 | 改动 | 保持不变 | 看哪份报告 |
| --- | --- | --- | --- |
| [识别模型训练消融](ocr/README.md) · 省份均衡能否减少首字误读 | 换训练配方，分别训练 | 同一模型的初始权重、训练预算、评测样本 | `training/output/<run>/comparison.md` |
| [推理策略消融](inference/README.md) · 扩框能否找回被裁掉的笔画 | 逐项关掉规则，重放原图 | 模型权重、输入画面、其余规则 | `experiments/inference/build/<run>/photo/summary.md` |

**实拍单模型整牌全对率目标为白天 ≥99.5%、夜晚 ≥98.5%。** 用标注四角测模型，用整车原图测端到端效果。漏检、误读和未通过校验都会影响后者。

## 第一个对照实验

**问题**　不增加训练步数，给样本较少的省份更多抽样机会，能否提高首字识别率，同时保持整牌正确率？

**准备**　只需[公开主库](../training/data/README.md#从原包建库)和仓库中的 SpatialAttention 预训练权重。没有数据时可先做 [12 张合成图验证](../training/README.md#快速验证)。两组分别从相同权重开始，固定数据版本、种子 3912、批量 32、15 轮和每轮 262,144 次抽样。对照组用 [baseline](../training/recipes/baseline.toml) 自然补抽，实验组用 [balanced](../training/recipes/balanced.toml) 按省份和号码加权补抽。两组均不追加独立颜色补训。

**先预览**　从项目根目录执行。核对两组 `sources` 和 `real` 一致，再比较 `epochs[0].prefixes`。这一步不训练模型。

```bash
uv run --locked -m training sample --recipe baseline
uv run --locked -m training sample --recipe balanced
```

**再训练**　以下是两次全量训练。先按平台选择一条设备设置命令，再在同一个终端运行循环。两组使用同一张卡。前台运行时保持终端连接，后台提交见 [Linux 调度](linux/README.md#单模型训练)。

| 平台 | 先在当前终端执行 |
| --- | --- |
| [Mac 本地](../training/README.md#mac-本地训练) | `device=mps` |
| [Linux 服务器](linux/README.md#服务器环境) | `export device=cuda CUDA_VISIBLE_DEVICES=0`，将 0 换成空闲卡号 |

```bash
for recipe in baseline balanced; do
  uv run --locked -m training train --target recognition --recognizer spatial_attention \
    --recipe "$recipe" --run "province-$recipe" --device "$device" \
    --recognition-epochs 15 --recognition-batch 32 || break
done
```

**最后评测**　两组都完成后，检查各自的 `recognition/validation.json`，冻结选出的权重。下面的命令对同一内部测试集计分，同时生成各公开来源的成绩。

```bash
for run in province-baseline province-balanced; do
  uv run --locked -m training evaluate --run "$run" || break
  uv run --locked -m training.benchmark all --models "training/output/$run/models" \
    --by-province --output "training/output/$run/benchmarks" || break
done
```

打开 `training/output/<run>/test.json`，比较以下字段。记录实验组减对照组的百分点差，再看 `benchmarks/` 的各来源结果，合成与实拍分列。未标注昼夜的整体成绩不能用来验收昼夜目标。

| 字段 | 回答的问题 |
| --- | --- |
| `prefix_macro_accuracy` | 每个有样本的省份等权，首字是否更准？ |
| `metrics.whole_plate_accuracy` | 所有车牌逐块计分，整牌全对率是否下降？ |
| `province_macro_accuracy` | 各省等权时，整牌全对率是否提高？ |
| `provinces` | 哪些省份改善或退步，各有多少测试样本？ |

## 专项实验需要什么

下面列的是独立入口。上面的两组训练不会生成历史研究所需的全部文件。历史实验名称和文件路径以各自页面为准，仓库不含 `training/output/`。

| 目标 | 先准备 | 指引 |
| --- | --- | --- |
| 只改应用推理规则 | 实拍整车测试图、随仓库发布的模型、Mac 原生运行库 | [推理消融](inference/README.md) · [如何看救回与误伤](inference/README.md#如何读报告) |
| 逐步研究 SpatialAttention | 早期基线权重及报告，后续阶段复用前一阶段的输出 | [长度与重复字符](ocr/spatial_attention/README.md#全量消融与选模) → [解冻范围](ocr/spatial_attention/vision/README.md) → [省份首字](ocr/spatial_attention/province/README.md) |
| 复现三模型 A–F | 前置实验计划、历史样本池、原版和上轮结果 | [消融配方](../training/recipes/ablation/README.md) · [实验表](ocr/study.toml) · [运行和评测](ocr/README.md#数据与复现) |
| 分析错例与环境 | ocr-05 权重、原始报告和逐牌对照文件 | [清晰度与昼夜分级](ocr/quality/README.md) |
| 研究字符上下文 | 独立颜色头、D 组清单、`ocr-05/module-swap/` 逐牌 CSV 和协议 | [四组消融](ocr/spatial_attention/context/README.md) · [双卡调度和续训](linux/README.md#双卡实验队列) |

[文档导航](../docs/README.md) · [指标与分母](../docs/research.md#指标与分母) · [实验记录模板](../docs/experiment-template.md) · [训练单个模型](../training/README.md)
