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

## 复用已完成的盲读

`blind-01-core` 的 109,949 个独立裁图对应 151,352 条公开评测记录。分级保存在共享库 `quality/`，后续评测无需重做盲读。运行以下命令校验，再用公共模型评测一个来源。

```sh
uv run --locked --no-group train -m training.data.quality
uv run --locked --no-group train -m training.benchmark crpd --recognizer spatial_attention
```

查看 [`quality.groups`](../../../docs/research.md#按盲读质量分组)。三库共有 17,768 条记录完全未读出字符，133,584 条至少读出一个字符。两组都保留在完整评测中。

## 三库逐牌盲读

[blind.py](blind.py) 读取 CCPD2019、CCPD2020、CRPD 的原始评测划分。每库内原图摘要与四角相同的记录共用一次盲读。同图多牌分别看。页面只展示编号、原图局部和透视矫正图，读完一页后锁定答案，再由 [blind_report.py](blind_report.py) 对照原始标注和模型预测。

| 等级 | 目视依据 |
|---|---|
| A | 较有把握读全 |
| B | 局部笔画或字符有疑问 |
| C | 严重模糊、过曝等导致难以读全 |
| D | 遮挡、截断或裁框可疑 |

等级描述 GPT 读图时的把握，与是否命中标注分开。不要用模型预测或上面的 L0–L4 自动推算，也不要依据分级删除测试样本。

在项目根目录运行。首次建库只执行一次 `index`，断点续读从 `status` 开始。

```sh
blind() { .venv/bin/python -Bu -m experiments.ocr.quality.blind "$@"; }
blind status
blind next --count 5
# 逐页查看 next 输出的图片。必要时放大指定编号
blind zoom --page "$page" --slot 3 12
# page 和 sha 取自 next。answers.txt 按编号写入等级紧接读号，空格分隔，未知字写 ?
blind submit --page "$page" --sha "$sha" < answers.txt
blind report
```

盲读进行期间，断点和报告在 `training/output/blind-01/`。首次汇总需要该目录下 `history/ocr-05/module-swap/`、`history/context-06-{slow,isolated,gated}/benchmarks/` 以及 `training/output/context-06-frozen/benchmarks/` 的历史逐牌结果。其余五个 ONNX 从本机模型库固定版本，仅对已盲读的新增裁图做单线程推理。

`comparison.md` 按原始记录统计单模型整牌全对率，保留重复样本和无效框。无效框计错。另见逐牌记录 `grades.csv` 和同时提供原始、去重口径的 `metrics.csv`。去重时取首次出现的记录。未读样本暂不计分，轮换取样的阶段汇总不能外推到全库。

辅助清单 `filtered.csv` 只排除 GPT 完全没读出字符的样本（读号全部为问号），对应明细在 `excluded.csv`。两表合并等于 `grades.csv`。筛选独立于真值和模型输出，覆盖率以已读原始记录为分母。

### 固化新分级

只在全量完成且目标库尚无 `quality/` 时执行。导出从只读的 `review.sqlite` 提取观察记录，核对原始划分、摘要和牌序，通过后一次性发布。已有版本不会被覆盖。

```sh
uv run --locked --no-group train -m experiments.ocr.quality.freeze --run training/output/blind-01
uv run --locked --no-group train -m training.data.quality
```

本次报告和 CSV 已归档到本机项目的 `archive/blind-01/`，同目录的 `evidence.zip` 保留数据库、历史预测和模型快照。归档不提交 Git。读取分级无需解压。
