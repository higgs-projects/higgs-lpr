# 车牌数据与划分

[配置文件](../datasets.toml)默认指向 `~/Documents/data/datasets/lpr`。五个来源各自保留原始 ZIP 和索引，训练任务通过清单引用图片。整车图按需从 ZIP 读取，校正后的车牌图存为 160 × 64 PNG，多个项目可共享同一份数据。

## 数据流

```text
originals/  原始 ZIP
    ↓
datasets/   按来源索引图片、标注、原始划分和文件摘要
    ├── manifests/    按任务组织 train、val、test
    └── benchmarks/   按来源保留评测划分和子集
metadata/   数据版本、排重依据和排除记录
```

每个任务的 `<split>/labels.jsonl` 每行描述一张图。一张整车图可产生多张车牌裁图，裁图用 `scene_sha256` 和 `plate_index` 关联原图与车牌。字段定义见 [plate/v1](FORMAT.md)。

| 路径 | 用途 | train | val | test |
| --- | --- | ---: | ---: | ---: |
| `manifests/detection` | 整车图，定位和双分辨率教师共用 | 166,135 | 21,108 | 104,688 |
| `manifests/recognition` | 校正后的单牌图，供 四种单尺度识别器 训练 | 171,510 | 22,438 | 106,492 |
| `manifests/color` | 仅有底色标注的裁图 | 14,843 | 719 | — |
| `datasets/cblprd/crops` | 可选合成裁图 | 325,005 | 17,105 | — |

## 配置与校验

在项目根目录执行。`PLATE_ROOT` 或 `--root` 设置共享根目录，`PLATE_CONFIG` 或 `--config` 指定其他配置。独立数据集用 `--data` 指定，再用 `--train-dir`、`--val-dir`、`--test-dir` 分别覆盖路径。单独检查某项任务时，在 `paths` 或 `check` 后加 `--source detection`、`recognition`、`color` 或 `cblprd`。

```bash
uv run --locked --no-group train -m training paths
uv run --locked --no-group train -m training check
uv run --locked --no-group train -m training.data.library.audit
```

主库使用 CCPD2019、CCPD2020 和 CRPD。先保护各来源的留出组，再按图片摘要和完整号码排重。多牌图中任一号码跨组冲突，整图退出低优先级组。`check` 验证图片、标注和裁图关联，`library.audit` 用来源索引核对隔离情况。精确查重无法排除相邻帧、重编码图片或上游预训练重叠。

**CCPD2019 Base** 的官方训练、验证文件名与本地原包未匹配。项目按完整号码分组，取 `SHA256("842:" + 号码)` 前八字节的大端整数模 100，低于 10 分给验证组。论文需注明这是自定义训练划分。

### 省份分布

训练组有 128,205 个不同号码，皖牌占裁图的 81.20%。四种单尺度识别器 可用 `--recognition-prefix-cap 5000 --seed 3912` 按首字无放回抽样，保留 31,077 张。只改变主训练组，比较时同时报告训练步数与各省份表现。

### 颜色辅助训练

主训练组中 28,010 块牌有底色标注，含蓝 23,088、黄 4,524、白 398。主验证组有颜色标注的 6,248 块也只覆盖这三类。其余样本仍参与读号训练。

五种识别器 均可追加 `--color`，冻结读号参数并在所选训练设备上[微调五色分类层](../recognition/color.py)。默认 15 轮，按颜色验证集宏平均召回率选轮，包含第 0 轮。独立库覆盖黑、蓝、绿、白、黄，其中 7,593 张缺少号码关联，无法完全验证号码级隔离。补训效果需另用独立五色测试集确认。

### 可选的 CBLPRD-330k 识别训练补充

四种单尺度识别器 的 `--cblprd` 从合成训练组按类别抽样，每类默认最多 200 张。训练前过滤已知主库号码和合成验证号码。启用时另核对外部留出组，分开报告合成数据与道路数据。

## 分来源评测

```bash
uv run --locked --no-group train -m training.benchmark crpd --models training/output/exp01/models
uv run --locked --no-group train -m training.benchmark all --models training/output/exp01/models \
  --workers 4 --output training/output/exp01/benchmarks
uv run --locked -m training.benchmark all --teacher training/output/dual_scale01/recognition \
  --device mps --batch 64 --workers 4 --output training/output/dual_scale01/benchmarks
```

[评测器](../benchmark.py)按来源清单计数，保留跨子集重复项。下面是本地构建的 lpr/v2 评测范围，实际数量以共享库中的 `metadata/release.json` 为准。命令中可替换来源名，省略 `--models` 时使用[公共模型](../../models/README.md)，可用 `--recognizer cnn_ctc` 覆盖默认选择。

`all` 逐一评测五个来源，`--output` 为每个来源保存一份 JSON。端侧模型用 ONNX Runtime 在 CPU 上运行。教师用 `--teacher` 加载选中的权重，从同一组四角裁出两路视图，只使用主读号输出。两者都不运行检测器、格式修正或模型融合。使用 `--limit` 时只检查前若干张，结果文件名带 `.limited`。

| 来源 | 评测划分 | 图像条目 | 不同文件内容 |
| --- | --- | ---: | ---: |
| [ccpd2019](https://github.com/detectRecog/CCPD/tree/02aaea15137c4d2fe662e57d257c6822356e9304/split) | test 六个子集 | 141,982 | 100,579 |
| [ccpd2020](https://github.com/detectRecog/CCPD) | green/test | 5,006 | 5,006 |
| [crpd](https://github.com/yxgong0/CRPD) | single、double、multi 的 test | 2,507 | 2,507 |
| [clpd](https://github.com/wangpengnorman/CLPD_dataset) | 项目整库留出 | 1,200 | 1,180 |
| [cblprd](https://github.com/SunlifeV/CBLPRD-330k) | 合成 val | 17,105 | 17,105 |

`exact_per_plate` 按车牌标注逐块计分。整车图使用真实四角，合成图直接读裁图。CRPD 的 2,507 张测试图包含 4,364 块牌，缺号、无效四角和解码失败仍计入分母。与论文比较时需对齐训练来源、重复项和计分规则。使用[隔离检查](library/audit.py)核对来源重叠。

对每个来源或子集，`required_995` 是达到 99.5% 所需的最少正确数，即总牌数减去总牌数整除 200 的商。`additional_exact` 表示还需净增的正确数，`gap_pp` 是目标减去实测全对率的百分点差，负数表示已超过目标。判定使用原始计数。

错误按互斥类别统计。先记录缺号、解码失败与无效四角。参与推理的标注若含字表外字符，计入 `outside_vocabulary`。其余错误按长度不符、仅首字符错误、仅其他一位错误、同长度多位错误分别计入 `wrong_length`、`wrong_prefix`、`wrong_single`、`wrong_multiple`。没有出现的错误项按零处理。

## 从原包建库

在新根目录放入 `originals/` 和五个原包，另备固定的三份 CCPD 划分清单。以下命令重建公开来源，独立颜色库、自有照片与合成裁图副本需单独保留。

```bash
uv run --locked --no-group train -m training.data.library --root /path/to/new-lpr \
  --split-dir "$HOME/Documents/data/datasets/lpr/metadata/ccpd-split"
```
