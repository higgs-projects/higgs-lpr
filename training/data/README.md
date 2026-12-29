# 车牌数据与划分

[datasets.toml](../datasets.toml) 默认指向 `~/Documents/data/datasets/lpr`。这里管理原图、标注与划分。[训练配方](../recipes/README.md)选择训练样本，[实验表](../../experiments/ocr/study.toml)组合对照组。

## 数据流

```text
lpr/
├── originals/    原始 ZIP、tar.gz 和配套标签
├── datasets/     各来源索引、标注、原始划分和自有数据
├── manifests/    按任务组织 train、val、test
├── benchmarks/   按来源保留评测划分和子集
└── metadata/     数据版本、排重依据和排除记录
```

## 训练、验证、测试清单

主库清单路径为 `manifests/<任务>/<划分>/labels.jsonl`，字段见 [plate/v1](FORMAT.md)。训练集用于更新权重，验证集用于选轮和比较方案，测试集用于对冻结的权重计分。

同一目录下还有两个来源入口。训练配方在 `dataset.sources` 中按名称选择来源：

| 识别清单入口 | 划分依据 | 默认用途 |
| --- | --- | --- |
| `manifests/recognition/{train,val,test}/labels.jsonl` | 主库已经隔离的三个划分，每行带来源 | CCPD2019、CCPD2020、CRPD |
| `manifests/recognition/clpr/index.jsonl` | 每行的 `role` 区分训练、留出等用途 | mixed 取可用训练裁图，留出项参与隔离 |
| `manifests/recognition/custom/` | 自采批次的 test 清单 | 只测试，按模型判断独立性 |

CLPR、custom 的入口使用相对目录链接，保留原有索引及图片位置。Mac 导入的新批次通过同一入口立即可见。迁移旧库时在共享库根目录执行以下命令一次（已有入口可跳过）：

```bash
ln -s ../../datasets/clpr manifests/recognition/clpr
ln -s ../../datasets/custom manifests/recognition/custom
```

| 任务 / 划分 | CCPD2019 | CCPD2020 | CRPD | 合计 |
| --- | ---: | ---: | ---: | ---: |
| detection/train | 141,508 | 1,992 | 22,635 | 166,135 张整车图 |
| detection/val | 15,693 | 497 | 4,918 | 21,108 张整车图 |
| detection/test | 97,222 | 4,996 | 2,470 | 104,688 张整车图 |
| recognition/train | 141,508 | 1,992 | 28,010 | 171,510 块牌 |
| recognition/val | 15,693 | 497 | 6,248 | 22,438 块牌 |
| recognition/test | 97,222 | 4,996 | 4,274 | 106,492 块牌 |

YOLO 使用 detection 整车清单。OCR 使用 recognition 单牌清单，一个 CRPD 多牌场景会产生多个识别目标。独立颜色头另有训练裁图 14,843 张、验证裁图 719 张；可选 CBLPRD 合成库有训练裁图 325,005 张、验证裁图 17,105 张。

**最终按来源测试**使用下方[五来源评测清单](#分来源评测)，另用 [custom 实拍集](#custom)中通过独立性核查的样本检验部署场景。内部 test 与来源基准分别报告。例如 CCPD2019 内部 OCR test 有 97,222 块，来源基准按六个子集共计 141,982 条。历史 custom 训练池和现有自采测试库按版本区分，已知训练重叠项只做诊断。

## 从整车图生成识别输入

默认 `--rectification scene`。识别清单通过 `scene_sha256` 和从 0 开始的 `plate_index` 找到同一划分的整车图及目标牌。读取时校验来源、号码和图像摘要，再按标注四角一步校正到[模型输入尺寸](../recognition/README.md)。独立裁图直接缩放。

`train` 和 `sample` 可用 `--rectification crop` 对照先投影到 160 × 64 再缩放的效果。内部评测沿用 `run.json` 中的设置，旧实验缺失该字段时按两步取图。两种模式都在内存中处理，无需保存 `images/rectified`。

`check --source recognition` 同时校验父图。独立 `--data` 识别库在相邻的 `detection/<split>` 查找整车清单。搬迁时保留原始压缩包、标签、独立裁图和元数据。

## 配置与校验

首次使用原始压缩包请先[建库](#从原包建库)。接入已有库时，先运行 `paths` 确认实际目录。只有公开主库时，将下方的 `check` 改为 `check --source detection`，跳过对独立颜色库的检查。

在项目根目录执行。`PLATE_ROOT` 或 `--root` 设置共享根目录，`PLATE_CONFIG` 或 `--config` 指定其他配置。独立数据集用 `--data` 指定，再用 `--train-dir`、`--val-dir`、`--test-dir` 分别覆盖路径。单独检查某项任务时，在 `paths` 或 `check` 后加 `--source`，可选 `detection`、`recognition`、`color`、`cblprd`、`clpr`、`glpd` 或 `custom`。

```bash
uv run --locked --no-group train -m training paths
uv run --locked --no-group train -m training check
uv run --locked --no-group train -m training.data.library.audit
```

主库使用 CCPD2019、CCPD2020 和 CRPD。先保护各来源的留出组，再按图片摘要和完整号码排重。多牌图中任一号码跨组冲突，整图退出低优先级组。`check` 验证图片、标注和裁图关联，`library.audit` 用来源索引核对隔离情况。精确查重无法排除相邻帧、重编码图片或上游预训练重叠。

**CCPD2019 Base** 的官方训练、验证文件名与本地原包未匹配。项目按完整号码分组，取 `SHA256("842:" + 号码)` 前八字节的大端整数模 100，低于 10 分给验证组。论文需注明这是自定义训练划分。

### CLPR 与 GLPD

| 来源 | `originals/` 下的文件 | 本机原包与用途 |
| --- | --- | --- |
| [CLPR](https://huggingface.co/datasets/richjjj/chinese_license_plate_rec/tree/eaae10b211c604230a4e7b8fb3ba6fb5aa9e629f/plate_labels) | `clpr_images.tar.gz` 和 `clpr_labels/{train,val,double_train,double_val}.txt` | 277,250 张 JPG。按标签和目录同时筛选，只取 `base`、`modelscope/train` 中的训练图 |
| [GLPD](https://github.com/ICIG2021-187/GLPD) | `GLPD_1000_31.zip` 和 `GLPD_1000_31_label.txt` | 31,000 张合成 PNG，每个省级简称 1,000 张。仅在配方的 `[synthetic]` 中启用 |

新建共享库时，放好原包及标签，按需运行前两条命令，各生成 `datasets/<来源>/{index.jsonl,dataset.json}`，已有目录会受到保护。后两条命令在临时目录重建并比对索引。

```bash
uv run --locked --no-sync -m training.data.clpr
uv run --locked --no-sync -m training.data.glpd
uv run --locked --no-sync -m training check --source clpr
uv run --locked --no-sync -m training check --source glpd
```

CLPR 的验证标签和 `modelscope/val` 目录取并集，共留出 55,803 张，其中 14,214 张在上游 `train.txt` 中。另排除 22,367 张双层合成训练图。所有识别配方都过滤与 CLPR 留出组冲突的号码和文件。入选的 JPEG 在启动时顺序读入内存，按批解码。GLPD 通过 ZIP 按需读图。两者均不增加公开评测项，CLPR 的拍摄来源和使用范围仍需核实。

`datasets/clpr/subsets/non_wan/` 只保留旧裁图供复核，训练统一从原包读取。`datasets/crpd/crops/{val,test}` 中的裁图只用于查重。

### custom

`custom` 只做测试，不参与训练、验证、选轮或调参。旧实验用过其中一些图，因此独立性要按实际 ONNX 文件逐个检查。

| 相对 `datasets/custom/` 的路径 | 用途 |
| --- | --- |
| `test/` | 单牌裁图，例如 `京A12345_01.jpg`。有 `labels.jsonl` 时只读清单 |
| `batches/<ID>/{macos,mobile,raspberrypi}/test/` | Mac [复核导入](../../docs/collection.md)的整车图及四角 |
| `<来源>/test/labels.jsonl` | 人工标注的整车或裁图，格式见 [plate/v1](FORMAT.md) |
| `metadata/history/<模型摘要>.json` | [按模型核查](custom_history.py)的记录，保留证据摘要和命中的图片、号码摘要 |

先查数据，再查模型。第一条只统计图片和时段，未指定模型的有牌图默认待核实。第二条按 ONNX 文件内容查历史，不加载模型或启动训练。

```bash
uv run --locked -m training check --source custom
uv run --locked -m training.data.custom_history --model models/reference/SunlifeV/recog_clearlpr.onnx
```

| `ocr_roles` | 判断条件 | 评测方式 |
| --- | --- | --- |
| `test` | 训练、验证和调参记录齐全，均未命中 | 默认独立评测 |
| `diagnostic` | 发现同图、同父图、同号关联或人工隔离 | `--diagnostic` |
| `unverified` | 没有已知命中，但历史不全或测试名单变了 | `--diagnostic` |
| `negative` | 无牌 | 不计 OCR |

`history.matches` 分列训练、验证（含开发组）和调参命中的图片数，各列可重叠。一图多牌只要一块命中，整图和关联同号图一起隔离。历史 `overlap.study` 只说明当时对照的实验。新增图片或修改号码后重新核查。单改时段不改变独立性。

**登记完整历史**

以下变量指模型和该模型实际使用的 JSONL 清单。训练和验证清单要包括上游预训练、微调及补充来源，多份清单重复传同一参数。调参包括据此改过模型或筛选方案的样本。只有能确认没有额外调参数据时才用 `--no-tuning` 代替 `--tuning "$TUNE"`。上游来源未知时保留待核实，不能用当前配方推断旧模型的经历。

```bash
uv run --locked -m training.data.custom_history --model "$MODEL" \
  --train "$TRAIN" --val "$VAL" --tuning "$TUNE"
```

工具检查清单划分和内容，清单是否覆盖所有阶段需要由实验记录证明。只传 `--model` 就是只读查询。`--root` 可指定共享库根目录。

### 自采数据的昼夜验收

新批次把 `time_of_day` 写在 `plates` 同级。旧图通过 `scene/test/time_of_day.jsonl` 按图片 SHA-256 关联，保留原始号码和四角。日间填 `day`，夜间填 `night`，无法确定填 `unknown`。仅有车灯、地沟补光或画面偏暗时保留未知。已知时段冲突会停止评测。

恢复批次有 5,143 张有牌图，其中白天 166 张，夜晚 0 张，未知 4,977 张。另有 46 张无牌图。只有独立测试中时段明确的车牌才分别检验白天 99.5%、夜晚 98.5%。未知仍计入总体整牌识别率。见[验收命令](../../experiments/README.md#怎样确认达到目标)。

### 评测隔离

所有识别配方先保护五个官方来源的留出组、CLPR 留出组、CRPD 复核裁图、本地验证与测试组及颜色验证组，再筛选训练来源。即使某来源不参加训练，也使用其已登记的评测清单。主清单自身跨组重复会报错。补充来源还避开主库所有划分和此前已选样本。

按完整号码、号码摘要、文件及父图摘要匹配。多牌图有任一成员命中留出组时，主训练池整张父图退出。颜色补训过滤已知的评测冲突。无号码关联的图片只能按文件排重，重编码图片、近似帧和上游预训练重叠无法靠此规则完全排除。

`metadata/local.json` 登记本地来源版本，公开库的 `metadata/release.json` 独立保存。历史实验按冻结的清单、采样顺序和缓存复现，隔离口径以各自的实验记录为准。

### 省份分布

主训练组有 128,205 个不同号码，皖牌占裁图的 81.20%。建议用 [`--recipe mixed`](../recipes/README.md) 扩充独立号码，限制单省每轮最多占 30%。用 `--recipe mixed_glpd` 比较同等训练步数下加入合成图的影响。验证和测试划分保持固定。

需要缩小数据量时可单独用 `--recognition-prefix-cap 5000 --seed 3912` 按首字无放回抽样，保留 31,077 张。比较时同时报告训练步数与各省份表现。

### 颜色辅助训练

主训练组中 28,010 块牌有底色标注，含蓝 23,088、黄 4,524、白 398。主验证组有颜色标注的 6,248 块也只覆盖这三类。其余样本仍参与读号训练。

四种识别器均可追加 `--color`，冻结读号参数并在所选训练设备上[微调五色分类层](../recognition/color.py)。默认 15 轮，按颜色验证集宏平均召回率选轮，包含第 0 轮。独立库覆盖黑、蓝、绿、白、黄，其中 7,593 张缺少号码关联，无法完全验证号码级隔离。补训效果需另用独立五色测试集确认。

### 可选的 CBLPRD-330k 识别训练补充

单独使用 `--cblprd` 时从合成训练组按类别抽样，每类默认最多 200 张。使用 `--recipe synthetic` 或 `--recipe hard_examples` 时改由方案指定总配额和分配规则。合成数据与道路数据应分开评测。

## 分来源评测

```bash
uv run --locked --no-group train -m training.benchmark crpd --models training/output/exp01/models
uv run --locked --no-group train -m training.benchmark crpd --by-province --models training/output/exp01/models
uv run --locked --no-group train -m training.benchmark all --models training/output/exp01/models \
  --workers 4 --output training/output/exp01/benchmarks
```

[评测器](../benchmark.py)按来源清单计数，保留跨子集重复项。下面是本地构建的 lpr/v2 评测范围，实际数量以共享库中的 `metadata/release.json` 为准。命令中可替换来源名，省略 `--models` 时使用[公共模型](../../models/README.md)，可用 `--recognizer cnn_ctc` 覆盖默认选择。

`all` 逐一评测五个来源，`--output` 为每个来源保存一份 JSON。文件名的 `.annotated` 或 `.raw` 标明[版式口径](../../docs/research.md#评测协议)。评测使用 ONNX Runtime 在 CPU 上运行，跳过检测器、格式修正或模型融合。使用 `--limit` 时只检查前若干张，结果文件名带 `.limited`。

`--by-province` 另存带 `.province` 的报告，列出各省样本量、首字准确率、整牌全对率、两种省份宏平均和首字混淆矩阵。能确定省份的无效四角和解码失败计入该省分母。缺号及特殊首字仅计入总体分母。

| 来源 | 评测划分 | 图像条目 | 不同文件内容 |
| --- | --- | ---: | ---: |
| [ccpd2019](https://github.com/detectRecog/CCPD/tree/02aaea15137c4d2fe662e57d257c6822356e9304/split) | test 六个子集 | 141,982 | 100,579 |
| [ccpd2020](https://github.com/detectRecog/CCPD) | green/test | 5,006 | 5,006 |
| [crpd](https://github.com/yxgong0/CRPD) | single、double、multi 的 test | 2,507 | 2,507 |
| [clpd](https://github.com/wangpengnorman/CLPD_dataset) | 项目整库留出 | 1,200 | 1,180 |
| [cblprd](https://github.com/SunlifeV/CBLPRD-330k) | 合成 val | 17,105 | 17,105 |

`exact_per_plate` 按车牌标注逐块计分。实拍图按标注四角裁正，合成图直接读取。与论文对比时核对训练来源、跨子集重复和[计分分母](../../docs/research.md#指标与分母)。[推理回放](../../experiments/inference/README.md)另行抽样。

历史统一 99.5% 对照字段中，`required_995` 是所需正确数，`additional_exact` 是还需读对的块数，`gap_pp` 是目标减实测的百分点差。见[昼夜研究目标的判定方法](../../docs/research.md#判断是否达标)。

错误按互斥类别统计。先记录缺号、解码失败与无效四角。参与推理的标注若含字表外字符，计入 `outside_vocabulary`。其余错误按长度不符、仅首字符错误、仅其他一位错误、同长度多位错误分别计入 `wrong_length`、`wrong_prefix`、`wrong_single`、`wrong_multiple`。没有出现的错误项按零处理。

## 复现 ocr-05 实验

**三模型实验 ocr-05** 使用冻结样本池。CNN+CTC、SpatialAttention 和 SVTR-T 的 B–F 组共用 324,216 块训练牌，其中 CLPR 143,489、CCPD2019 141,109、CRPD 24,447、历史 custom 13,186、CCPD2020 1,985。每轮抽取 262,144 个样本，用上表 22,438 块验证牌选轮。GLPD 和 CBLPRD 合成图在这次实验中的训练配额为零。复现时使用该次运行的 `plan.json` 和 `orders.json`。

## 从原包建库

已有 `metadata/release.json` 时，先[核对数据路径](#配置与校验)，无需重建。新库按以下顺序准备。

先在当前终端指定一个新目录。若在 Linux 上使用 `experiments/linux/env.sh`，先加载脚本，再设置 `PLATE_ROOT`，避免脚本将目录改回默认值。

```bash
export PLATE_ROOT="$HOME/Documents/data/datasets/lpr-new"  # 换成实际新目录
mkdir -p "$PLATE_ROOT/originals/ccpd-split"
```

1. 从[来源表](#分来源评测)对应的项目取得原包，保留 ZIP 内部结构，放在 `$PLATE_ROOT/originals/` 下。文件名须与[建库器](library/__init__.py)一致。
2. 从 [CCPD 固定版本的 split 目录](https://github.com/detectRecog/CCPD/tree/02aaea15137c4d2fe662e57d257c6822356e9304/split) 取得 `train.txt`、`val.txt`、`test.txt`，放到 `$PLATE_ROOT/originals/ccpd-split/`。保留原始字节，[索引器](library/catalog.py)会校验摘要。
3. 在项目根目录执行下方命令。建库器会拒绝覆盖已有的 `datasets/`、`benchmarks/`、`metadata/` 或 `manifests/`。CLPR、GLPD 等补充源在主库建好后再接入。

```text
originals/
├── CCPD_2019.zip
├── CCPD2020.zip
├── CRPD_all.zip
├── CLPD.zip
├── CBLPRD-330k_v1.zip
└── ccpd-split/
    ├── train.txt
    ├── val.txt
    └── test.txt
```

```bash
uv run --locked --no-group train -m training.data.library --split-dir "$PLATE_ROOT/originals/ccpd-split"
uv run --locked --no-group train -m training.data.library.audit
uv run --locked --no-group train -m training sample --recipe baseline
```

成功后查看 `metadata/release.json` 和审计输出，确认 `training_overlap` 的两项计数均为 0。保持同一个 `PLATE_ROOT`，继续做[第一个对照实验](../../experiments/README.md#第一个对照实验)。主库不生成独立五色库、custom 或 CBLPRD 补训裁图副本。完整的 `training check` 会校验已配置的颜色库，仅有主库时使用上述审计。
