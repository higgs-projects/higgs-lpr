# 下载与生成车牌数据集

第一次建库按下方顺序操作。已有 `metadata/release.json` 时直接[校验已有库](#配置与校验)。以下命令在仓库根目录执行，数据放在仓库外。

## 下载原始数据

[建库工具](library/__main__.py)一次读取四个 ZIP。下载入口、版本和包内布局如下。外层文件名须与[源码清单](library/__init__.py)一致。

| 上游项目 | 本地文件名 | ZIP 内路径示例 | 用途 |
| --- | --- | --- | --- |
| [CCPD 2019](https://github.com/detectRecog/CCPD) | `CCPD_2019.zip` | `CCPD2019/ccpd_base/*.jpg` | 实拍整车，定位与识别 |
| [CCPD 2020](https://github.com/detectRecog/CCPD) | `CCPD2020.zip` | `CCPD2020/ccpd_green/train/*.jpg` | 新能源整车，定位与识别 |
| [CRPD-all](https://github.com/yxgong0/CRPD) | `CRPD_all.zip` | `CRPD_single/train/images/` 和对应的 `labels/` | 实拍整车，含双牌和多牌 |
| [CBLPRD-330k v1](https://github.com/SunlifeV/CBLPRD-330k) | `CBLPRD-330k_v1.zip` | 根目录 `train.txt`、`val.txt` 及清单引用的图片 | 合成裁图，只用于识别 |

从各项目 README 的下载区获取数据，遵守各自使用条件。CCPD2019 若下载到 `.tar.xz`，先解包，再把包含 `ccpd_base/` 等子目录的 `CCPD2019/` 目录打成 ZIP。单改扩展名无效。CRPD 的 `CRPD_single/`、`CRPD_double/`、`CRPD_multi/` 应在 ZIP 根目录。不要多套一层目录或重命名图片。

如果要重新打包 CCPD2019，先按下一节第 1 步设置好数据目录。确认当前目录下有 `CCPD2019/ccpd_base/`，且目标 ZIP 尚不存在，再运行 `zip -0 -r "$PLATE_ROOT/originals/CCPD_2019.zip" CCPD2019`。

## 从原包建库

**1. 指定空库目录。** Mac 默认路径见 [datasets.toml](../datasets.toml)。Linux 可先加载[服务器环境](../linux/README.md#服务器环境)，沿用其 `PLATE_ROOT`。把表中四个 ZIP 放到下方创建的 `originals/`。

```bash
export PLATE_ROOT="${PLATE_ROOT:-$HOME/Documents/data/datasets/lpr}"
mkdir -p "$PLATE_ROOT/originals/ccpd-split"
uv run --locked --no-group train -m training paths
```

**2. 取得 CCPD2019 划分清单。** 使用[固定版本](https://github.com/detectRecog/CCPD/tree/02aaea15137c4d2fe662e57d257c6822356e9304/split)的三个原始文件。[索引器](library/catalog.py)会校验 SHA-256，请保留原始换行。

```bash
rev=02aaea15137c4d2fe662e57d257c6822356e9304
for split in train val test; do
  curl -fL "https://raw.githubusercontent.com/detectRecog/CCPD/$rev/split/$split.txt" \
    -o "$PLATE_ROOT/originals/ccpd-split/$split.txt" || break
done
```

**3. 生成清单并审计。** 建库拒绝覆盖已有的 `datasets/`、`manifests/`、`benchmarks/` 或 `metadata/`。首次扫描需读取四个原包，完成后检查 `training_overlap` 下两项计数均为零。

```bash
uv run --locked --no-group train -m training.data.library --split-dir "$PLATE_ROOT/originals/ccpd-split"
uv run --locked --no-group train -m training.data.library.audit
```

```text
$PLATE_ROOT/
├── originals/                 四个 ZIP 和 ccpd-split/{train,val,test}.txt
├── datasets/<来源>/           index.jsonl、来源划分、可选图片
├── datasets/cblprd/train/     合成训练牌 labels.jsonl、可选 images/
├── datasets/cblprd/val/       合成验证牌 labels.jsonl、可选 images/
├── manifests/detection/       一张整车图一条记录
├── manifests/recognition/     一块牌一条引用
├── benchmarks/                四个来源各自的评测协议
└── metadata/release.json      数据版本、摘要和各组数量
```

**4. 按需解压。** 默认只建索引。Mac 可保留 ZIP，服务器有足够空间时可另执行以下命令。读取优先用 `datasets/` 的本地图片，缺失才查 ZIP。文件摘要不符会报错。

```bash
uv run --locked --no-group train -m training.data.unpack --all-sources
```

## 配置与校验

在新终端重新设置 `PLATE_ROOT`。`--root` 可单次覆盖根目录，`PLATE_CONFIG` 或 `--config` 指定另一份配置。独立清单用 `--data` 指定，`--train-dir`、`--val-dir`、`--test-dir` 可覆盖对应目录。

```bash
uv run --locked --no-group train -m training paths
uv run --locked --no-group train -m training.data.library.audit
uv run --locked --no-group train -m training check --source detection
```

`library.audit` 核查划分与隔离，`check` 还会读图。新建公开库没有独立颜色库时使用上面的 `detection` 检查。默认配置下，完整 `check` 和 `check --source recognition` 还会检查 `manifests/color`，只有实际准备了该库才使用。`--source cblprd` 和 `--source custom` 可分别检查补充来源。

从训练机同步到 Mac 时，保留相同原包、清单、来源索引、元数据和评测协议。可跳过公开库的解压图片，仍需同步自采原图。CBLPRD 的两个 `labels.jsonl` 都要保留。

## 训练、验证、测试清单

`train` 更新权重，`val` 选轮和比较配置，`test` 给冻结后的方案打分。下表是本项目当前 `lpr/v2` 的内部划分，实际数量以自己库的 `metadata/release.json` 为准。

| 任务 / 划分 | CCPD2019 | CCPD2020 | CRPD | 合计 |
| --- | ---: | ---: | ---: | ---: |
| detection/train | 141,508 | 1,978 | 22,635 | 166,121 张整车图 |
| detection/val | 15,693 | 493 | 4,915 | 21,101 张整车图 |
| detection/test | 97,222 | 4,996 | 2,470 | 104,688 张整车图 |
| recognition/train | 141,508 | 1,978 | 28,010 | 171,496 块牌 |
| recognition/val | 15,693 | 493 | 6,244 | 22,430 块牌 |
| recognition/test | 97,222 | 4,996 | 4,274 | 106,492 块牌 |

`manifests/<任务>/<划分>/labels.jsonl` 的[格式与示例](FORMAT.md)解释了整车图和车牌引用的关系。CRPD 一张图可以有多块牌。CBLPRD 另有 325,005 张训练裁图和 17,105 张合成验证裁图。合成验证只做分来源评测。内部 test 与[官方来源测试](../../docs/evaluation.md#分来源评测)分开计分。

CCPD2019 Base 的文件名未匹配官方 train、val 的记录时，[划分器](library/mixed.py)按完整号码分组。取 `SHA256("842:" + 号码)` 前八字节大端整数模 100，小于 10 分给 val，其余给 train。论文应注明此处使用自定义划分。

### 评测隔离

[采样器](../sampling/sampler.py)先读取识别验证、测试清单及对应整车标注，再按 [公开评测协议](library/audit.py)保护完整留出集。未进入混合清单的样本仍受保护。号码修正后，原号码和修正号码均不得进入训练。CBLPRD 验证集、独立颜色验证集和自采测试也参与排重。

隔离依据为完整号码、号码摘要、文件与父图摘要。多牌图任一成员冲突，整张父图退出训练。精确匹配无法排除近似帧、重新编码图片或上游预训练重叠。运行记录见 `run.json` 的 `sampling.isolation`。

## 从整车图生成识别输入

CCPD 和 CRPD 共用整车原图。识别清单用父图摘要和牌序定位到 `plates[]`，无需另存车牌图片。默认 `--rectification scene` 按四角直接校正到[模型输入尺寸](../recognition/README.md)。`--rectification crop` 先投影到 160 × 64，再缩放。两种方式都在内存中完成，独立裁图直接缩放。内部评测沿用训练时的设置。

### 颜色辅助训练

底色已标注的 CRPD、CBLPRD 样本参与颜色监督，其余只监督号码。仅另有独立颜色库时才用 `--color` 补训[五色分类层](../recognition/color.py)。

## custom

自采数据只用于测试，不参与训练、验证、选轮或调参。默认入口是 `manifests/recognition/custom`。使用 `datasets/custom` 存储时，在入口不存在的情况下创建相对链接。

```bash
mkdir -p "$PLATE_ROOT/datasets/custom"
entry="$PLATE_ROOT/manifests/recognition/custom"
if [ ! -e "$entry" ] && [ ! -L "$entry" ]; then
  ln -s ../../datasets/custom "$entry"
fi
```

| 相对 `datasets/custom/` 的路径 | 用途 |
| --- | --- |
| `test/` | 单牌裁图，例如 `京A12345_01.jpg`。有 `labels.jsonl` 时只读清单 |
| `batches/<ID>/{macos,mobile,raspberrypi}/test/` | Mac [复核导入](../../docs/collection.md)的整车图及四角 |
| `<来源>/test/labels.jsonl` | 人工标注的整车或裁图，格式见 [plate/v1](FORMAT.md) |
| `metadata/history/<模型摘要>.json` | [按模型核查](custom_history.py)的记录，保留证据摘要和命中的图片、号码摘要 |

先查数据，再查模型。第一条只统计图片和时段，未指定模型的有牌图默认待核实。第二条按 ONNX 文件内容查历史，不加载模型或启动训练。

```bash
uv run --locked -m training check --source custom
uv run --locked -m training.data.custom_history --model models/reference/SunlifeV/recog_clearlpr_ref.onnx
```

| `ocr_roles` | 判断条件 | 评测方式 |
| --- | --- | --- |
| `test` | 训练、验证和调参记录齐全，均未命中 | 默认独立评测 |
| `diagnostic` | 发现同图、同父图、同号关联或人工隔离 | `--diagnostic` |
| `unverified` | 没有已知命中，但历史不全或测试名单变了 | `--diagnostic` |
| `negative` | 无牌 | 不计 OCR |

`history.matches` 分列训练、验证（含开发组）和调参命中的图片数，各列可重叠。一图多牌只要一块命中，整图和关联同号图一起隔离。`overlap.study` 的重叠记录只适用于指定的运行。新增图片或修改号码后重新核查。单改时段不改变独立性。

**登记完整历史**

以下变量指模型和该模型实际使用的 JSONL 清单。训练和验证清单要包括上游预训练、微调及补充来源，多份清单重复传同一参数。调参包括据此改过模型或筛选方案的样本。只有能确认没有额外调参数据时才用 `--no-tuning` 代替 `--tuning "$TUNE"`。上游来源未知时保留待核实，不能用当前配方推断旧模型的经历。

```bash
uv run --locked -m training.data.custom_history --model "$MODEL" \
  --train "$TRAIN" --val "$VAL" --tuning "$TUNE"
```

工具检查清单划分和内容，清单是否覆盖所有阶段需要由训练和调参记录证明。只传 `--model` 就是只读查询。`--root` 可指定共享库根目录。

### 自采数据的昼夜验收

新批次把 `time_of_day` 写在 `plates` 同级。旧图通过 `scene/test/time_of_day.jsonl` 按图片 SHA-256 关联，保留原始号码和四角。日间填 `day`，夜间填 `night`，无法确定填 `unknown`。仅有车灯、地沟补光或画面偏暗时保留未知。已知时段冲突会停止评测。

`training check` 按有牌图片统计时段，`training.benchmark` 按车牌统计。未知时段计入总体整牌识别率，昼夜分别统计。没有样本时不计算该时段准确率。见[昼夜验收](../../docs/evaluation.md#判断是否达标)。

## 读取和修改标注

**首次改标前先保存原始索引。** 新建库的[官方评测](library/__init__.py)直接读取 `index.jsonl`。若实拍来源还没有 `official.jsonl`，先在未修改的库上完成下方预演和发布，确认三个实拍来源均生成了 `official.jsonl` 再编辑。提前改写会导致原始摘要校验失败。

实拍库只改 `datasets/<来源>/index.jsonl` 中对应记录的 `plates[]`。保留原顺序、成员名、图像摘要和来源划分。三库的 `official.jsonl` 固定官方原标注，CBLPRD 使用未改动的原索引。`custom` 只改其自有测试标注。不要直接改两份任务清单。

每次改标后，在无活动训练时执行以下步骤。先预演，核对无误后再发布。备份目录必须位于活动库外、同一文件系统且尚不存在。已隔离的记录不会自动恢复。

```bash
uv run --locked --no-group train -m training.data.normalize
```

```bash
uv run --locked --no-group train -m training.data.normalize --backup "$PLATE_ROOT-retired/publish-$(date +%Y%m%d-%H%M%S)"
uv run --locked --no-group train -m training.data.library.audit
```

发布会更新任务清单和版本摘要，先保留 test，再保留 val，最后处理 train。按整张图隔离冲突，详情见 `metadata/correction_exclusions.jsonl`。官方评测始终使用 `benchmarks/` 固定的原始索引。

下一步看[采样配方](../recipes/README.md)或[训练指南](../README.md)。
