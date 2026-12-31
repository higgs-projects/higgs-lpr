# 第一阶段 · 车牌识别训练增强

目标是找出哪些训练变化能改善真实车牌的整牌和省份识别，同时保护原本能读对的车牌。[配置](study.toml)固定随机种子 3912、每组 15 轮、每轮 262,144 次抽样、每批 128 张。每组从相应的[原始权重](../../models/reference/README.md)独立开始，CNN+CTC 和 ClearLPR 交替执行。

## 实验分组

| 组别 | 相对对照的变化 | 对照 |
|---|---|---|
| A | 实拍数据微调，无图像增强 | 原版 |
| B | 实拍与合成各占一半，分阶段加权，关闭省份拼接 | A |
| C | B 加省份与底色联合采样 | B |
| D | B 加颜色增益、灰度或明暗反相 | B |
| E | B 加连续平移与四角透视扰动 | B |
| F | B 加模糊、压缩、曝光、噪声和锐化 | B |
| G | B 同时启用 C、D、E、F | B |

每组均另与原版逐牌对照。B 与 A 反映换用混合采样方案的整体效果，包含实拍抽取次数和权重分布的变化。G 用来观察联合收益，无法单独归因到某个操作。

- [采样](../../training/sampling/sampler.py)沿用实拍训练池 CCPD2019、CCPD2020、CRPD，合成池仅使用 CBLPRD train。A 遍历实拍后补足，B–G 从完整候选池加权有放回抽取，各取 131,072 次。C、G 的每个池内再乘以该省份和底色组合频次的 −0.35 次幂。底色缺失单列。B、D、E、F 抽样顺序一致，C、G 也一致。
- [训练增强](../../training/recognition/augmentation.py)只处理训练批次。D 以 45% 概率等概率选择三种颜色变换中的一种，只监督号码。E 以 50% 概率对已矫正输入平移最多 1.5 像素，并对每角扰动最多 1 像素。F 分别以 20%、15%、15% 概率触发模糊或压缩、光照、噪声或锐化。
- [全网络微调](../../training/recognition/train.py)使用 AdamW 和余弦衰减。CNN+CTC 初始学习率 0.0001，沿用项目扩充字表。ClearLPR 初始学习率 0.00003，解冻主干。新运行的消融只训练字符。需要验证底色时按[颜色阶段](../../training/color/README.md)单独训练。按混合验证集整牌正确数选模，同分保留较早轮次。训练和选模均排除 custom。

## 导出一组配置

[study.toml](study.toml) 定义组合和对照组，[study.py](study.py) 展开配置并调度任务，[compare.py](compare.py) 汇总分数。训练、采样、增强和评测都由 [training](../../training/README.md) 执行。

在仓库根目录运行。下面以 ClearLPR 的 G 组演示，组名可换成 A–G，模型可换成 `cnn_ctc`。这两条命令只列出任务和生成配置。

```bash
uv run --locked -m experiments.ocr.study list
uv run --locked -m experiments.ocr.study export clearlpr G --dest training/output/configs/clearlpr-G
```

得到两个文件，可一起复制到任意目录。保留两者的相对位置。

| 文件 | 内容 |
| --- | --- |
| `recipe.toml` | 数据来源、采样、随机种子和各项增强，已展开全部选项 |
| `profile.toml` | 模型、设备、轮数、批量、学习率、解冻和选模方式，引用同目录的配方 |

### 复用到正式训练

已有实验结果时，直接使用队列保存的 `configs/<模型>-<组>/profile.toml`。这样即使之后修改了实验定义，仍能用当时的配置。以下示例使用上面导出的配置。两种平台任选一种，先用 `--plan` 查看参数，决定正式训练后再去掉 `--plan`。

**macOS（MPS）**

```bash
uv run --locked -m training formal --profile training/output/configs/clearlpr-G/profile.toml \
  --run clearlpr-final --device mps --plan
```

**Linux + NVIDIA GPU（CUDA）**

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked -m training formal \
  --profile training/output/configs/clearlpr-G/profile.toml --run clearlpr-final --device cuda --plan
```

先检查[评测集计分上限](../../training/configs/README.md#启动正式训练)。默认按官方完整集验收，若上限低于门槛，正式训练会在预检时停止。只有预先确定使用复核子集时才加 `--score-set reviewed`。

正式训练从配置指定的初始权重重新开始。需要沿用实验权重时，单独设置 [weights](../../training/configs/README.md)。[正式验收](../../models/README.md#发布模型)仍需通过评测并人工确认。

## Linux + NVIDIA GPU 批量实验

准备[运行环境](../../training/linux/README.md)和数据。未配置自采测试集时，在创建快照前从 [study.toml](study.toml) 的 `partitions` 中移除 `custom`。下面使用用户级 systemd，按顺序执行全部 14 组，每组完成训练和评测后再开始下一组。将 `PLATE_ROOT` 改为实际数据目录，最后的 `0` 表示 `nvidia-smi` 中空闲的显卡编号。

```bash
export PLATE_ROOT="$HOME/datasets/lpr"
D=training/output/augment-02
bash experiments/ocr/stage
bash "$D/source/experiments/ocr/launch" 0
cat "$D/status"
tail -f "$D/queue.log"
```

`stage` 只执行一次，已有同名目录会停止。快照保留代码和初始权重。每组的日志在 `$D/<模型>-<组>.log`，配置在 `$D/configs/<模型>-<组>/`。任务目录保存 `recipe.toml`、`run.json`、`sampling/`、`recognition/` 和 `models/`。

中断后重新设置 `PLATE_ROOT` 和 `D`，仅重跑快照里的 `launch`。队列跳过已完成步骤，核对代码、权重、数据和采样顺序后从最近的 `last.pt` 继续。尚未保存断点时从第一轮重跑。队列只导出候选，不会发布。

### 跨组复用裁图

默认使用[进程内缓存和异步预取](../../training/README.md#裁图缓存和预取)。要在同一轮队列中跨组复用，用下面的命令替换上面的 `launch`。先用 `free -h` 和 `df -h /dev/shm` 确认内存充足。

```bash
HIGGS_CROP_CACHE_MIB=16384 HIGGS_CROP_WARMUP=1 bash "$D/source/experiments/ocr/launch" 0
```

这里每种输入尺寸最多占 16 GiB，训练和验证分开存放。两种尺寸同时保留时需合计预算。预热会提前解码尚未缓存的样本。日志中 `queue cache train ready` 表示启动时已缓存的数量，`warmup` 显示预热进度。

队列为本次启动创建独立的共享内存目录，样本顺序或裁剪参数变化时重新生成。分配后无法留出 4 GiB 余量时回退到进程内缓存。队列正常退出时清理共享文件，断点续训可重新生成。比较总耗时时应计入预热和验证时间。

## 阅读结果

[配对评测](../../training/evaluation/paired.py)按标注四角直接矫正到模型尺寸，关闭补读、反相、平滑与号码纠错，不计 YOLO 定位。原版 CNN+CTC 的双行牌依原接口拼接，另报同裁图原始分数。没有有效四角或号码的官方记录保留在分母。按各来源的评测条目计数，跨场景重复保留。

| 分区 | 口径 |
|---|---|
| CCPD2019 | 官方 test 的 fn、challenge、blur、rotate、tilt、db。Weather 单列，可能参与训练的 Base 不计入测试 |
| CCPD2020 | green 测试 |
| CRPD | single、double、multi 按车牌计数 |
| CBLPRD | 合成验证，按车牌类型拆分 |
| custom | 仅自采诊断，不作为独立达标证据 |

每完成一个分区，更新 `training/output/augment-02/metrics.csv` 和 `confusion.csv`。先筛选模型和数据集，查看汇总、场景、省份、底色及其交叉分组。纠正和误伤均相对原版。颜色分组统计该底色上的号码表现，颜色分类只统计已标注底色的样本，原版 ClearLPR 无颜色输出。首字混淆表的 ref 和 new 分别代表原版与本组。昼夜未知单列，白天 99.5%、夜晚 98.5% 分开核对，单次种子结果仅用来筛选方向。
