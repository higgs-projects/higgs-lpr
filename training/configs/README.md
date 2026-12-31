# 正式训练配置

[配方](../recipes/README.md)决定每轮抽哪些牌、如何增强。这里的 TOML 决定用哪个模型、从什么权重开始、采用哪份配方、在哪个设备上训练多久。`formal` 只用于识别器。YOLO 见[定位训练](../detector/README.md#全量训练与导出)。

| 配置 | 训练起点与策略 |
| --- | --- |
| [clearlpr](clearlpr.toml) | 原版 ClearLPR 全网微调 15 轮，启用训练期辅助 CTC，再单训新增的五色头 15 轮 |
| [cnn_ctc](cnn_ctc.toml) | 原版权重起步，逐轮打乱实拍清单。先单训读号 100 轮，再用独立五色库单训颜色 120 轮，每批 256 块。[分阶段命令](../recognition/cnn_ctc/README.md#训练与选模) |
| [svtr](svtr.toml) | [先转换 PaddleOCR 中文主干](../../models/reference/README.md#使用)，车牌 CTC 微调 15 轮，再单训新增的五色头 15 轮 |

三份配置均启用[颜色阶段](../color/README.md)。`--plan` 中 `color_data_present` 仅检查两份清单是否存在。正式运行还会检查隔离后的五色覆盖。原作者发布的预训练参数、项目微调设置和新增颜色头分别记录在各模型说明中。

## 读懂一份配置

以 [clearlpr.toml](clearlpr.toml) 为例。前五项必填。ClearLPR 和 SVTR-T 使用 `balanced`，CNN+CTC 使用 `baseline` 的实拍来源。

```toml
recognizer = "clearlpr"  # 识别网络
recipe = "balanced"      # 纯实拍对照改为 baseline
device = "mps"           # Linux + NVIDIA GPU 可在命令行覆盖为 cuda
epochs = 15              # 总轮数同时决定采样阶段的分界
batch = 32               # 每次更新的车牌数
full_network = true
clearlpr_aux_ctc = true
color_epochs = 15        # 最佳字符权重冻结后单训颜色
```

| 可选项 | 用途 |
| --- | --- |
| `seed` | 覆盖配方种子。预览时指定相同的 `--seed` 和 `--recognition-epochs` |
| `weights` | 从指定识别权重初始化，优化器重新开始。路径和自定义配方路径均相对本 TOML 解析 |
| `color_epochs` | [独立颜色训练](../color/README.md)轮数。省略时只做字符实验，无法通过五色发布验收 |
| `width` | ClearLPR 的上下文通道数，可选 128（默认）、512、1024、4096 |
| `full_network` | ClearLPR 设为 `true` 时解冻全部字符参数，使用原始宽度。默认冻结主干 |
| `learning_rate` | 全网微调的 AdamW 初始学习率。CNN+CTC 默认 0.0001，ClearLPR 默认 0.00003 |
| `prefer_earlier` | 兼容已有配置。字符选模统一按整牌正确数，同分保留较早轮次 |
| `ctc_scratch` | CNN + CTC 从随机权重训练，与 `weights` 互斥 |
| `ctc_upstream` | CNN+CTC 按上游方法分阶段训练。每轮完整遍历一次，字符阶段使用 Adam，默认学习率 0.001。配置 `color_epochs` 才执行独立颜色阶段 |
| `clearlpr_aux_ctc` | 使用原作者的训练期辅助 CTC 权重，要求 `full_network = true` 和原版 ClearLPR 训练检查点 |
| `svtr_upstream` | 迁移后使用中文 SVTR-Tiny 的 AdamW 设置、预热和余弦衰减，要求 `weights` |
| `svtr_guidance` | 实验用邻字辅助监督，与 `svtr_upstream` 互斥 |

## 复用已有配方

已有 `profile.toml` 和 `recipe.toml` 时，将两个文件放在同一目录，直接用 `--profile 路径/profile.toml`。只想沿用采样和增强时，在自己的模型配置中设置 `recipe = "recipe.toml"`，其余训练参数沿用自己的配置。详见[导出一组配置](../../experiments/ocr/README.md#导出一组配置)。

## 预览训练计划

在仓库根目录运行。`--profile` 接受配置名或 TOML 文件路径，`--run` 指定新任务名。`--plan` 只解析参数。下面第二条示范在 Linux 上覆盖设备。

```bash
uv run --locked -m training formal --profile clearlpr --run clearlpr-final-01 --score-set reviewed --plan
CUDA_VISIBLE_DEVICES=0 uv run --locked -m training formal --profile clearlpr --run clearlpr-final-01 --device cuda --score-set reviewed --plan
```

训练与验收沿用 [datasets.toml](../datasets.toml)，也可用 `--config` 或 `--root` 覆盖。先运行 `uv run --locked -m training.evaluation --recognizer clearlpr` 检查[计分上限](../../docs/evaluation.md#评测协议)。

## 启动正式训练

默认 `--score-set official` 要求每个完整来源都达到 99.5%。当前 CRPD 的 34 条未决标注使上限只有 99.221%，正式训练会在预检时退出。普通 `train` 不受影响。只有预先约定采用复核子集时，才在 `formal` 和每次 `accept` 都使用 `--score-set reviewed`。报告同时保留完整集成绩。

```bash
uv run --locked -m training formal --profile clearlpr --run clearlpr-final-01 --score-set reviewed
```

Linux 沿用上面的 CUDA 命令并移除 `--plan`。[执行器](../formal.py)检查数据后依次训练、导出、跑内部和四来源评测、生成验收报告。已有同名目录会拒绝覆盖。`training/output/<run>/` 保存 `formal.toml`、`recipe.toml`、`run.json` 和[训练产物](../README.md#产物与监控)。评测中断可用 [accept --measure](../../models/README.md#发布模型) 补齐。发布需要人工确认。
