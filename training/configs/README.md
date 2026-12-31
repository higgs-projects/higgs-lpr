# 正式训练配置

[配方](../recipes/README.md)决定每轮抽哪些牌、如何增强。这里的 TOML 决定用哪个模型、从什么权重开始、采用哪份配方、在哪个设备上训练多久。`formal` 只用于识别器。YOLO 见[定位训练](../detector/README.md#全量训练与导出)。

| 配置 | 训练起点与策略 |
| --- | --- |
| [clearlpr](clearlpr.toml) | ClearLPR，冻结主干，微调上下文和分类器 |
| [cnn_ctc](cnn_ctc.toml) | 原版 CNN + CTC，全网微调 |
| [svtr](svtr.toml) | SVTR-T，默认随机初始化，开启训练期邻字辅助监督。迁移主干时[先转换权重](../../models/reference/README.md#使用)，再加 `weights = "../pretrained/transfer/recog_svtr.pt"` |

## 读懂一份配置

以 [clearlpr.toml](clearlpr.toml) 为例。以下五项必填，三个内置配置都使用 `balanced`、MPS、15 轮和每批 32 块。

```toml
recognizer = "clearlpr"  # 识别网络
recipe = "balanced"      # 纯实拍对照改为 baseline
device = "mps"           # Linux + NVIDIA GPU 可在命令行覆盖为 cuda
epochs = 15              # 总轮数同时决定采样阶段的分界
batch = 32               # 每次更新的车牌数
```

| 可选项 | 用途 |
| --- | --- |
| `seed` | 覆盖配方种子。预览时指定相同的 `--seed` 和 `--recognition-epochs` |
| `weights` | 从指定识别权重初始化，优化器重新开始。路径和自定义配方路径均相对本 TOML 解析 |
| `color_epochs` | 选模后用[独立颜色库](../data/README.md#颜色辅助训练)补训颜色头的轮数 |
| `width` | ClearLPR 的上下文通道数，可选 128（默认）、512、1024、4096 |
| `full_network` | ClearLPR 设为 `true` 时解冻全部参数，使用原始宽度。默认冻结主干 |
| `learning_rate` | 全网微调的 AdamW 初始学习率。CNN+CTC 默认 0.0001，ClearLPR 默认 0.00003 |
| `prefer_earlier` | 两种全网微调按验证集整牌正确数选模。相同时，`true` 保留较早轮次，默认再比较底色正确数 |
| `ctc_scratch` | CNN + CTC 从随机权重训练，与 `weights` 互斥 |
| `svtr_guidance` | SVTR-T 训练期邻字辅助监督 |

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
