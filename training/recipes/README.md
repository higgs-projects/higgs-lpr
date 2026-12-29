# 识别训练配方

[任务清单](../data/README.md)固定训练、验证和测试划分。基础配方决定训练来源和每轮采样量，[消融配方](ablation/README.md)改变采样或增强，[实验表](../../experiments/ocr/study.toml)安排对照组。

## 配方关系图

根目录的 9 份基础配方各自完整。图中方框按用途归类，实线箭头表示 TOML 的 `include`（从组合指向被引用的配方），虚线表示实验选择。主库指 CCPD2019、CCPD2020 和 CRPD。节点中的配方名对应同名 `.toml`。

```mermaid
flowchart TB
    subgraph base["recipes/ · 9 份独立基础配方"]
        public["主库对照<br/>baseline · 自然采样<br/>balanced · 分省均衡<br/>synthetic · 加 CBLPRD<br/>hard_examples · 加 CBLPRD，难例补抽权重 ×5"]
        real["自采补充<br/>custom · 主库 + 自采训练图"]
        mixed["mixed · 主库 + CLPR"]
        synth["合成补充<br/>glpd · 主库 + GLPD<br/>mixed_glpd · 主库 + CLPR + GLPD<br/>mixed_cblprd · 主库 + CLPR + CBLPRD"]
    end

    study["三模型 OCR 实验 · study.toml"]
    study -. 基础配方 .-> mixed
    subgraph delta["recipes/ablation/ · 6 份增量配方"]
        B["B · province_balanced<br/>单省上限 10%"]
        C["C · scene_balanced<br/>场景分层"]
        D["D · deformation<br/>字符形变"]
        E["E · special_plate<br/>特殊牌补抽"]
        F["F · combined<br/>组合方案"]
        J["crop_jitter<br/>裁框扰动"]
        F --> C & D & E
        C --> B
    end
    study -. 各组分别选用 .-> B & C & D & E & F
    province["SpatialAttention 首字专项"] -. 选用 .-> J
```

三模型实验以 `mixed` 为底，B–F 各叠加对应配方。A 组只评测固定权重。F 通过 C 间接获得 B 的单省上限。分组入口见[实验表](../../experiments/ocr/study.toml)，叠加逻辑见[配方解析器](ablation/__init__.py)。

## 基础配方

在仓库根目录预览第 1 轮，确认来源、各省曝光次数和独立号码数，再启动[训练](../README.md#训练与评测)。

```bash
uv run --locked --no-sync -m training sample --recipe mixed --epoch 1
uv run --locked --no-sync -m training sample --recipe mixed_glpd --epoch 1
```

`sample` 在临时目录生成计划，只输出 JSON。难例配方会用 CPU 跑一次参考模型。预览与正式训练使用相同的 `--rectification`。

## 分省均衡与数据来源

主库含 CCPD2019、CCPD2020、CRPD。下表列出主库之外的来源。每个配方都执行同一套[评测隔离规则](../data/README.md#评测隔离)。本机样本量会随版本与自采批次变化，以 `sample` 输出为准。

| 配方 | 实拍补充来源，按取样顺序排列 | 每轮合成图 |
| --- | --- | ---: |
| [custom](custom.toml) | 仅自采训练图 | 0 |
| [mixed](mixed.toml) | CLPR | 0 |
| [glpd](glpd.toml) | 无 | GLPD 15,500 |
| [mixed_glpd](mixed_glpd.toml) | CLPR | GLPD 15,500 |
| [mixed_cblprd](mixed_cblprd.toml) | CLPR | CBLPRD 14,336 |

`sources` 是各来源入选数，`real` 是整个实拍池。自采默认用于测试。只有显式放入 `train` 组的自采图参与训练。自采训练组为空时，`custom` 配方仍包含已隔离的主库。

1. [采样器](sampling.py)先保护留出组，再依次处理主库、CLPR、自采训练图和合成来源。主库保留同号多帧，补充来源每号取一张。
2. 每轮抽 262,144 次。`mixed` 单省最多 30%（78,643 次）。合成图先占用对应省份的额度，主库和补充图按省轮换。预算不足时先覆盖小省，有余时按独立号码加权补抽，每号最多额外 8 次。
3. GLPD 本机每省选 500 张。`mixed_cblprd` 每轮七类各 2,048 张，含双层黄牌和拖拉机绿牌。合成图在同一次实验内固定。批量 32 时各方案每轮都是 8,192 步。

`distinct_per_province` 表示独立号码数，`epochs[].prefixes` 表示含合成图的曝光次数。`base`、`extra`、`rotated_out` 分别为当轮非合成样本的基础取样、补抽和留待后续轮次的数量。

## 公开主库的四组对照

| 方案 | 每轮合成裁图 | 补抽规则 |
| --- | ---: | --- |
| [baseline](baseline.toml) | 0 | 每张图片等概率 |
| [balanced](balanced.toml) | 0 | 先按省份加权，再平衡同号多帧 |
| [synthetic](synthetic.toml) | 43,008 | 均衡补抽，另按省份和牌型补充 CBLPRD |
| [hard_examples](hard_examples.toml) | 43,008 | 在 synthetic 基础上将参考模型错读样本的补抽权重乘 5 |

四组每轮覆盖全部选中实拍图。均衡只影响补抽，同省有 N 个不同号码、同号有 V 张图时，每张图的初始补抽权重为 `N^(-0.75) / V`。特殊首字不参与补抽。难例由已发布的 SpatialAttention 或 CNN + CTC 在训练集上标记。

CBLPRD 仅使用 train，优先补数量少的牌型，同牌型省份权重为 `1 / sqrt(max(200, N))`。候选排除已知留出号码和图片摘要。来源与隔离限制见[数据说明](../data/README.md)。

## 自定义与复现

复制一份基础 TOML，用 `--recipe /path/to/experiment.toml` 指定。四个识别器支持配方，检测器仍使用原始整车图。`--recipe` 与 `--recognition-prefix-cap`、`--cblprd-per-type`、`--color-only` 互斥。

| 配置 | 说明 |
| --- | --- |
| `dataset.sources` | 省略时只取主清单，显式加入 `clpr` 或 `custom` 才会从对应来源选训练图 |
| `dataset.seed` | 默认 3912，命令行 `--seed` 优先 |
| `sampling.samples_per_epoch` | 每轮总曝光次数。未开启轮换时须覆盖所有选中图片和合成配额 |
| `sampling.max_province_share` | 单省占每轮预算的上限，取值大于 0 且不超过 1。只用于省份均衡策略，启用跨轮轮换 |
| `sampling.max_extra_per_number` | 均衡策略的每号码补抽上限，容量不足会报错 |
| `synthetic.source` | `glpd` 使用共享库的独立索引，`cblprd` 可用 `--cblprd PATH` 指定裁图目录 |
| `synthetic.samples_per_epoch` | 合成配额，删除整个 `[synthetic]` 段可关闭 |
| `hard_examples.weight` | 错例补抽权重倍数，删除整个 `[hard_examples]` 段可关闭 |

在 `training/output/<run>/` 核对以下文件。

- `recipe.toml` 和 `run.json` 的 `sampling` 记录原配置、生效种子、来源、计数和摘要。
- `sampling.isolation` 记录留出组摘要、来源版本及排除的主库号码数。对照实验应核对隔离摘要和任务清单。
- `sampling/<轮次>.npy` 保存从 0 开始的有序索引。样本池依次为主库、选中的 CLPR、自采训练图、可选的 GLPD 或 CBLPRD。跨模型对照需核对各轮顺序摘要。
- `recognition/validation.json` 记录各轮选模指标。`province_accuracy` 是首字准确率，`province_macro_accuracy` 是各省**整牌全对率**的等权平均，`non_wan_accuracy` 是非皖整牌全对率。详见[统计代码](metrics.py)。

[读取训练图](samples.py) · [开发集与质量分组](cohort.py) · [增强](augmentation.py) · [三模型 A–F](../../experiments/ocr/README.md)

## 固定自有数据版本

启用 `custom` 后，训练把来源清单、散图文件名及图片摘要固定到运行目录的 `dataset/custom/`，在 `dataset/version.json` 列出各文件摘要。`run.json` 的 `custom_version` 标识这个版本。图片仍从原路径读取，保留原文件，内容变化会触发校验错误。主库、公开来源和每轮抽样顺序另有各自摘要。

新建训练读取已完成批次，用于排除测试号码和图片。断点续训和配对实验复用父运行清单。手动复用时，向 `sample` 或 `train` 传入已生成版本的运行名。

```bash
uv run --locked -m training sample --recipe custom --custom-from spatial01
```

这个参数只固定自有数据。复现实验还需保持主库、公开来源、配方、种子及模型配置一致。旧版实验按原有受校验的清单重建，勿修改其原始文件。
