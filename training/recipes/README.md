# 识别训练配方

[任务清单](../data/README.md)固定训练、验证和测试划分。内置的 7 份 TOML 都能单独交给 `training sample` 或 `training train --recipe`，决定训练来源、采样方式和每轮样本量。

## 怎么选

| 目标 | 配方 | 每轮总数 | 其中合成 |
| --- | --- | ---: | ---: |
| 只用实拍，等概率补抽 | [baseline](baseline.toml) | 262,144 | 0 |
| 按省份和同号帧数补抽 | [balanced](balanced.toml) | 262,144 | 0 |
| 限制单省最多 30%，跨轮轮换 | [mixed](mixed.toml) | 262,144 | 0 |
| 限制单省并补合成牌 | [mixed_cblprd](mixed_cblprd.toml) | 262,144 | 14,336 |
| 三个正式配置默认，分省补抽并加合成牌 | [synthetic](synthetic.toml) | 262,144 | 43,008 |
| 用已发布 ClearLPR 标出训练集错例，补抽权重乘 5 | [hard_examples](hard_examples.toml) | 262,144 | 43,008 |
| 只用 CCPD2019、CCPD2020 和合成牌 | [ccpd_cblprd](ccpd_cblprd.toml) | 196,608 | 43,008 |

前六份的实拍来源是 CCPD2019、CCPD2020、CRPD。合成牌只取 CBLPRD 的 train。所有配方都排除 `custom`，不改变验证集和测试集。每次只读取一份完整 TOML，按种子和轮次生成索引。

## 配方关系图

```mermaid
flowchart LR
    real["CCPD2019 + CCPD2020 + CRPD"] --> base["baseline · 等概率"]
    real --> b["balanced · 分省补抽"]
    b --> m["mixed · 单省上限 30%"]
    m --> mc["mixed_cblprd · 加 14,336 张合成牌"]
    b --> s["synthetic · 加 43,008 张合成牌"]
    s --> h["hard_examples · 错题加权"]
    c["CCPD2019 + CCPD2020"] --> short["ccpd_cblprd · 加 43,008 张合成牌"]
```

箭头表示配方之间的差异。

## 基础配方

[准备数据](../README.md#准备数据)后，在项目根目录预览首轮采样。命令使用临时目录，不更新模型。

```bash
uv run --locked --no-sync -m training sample --recipe mixed --epoch 1
uv run --locked --no-sync -m training sample --recipe synthetic --epoch 1
```

## 分省均衡

省份均衡时，同省有 N 个不同号码、同号有 V 张图，每张图的初始补抽权重为 `N^(-0.75) / V`。特殊首字不参与补抽。单号最多额外补抽 8 次，已有同号多帧另计。限制单省 30% 时，每轮 262,144 次里每省最多 78,643 次。

预览输出中，`real` 为实拍池大小，`distinct_per_province` 为独立号码数，`epochs[].prefixes` 为实际分省次数。每轮 `draws = base + extra + synthetic`。

### 合成车牌如何改善省份分布

[ClearLPR 联合配方](https://github.com/SunlifeV/ClearLPR/blob/main/configs/ccpd_cblprd.yaml) 让 CCPD2019 和 CBLPRD 两个来源的期望抽样权重各占一半。[采样器](https://github.com/SunlifeV/ClearLPR/blob/main/data/dataset.py#L433-L478)按来源归一化，实拍按场景、合成按牌型调权，双层牌加权 1.8。前约 70% 轮次只做组别与来源平衡，后期增加稀有字符权重，并在相同牌型和长度下拼接首字与后缀。首字拼接增加组合多样性，不保证省份等频。

CBLPRD 仅使用 train，优先补数量少的牌型，同牌型省份权重为 `1 / sqrt(max(200, N))`。候选排除已知留出号码和图片摘要。来源与隔离限制见[数据说明](../data/README.md)。

## 自定义与复现

复制一份基础 TOML，用 `--recipe /path/to/recipe.toml` 指定。三个识别器支持配方，检测器仍使用原始整车图。`--recipe` 与 `--recognition-prefix-cap`、`--cblprd-per-type`、`--color-only` 互斥。

| 配置 | 说明 |
| --- | --- |
| `dataset.sources` | 从 CCPD2019、CCPD2020、CRPD 中选择实拍训练来源。禁止选择 `custom` |
| `dataset.seed` | 默认 3912，命令行 `--seed` 优先 |
| `sampling.samples_per_epoch` | 每轮总曝光次数。未开启轮换时须覆盖所有选中图片和合成配额 |
| `sampling.max_province_share` | 单省占每轮预算的上限，取值大于 0 且不超过 1。只用于省份均衡策略，启用跨轮轮换 |
| `sampling.max_extra_per_number` | 均衡策略的每号码补抽上限，容量不足会报错 |
| `synthetic.source` | `cblprd` 可用 `--cblprd PATH` 指定裁图目录 |
| `synthetic.samples_per_epoch` | 合成配额，删除整个 `[synthetic]` 段可关闭 |
| `hard_examples.weight` | 错例补抽权重倍数，删除整个 `[hard_examples]` 段可关闭 |

## 可选的采样与增强

完整配方可以直接交给 `training sample`、`training train` 或[正式训练配置](../configs/README.md)。以下各段按需加入，删除整段即可关闭。前两项要求 `province_balanced`。

| 配置段 | 生效时机和参数 |
| --- | --- |
| `[scene]` | 同省按来源与成像标记分层，`fraction` 是可替换位置的重抽概率 |
| `[special]` | 同省用含 `characters` 中任一字符的号码补抽，每号每轮至多替换一个位置 |
| `[deformation]` | 按样本和轮次轮换原图、水平形变、水平加垂直形变。`segments` 为分段数，`horizontal`、`vertical` 分别按段宽和图高计 |
| `[blur]` | 按 `probability` 模拟运动模糊、失焦、降采样或 JPEG 压缩 |
| `[lighting]` | 按 `probability` 模拟低照度噪声、过曝或局部高光，和模糊独立抽取 |
| `[jitter]` | 按 `probability` 扰动训练裁图，`shift_pixels` 控制整体平移，`corner_pixels` 控制各角点偏移，单位为输入像素 |

[省份配额](../sampling/province.py)先确定每轮顺序。[场景](../sampling/scene.py)和[特殊牌](../sampling/special.py)只替换同省的实拍重复位置，保护首次入选的图片，保持每轮总数和合成配额。预览第 N 轮时会在内存中重放前面各轮的访问记录。`epochs[].resampled` 统计替换后的实拍分布。

启用 `[scene]` 时，预览或新训练会先读一遍实拍训练图。[质量分组](../sampling/quality.py)用 160 × 64 裁图测亮度、细节、垂直边缘强度和原图牌宽，按来源取各项第 20 百分位。仅使用隔离后的实拍训练池估计阈值。阈值见 `quality_thresholds`。图像增强在取训练批次时执行，不改原图、验证集或测试集。

## 训练产物

在 `training/output/<run>/` 核对以下文件。

- `recipe.toml` 是输入 TOML 的原样副本。`run.json` 的 `sampling` 记录生效种子、来源、计数和摘要。
- `sampling.isolation` 记录留出组摘要、来源版本及排除的主库号码数。复用训练数据前核对隔离摘要和任务清单。
- `sampling/<轮次>.npy` 保存从 0 开始的有序索引。样本池依次为主库和可选的 CBLPRD。跨模型对照需核对各轮顺序摘要。
- `recognition/validation.json` 记录各轮选模指标。`province_accuracy` 是首字准确率，`province_macro_accuracy` 是各省**整牌全对率**的等权平均，`non_wan_accuracy` 是非皖整牌全对率。详见[统计代码](../evaluation/metrics.py)。

[解析配方](../sampling/recipe.py) → [生成每轮索引](../sampling/sampler.py) → [读取训练图](../sampling/samples.py) · [图像增强](../sampling/augmentation.py)
