# 识别训练配方

[任务清单](../data/README.md)固定训练、验证和测试划分。内置的 8 份 TOML 都能单独交给 `training sample` 或 `training train --recipe`，决定训练来源、采样方式和每轮样本量。

## 配方是怎么来的

这些 TOML 由人编写，随源码保存。建库生成样本清单，训练读取配方并生成每轮的抽样顺序。项目没有自动搜索最优配方的步骤。

以 [mixed](mixed.toml) 为例，先选 CCPD2019、CCPD2020、CRPD 的实拍训练牌，再规定每轮怎么抽。

| 设定 | 设计目的 | 能从数字看出什么 |
| --- | --- | --- |
| 每轮 262,144 次 | 让不同配方在同一批量下有相同的训练步数 | 批量 32 时每轮更新 8,192 次，同一张图可以出现多次 |
| 单省上限 30% | 限制皖牌等大省在一轮里的占比 | 每省最多 78,643 次，小省不必凑满 30% |
| 每号最多额外抽 8 次 | 限制少量号码被反复补抽 | 按号码限制补抽，原有同号多帧另计 |
| 随机种子 3912 | 便于复现抽样顺序 | 复现还需相同的数据版本、代码、配方和轮次 |

这些数值是预设的对照条件。判断是否有效，要固定模型、初始权重、训练步数和验证集，每次只改一个条件。例如比较 [baseline](baseline.toml) 与 [balanced](balanced.toml) 可以看分省补抽的影响。直接比较 `balanced` 与 `mixed` 可观察单省上限和轮换的影响。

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

箭头表示配方之间的差异。每次采样只读取指定的 TOML。`legacy/` 保留已停用的历史配置，不参与默认训练。

## 基础配方

[准备数据](../README.md#准备数据)后，在项目根目录预览首轮采样。命令使用临时目录，不更新模型。

```bash
uv run --locked --no-sync -m training sample --recipe mixed --epoch 1
uv run --locked --no-sync -m training sample --recipe synthetic --epoch 1
```

## 分省均衡与数据来源

实拍主清单共 171,496 块牌。`custom` 只测试。实拍三库配方每轮抽 262,144 次，合成图包含在总数内。先隔离留出集，再从训练池生成本轮索引。

- [mixed](mixed.toml) 按省份补抽，单省最多 30%，超限时跨轮轮换。
- [mixed_cblprd](mixed_cblprd.toml) 沿用上限，每轮加入 14,336 张 CBLPRD 训练裁图。

`real` 是实拍池大小，`distinct_per_province` 是各省独立号码数，`epochs[].prefixes` 是各省实际抽取次数。每轮总数为 `draws = base + extra + synthetic`。

### 合成车牌如何改善省份分布

[ClearLPR 联合配方](https://github.com/SunlifeV/ClearLPR/blob/main/configs/ccpd_cblprd.yaml) 让 CCPD2019 和 CBLPRD 两个来源的期望抽样权重各占一半。[采样器](https://github.com/SunlifeV/ClearLPR/blob/main/data/dataset.py#L433-L478)按来源归一化，实拍按场景、合成按牌型调权，双层牌加权 1.8。前约 70% 轮次只做组别与来源平衡，后期增加稀有字符权重，并在相同牌型和长度下拼接首字与后缀。首字拼接增加组合多样性，不保证省份等频。

用 P40 内部 CCPD2019 训练标签和 CBLPRD 的全量训练标签套用该权重公式，估算皖牌占比前期 49.62%、后期 48.61%。此估算未套用本项目额外隔离规则，也未训练模型。

本项目 `mixed_cblprd` 同时纳入 CCPD2020 和 CRPD，按实拍独立号码数倾斜补充稀缺省份。种子 3912 的首轮预演共 262,144 次，皖 78,643 次、川 46,067 次。合成部分 14,336 次中皖 28 次、川 91 次。比较方案时，同时记录各省实际抽取次数、不同号码数和各来源首字正确率。

```bash
uv run --locked --no-group train -m training sample --recipe mixed_cblprd --epoch 1
```

## 公开主库的采样规则

| 基础配方 | 每轮合成裁图 | 补抽规则 |
| --- | ---: | --- |
| [baseline](baseline.toml) | 0 | 每张图片等概率 |
| [balanced](balanced.toml) | 0 | 先按省份加权，再平衡同号多帧 |
| [synthetic](synthetic.toml) | 43,008 | 均衡补抽，另按省份和牌型补充 CBLPRD |
| [hard_examples](hard_examples.toml) | 43,008 | 在 synthetic 基础上将参考模型错读样本的补抽权重乘 5 |

这四份配方每轮覆盖全部选中实拍图。均衡只影响补抽，同省有 N 个不同号码、同号有 V 张图时，每张图的初始补抽权重为 `N^(-0.75) / V`。特殊首字不参与补抽。难例由已发布的 SpatialAttention 或 CNN + CTC 在训练集上标记。

CBLPRD 仅使用 train，优先补数量少的牌型，同牌型省份权重为 `1 / sqrt(max(200, N))`。候选排除已知留出号码和图片摘要。来源与隔离限制见[数据说明](../data/README.md)。

## 自定义与复现

复制一份基础 TOML，用 `--recipe /path/to/recipe.toml` 指定。四个识别器支持配方，检测器仍使用原始整车图。`--recipe` 与 `--recognition-prefix-cap`、`--cblprd-per-type`、`--color-only` 互斥。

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

启用 `[scene]` 时，预览或新训练会先读一遍实拍训练图。[质量分组](../sampling/quality.py)用 160 × 64 裁图测亮度、细节、垂直边缘强度和原图牌宽，按来源取各项第 20 百分位。内部开发组不参与阈值估计，仍可参与正式训练。阈值见 `quality_thresholds`。图像增强在取训练批次时执行，不改原图、验证集或测试集。

## 训练产物

在 `training/output/<run>/` 核对以下文件。

- `recipe.toml` 是输入 TOML 的原样副本。`run.json` 的 `sampling` 记录生效种子、来源、计数和摘要。
- `sampling.isolation` 记录留出组摘要、来源版本及排除的主库号码数。复用训练数据前核对隔离摘要和任务清单。
- `sampling/<轮次>.npy` 保存从 0 开始的有序索引。样本池依次为主库和可选的 CBLPRD。跨模型对照需核对各轮顺序摘要。
- `recognition/validation.json` 记录各轮选模指标。`province_accuracy` 是首字准确率，`province_macro_accuracy` 是各省**整牌全对率**的等权平均，`non_wan_accuracy` 是非皖整牌全对率。详见[统计代码](../evaluation/metrics.py)。

[解析配方](../sampling/recipe.py) → [生成每轮索引](../sampling/sampler.py) → [读取训练图](../sampling/samples.py) · [图像增强](../sampling/augmentation.py) · [实验增量配方](../../experiments/ocr/recipes/README.md)
