# ClearLPR · 空间注意力与五色识别

[网络](net.py)在一次前向计算中读出 8 个字符位置和车牌底色。四端默认使用此模型。视觉结构来自 [ClearLPR](https://github.com/SunlifeV/ClearLPR)，项目在共享特征上增加五色分类，正式微调时保留训练专用辅助 CTC。默认宽度下共 **1,162,790** 个参数。

## 为什么用八张注意力图

中文车牌通常有七或八个字符。单层文字可以按水平方向排序，双层车牌还需要区分上、下行。[空间头](spatial.py)为每个字符位置学习一张二维权重图，在整张特征图中选择笔画。位置对应阅读顺序，空间范围可以相互覆盖。输入无需切成八个等宽小块。

```mermaid
flowchart TD
    A["160 × 64 RGB"] --> B["共享卷积主干"]
    B --> C["128 × 8 × 40 特征图"]
    C --> D["加入横纵坐标，预测 8 张注意力图"]
    D --> E["按位置加权汇集"]
    C --> E
    E --> F["8 × 128 字符向量"]
    F --> G["相邻位置卷积与余弦分类"]
    G --> H["8 × 83 字符分数"]
    A --> I["12 维颜色统计"]
    C --> J["128 维全局平均"]
    I --> K["五色分类头"]
    J --> K
```

## 视觉主干

输入 RGB 像素除以 127.5 再减 1。下表为[主干](backbone.py)各阶段输出，采用通道、高、宽的顺序。

| 阶段 | 输出 | 设计目的 |
| --- | --- | --- |
| 3 × 3 卷积两层 | `36 × 32 × 80` | 第一层保留原分辨率，第二层降采样 |
| 两个残差块 | `56 × 16 × 40` | 提取笔画组合和局部边缘 |
| 两个残差块 | `96 × 8 × 40` | 首块步长为 2 × 1，只压缩高度，保留横向字符间距 |
| 残差块与多尺度上下文 | `128 × 8 × 40` | 并行执行 3 × 3 卷积、膨胀率 2 的 3 × 3 卷积、1 × 7 横向卷积，拼接后投影并加回输入 |

主干占 847,576 个参数。卷积、归一化、残差和上下文模块见 [blocks.py](blocks.py)。

## 字符与底色如何产生

**空间聚合。** 特征图拼接归一化的横纵坐标后有 130 个通道。两层卷积和一次投影产生 8 × 320 个分数。对每个字符位置 $i$ 的 320 个空间位置独立做 softmax，再用得到的权重汇集原始视觉向量 $f_j$。

$$
a_{ij}=\frac{\exp(s_{ij})}{\sum_{k=1}^{320}\exp(s_{ik})},
\quad v_i=\sum_{j=1}^{320}a_{ij}f_j
$$

**字符分类。** 两层 1 × 3 卷积沿字符序列交换相邻信息。分类器归一化特征和类别权重，计算余弦相似度，再乘可学习的尺度。每个位置在 83 类中独立取最高分，移除索引 0 的补位，保留连续相同字符。七位牌的第八位也参加损失计算。空间头共 305,865 个参数。

**底色分类。** [颜色头](../layers/color.py)把 128 维全局特征与 12 维 RGB 统计量拼接。每个通道使用均值、二阶原点矩、相对像素均值的正偏差均值和负偏差幅度均值。140 维输入经 64 维隐层输出黑、蓝、绿、白、黄五类。颜色头占 9,349 个参数，颜色预测不参与号码解码。

## 正式微调

[正式配置](../../configs/clearlpr.toml)从 [SunlifeV 原版 best.pt](../../../models/reference/README.md#识别权重来源)加载视觉主干、空间头和[训练期辅助 CTC](auxiliary.py)。`--full-network --clearlpr-aux-ctc` 联合更新这三个字符模块。导出时只保留主干、空间头和后续训练的五色头。

- 参照[作者损失实现](https://github.com/SunlifeV/ClearLPR/blob/ea25fb4a07aca54c319b4c0c23a0a7d0d225f988/models/losses.py)和[训练配置](https://github.com/SunlifeV/ClearLPR/blob/ea25fb4a07aca54c319b4c0c23a0a7d0d225f988/configs/ccpd_cblprd.yaml)，八个位置计算交叉熵，标签平滑 0.05。注意力重叠惩罚权重为 0.05。辅助 CTC 权重为 0.30，排除标明双层的样本。
- [balanced](../../recipes/README.md) 前 70% 轮次不调整类别先验。后续按本次训练池重算的字符频率调整分数，系数 0.30，焦点损失指数 0.50，补位类不做先验修正。
- 项目使用自己的划分、裁图和采样。微调 15 轮，每批 32 块，AdamW 初始学习率 0.00003，余弦退火，按验证集整牌正确数选模。未复现作者完整的增强、EMA、蒸馏和选模流程。

## 其他实验

单用 `--full-network` 时，只用空间头交叉熵微调字符网络。省略两个选项时，[轻量微调](train.py)冻结主干和注意力图生成层，仅更新上下文卷积与分类器。对初始预测正确的位置额外加 0.21 倍 KL 对齐损失，温度 1.5。三种模式的颜色训练都在选模之后进行。

## 运行和产出

在项目根目录执行，路径由 [datasets.toml](../../datasets.toml) 管理。导出五色识别模型需要使用带颜色头的训练检查点。

```bash
uv run --locked -m training train --target recognition --recognizer clearlpr --run clearlpr01 \
  --recipe balanced --full-network --clearlpr-aux-ctc --device mps \
  --recognition-epochs 15 --recognition-batch 32 --color --color-epochs 15
uv run --locked -m training evaluate --run clearlpr01
uv run --locked -m training.benchmark all --models training/output/clearlpr01/models \
  --output training/output/clearlpr01/benchmarks
```

单训颜色及其输入清单见[颜色训练](../../color/README.md)。冻结模式下，`--recognition-width 512` 加宽上下文层，在新增通道上将第二层卷积权重初始化为零，尽量保持扩宽前的输出。缓存特征占用主存，降低更新批量不能等比例减少缓存。

在 `training/output/clearlpr01/` 下，`recognition/validation.json` 记录各轮选模指标，`recognition/recog_clearlpr.pt` 保存最佳权重。`models/recog_clearlpr.onnx` 输出 `characters [1,8,83]` 和 `colors [1,5]`。与 `interface.json` 一起使用。`test.json` 保存留出集结果，`benchmarks/` 保存按来源统计的整牌全对率。训练不会自动覆盖手机资源。

[导出验证](../export.py) · [许可](LICENSE)
