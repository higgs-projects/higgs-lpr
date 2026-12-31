# ClearLPR · 空间注意力与五色识别

[网络](net.py)在一次前向计算中读出 8 个字符位置和车牌底色。四端默认使用此模型。视觉结构来自 [ClearLPR](https://github.com/SunlifeV/ClearLPR)，项目在共享特征上增加五色分类，并微调字符上下文和分类器。默认宽度下共 **1,162,790** 个参数。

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

## 默认微调模式的训练目标

[训练器](train.py)从 `models/reference/SunlifeV/recog_clearlpr.pt` 加载[原版 ClearLPR 读号权重](../../../models/reference/README.md#识别权重来源)，五色头随机初始化。[`balanced`](../../recipes/README.md) 按批读取训练图，在指定轮次拼接省份首字，同步更新号码，再提取特征和初始分类头的参考分数。`baseline` 可预先缓存训练特征，验证始终使用未增强的缓存特征。默认冻结主干与注意力图生成层，完整遍历训练数据时更新 **118,790** 个参数。

| 更新模块 | 参数量 | AdamW 初始学习率 |
| --- | ---: | ---: |
| 位置上下文卷积 | 98,816 | 0.00015 |
| 余弦分类器 | 10,625 | 0.00032 |
| 底色分类头 | 9,349 | 0.003 |

$$
L=L_{\mathrm{char}}+0.21\,\mathrm{mean}_{i\in K}D_{\mathrm{KL}}(p_i^0\Vert p_i)+L_{\mathrm{color}}
$$

$K$ 只包括初始权重读对的字符位置。$p_i^0$ 和 $p_i$ 分别为初始与当前分数在温度 1.5 下的分布，约束目的在于减少微调遗忘。集合为空时跳过该项。底色使用按类别频率加权的交叉熵，忽略没有底色标注的样本。按验证集 8 位含补位全对的车牌数选模，平分时比较底色正确数。

## 全网微调

加 `--full-network` 后，[统一训练器](../train.py)解冻视觉主干、注意力和两个输出头，按 8 个字符位置计算交叉熵，加 0.2 倍底色损失。此模式使用原始宽度，关闭冻结模式的特征缓存和对齐损失。AdamW 初始学习率默认 0.00003，可用 `--learning-rate` 调整。

## 运行和产出

在项目根目录执行，路径由 [datasets.toml](../../datasets.toml) 管理。导出五色识别模型需要使用带颜色头的训练检查点。

```bash
uv run --locked -m training train --target recognition --recognizer clearlpr --run clearlpr01 \
  --recipe balanced --device mps --recognition-epochs 15 --recognition-batch 32
uv run --locked -m training evaluate --run clearlpr01
uv run --locked -m training.benchmark all --models training/output/clearlpr01/models \
  --output training/output/clearlpr01/benchmarks
```

如另有独立颜色库，单独补训时去掉 `--recipe balanced`，改用 `--color-only`。`--recognition-width 512` 加宽上下文层，在新增通道上将第二层卷积权重初始化为零，尽量保持扩宽前的输出。缓存特征占用主存，降低更新批量不能等比例减少缓存。

在 `training/output/clearlpr01/` 下，`recognition/validation.json` 记录各轮选模指标，`recognition/recog_clearlpr.pt` 保存最佳权重。`models/recog_clearlpr.onnx` 输出 `characters [1,8,83]` 和 `colors [1,5]`。与 `interface.json` 一起使用。`test.json` 保存留出集结果，`benchmarks/` 保存按来源统计的整牌全对率。训练不会自动覆盖手机资源。

[导出验证](../export.py) · [许可](LICENSE)
