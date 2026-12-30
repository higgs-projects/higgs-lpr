# CNN + CTC · 轻量卷积序列识别

[网络](net.py)将车牌图像压缩成一串横向特征，用 CTC 学习图像列和字符之间的对应关系。适合测量端侧模型大小、延迟和准确率的取舍。模型有 **180,621** 个参数，包含 155,592 个主干参数、11,094 个读号参数和 13,935 个底色参数。网络全程使用卷积和池化，没有循环层。

## 从图像到字符序列

输入为 **168 × 48** 的 BGR 裁图。按 `(像素 / 255 − 0.588) / 0.193` 逐通道归一化。形状表采用通道、高、宽的顺序，省略批次。

```mermaid
flowchart LR
    A["车牌裁图"] --> B["卷积与三次池化"]
    B --> C["128 × 5 × 20"]
    C --> D["跨高度池化"]
    D --> E["21 步字符分数"]
    E --> F["CTC 合并与去空白"]
    C --> G["卷积与全局平均"]
    G --> H["五类底色"]
```

| 阶段 | 输出 | 原理 |
| --- | --- | --- |
| 5 × 5 无填充卷积，再接三个 3 × 3 卷积 | `16 × 44 × 164` | 从笔画边界提取局部特征，每层接批归一化和 ReLU |
| 第一次最大池化和两层卷积 | `32 × 22 × 82` | 增大感受野 |
| 第二次最大池化和两层卷积 | `48 × 11 × 41` | 逐步聚合相邻笔画 |
| 第三次最大池化和两层卷积 | `128 × 5 × 20` | 保留水平轴，供读号与底色共用 |
| 5 × 2 池化、1 × 1 分类卷积 | `21 × 86` | 高度压为 1，横向两端各补一列，得到 21 个时间步 |
| 底色分支 | `5` | 3 × 3 步长 2 卷积降到 12 通道，1 × 1 卷积映射到五类，再对空间求均值 |

`CHANNELS` 中的三次最大池化都使用 3 × 3 核、步长 2 和向上取整。模型利用横向顺序读取字符，双层车牌的上、下行可能落在同一列。分析误差时应单列双层样本。

## CTC 如何对齐

[损失实现](../layers/ctc.py)接受每块牌 7 或 8 个非空字符。设 $B$ 为先合并相邻重复、再移除空白的操作。训练对所有能还原完整号码 $y$ 的路径求和。

$$
L_{\mathrm{CTC}}=-\log\sum_{\pi:B(\pi)=y}\prod_{t=1}^{21}p_t(\pi_t)
$$

[贪心解码](../layers/ctc.py)逐步取最高分。`A A # 8 # 8` 还原为 `A88`，而 `A A # 8 8` 还原为 `A8`。空白 `#` 的索引为 0。车牌宽度改变时，字符可以占用不同数量的时间步，训练无需字符框。

字表保留 [plate_color 原始模型](https://github.com/we0091234/crnn_plate_recognition/tree/plate_color) 的 78 类索引，追加 `应急临试超农IO`。新类权重取原分类器均值，偏置在均值基础上下调 10。使用项目检查点时会校验完整字表和颜色顺序。

## 训练与选模

从根目录运行。默认读取 [共享识别清单](../../data/README.md) 和 `models/reference/we0091234/recog_cnn_ctc.pt`。加 `--ctc-scratch` 可从随机参数开始训练，须使用新的运行名。

```bash
uv run --locked -m training train --target recognition --recognizer cnn_ctc --run cnn_ctc01 \
  --recipe balanced --device mps --recognition-epochs 15 --recognition-batch 64
uv run --locked -m training evaluate --run cnn_ctc01
uv run --locked -m training.benchmark all --models training/output/cnn_ctc01/models \
  --output training/output/cnn_ctc01/benchmarks
```

[训练器](../train.py)按 [balanced](../../recipes/README.md) 配方采样。省略 `--recipe` 时每轮打乱并遍历训练清单。全网参与训练。AdamW 微调初始学习率为 0.0001，随机初始化时为 0.001，余弦退火至初值的十分之一。总损失为 CTC 加 0.2 倍[加权底色交叉熵](../layers/color.py)。无颜色标注的样本只监督号码。MPS 上网络前向和参数更新在 GPU，CTC 损失在 CPU 计算，梯度回传到 GPU。

按验证集整牌正确数选模，平分时比较底色正确数。`--color` 可在选模后冻结号码部分，使用独立五色数据补训颜色头。

## 输出与验证

`training/output/cnn_ctc01/recognition/` 下的 `recog_cnn_ctc.pt` 是最佳权重，`validation.json` 记录轮次、损失与验证计数。`models/recog_cnn_ctc.onnx` 输出 `characters [1,21,86]`、`colors [1,5]`。推理需同时保留 `interface.json`。

`test.json` 是项目留出集结果。分来源结果在 `benchmarks/`。训练、验证和整车标注评测默认都从原图直接校正到 168 × 48。用 `--rectification crop` 可对照先校正到 160 × 64 再缩放的效果。

[原版补读条件](../../../docs/architecture.md#原版-cnn--ctc-补读) · [模型总览](../README.md) · [CTC 回归测试](../../checks/test_cnn_ctc.py) · [SVTR-T](../svtr/README.md)
