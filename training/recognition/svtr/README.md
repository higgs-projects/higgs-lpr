# SVTR-T · 局部与全局视觉混合

[实现](net.py)依据 [SVTR 论文第 2 节与表 1](https://arxiv.org/pdf/2205.00159#page=5)的 Tiny 配置。视觉编码器先在邻近区域内拼合笔画，再让整张牌的特征交换信息。最后直接预测字符序列，用 CTC 对齐。它与 [CNN + CTC](../cnn_ctc/README.md)共用图像规格、字表和解码规则，适合比较卷积编码和视觉注意力。

## 网络如何阅读车牌

输入 **168 × 48 BGR**，每个通道使用 `(像素 / 255 − 0.588) / 0.193`。下表省略批次，空间特征按通道、高、宽排列。两次阶段合并都只压缩高度，水平保持 42 列。

```mermaid
flowchart LR
    A["车牌裁图"] --> B["两层步长 2 卷积"]
    B --> C["3 层局部混合"]
    C --> D["减半高度"]
    D --> E["3 层局部与 3 层全局混合"]
    E --> F["减半高度"]
    F --> G["3 层全局混合"]
    G --> H["按高度求均值"]
    H --> I["42 步 CTC"]
    H --> J["全局平均与底色预测"]
```

| 阶段 | 输出 | 注意力头 | 设计 |
| --- | --- | ---: | --- |
| 图像嵌入 | `64 × 12 × 42` | — | 两个 3 × 3 卷积将通道从 3 提到 32、64，加入可学习的二维位置参数 |
| 第一阶段 | `64 × 12 × 42` | 2 | 三层局部混合，优先关联同一字符的邻近笔画 |
| 第二阶段 | `128 × 6 × 42` | 4 | 三层局部混合后接三层全局混合，逐渐扩大可见范围 |
| 第三阶段 | `256 × 3 × 42` | 8 | 三层全局混合，允许不同字符位置相互提供上下文 |
| 号码分支 | `42 × 86` | — | 高度均值、层归一化、192 维投影、Hardswish、Dropout 与字符分类 |
| 底色分支 | `5` | — | 对序列求均值，将 256 维向量映射到五种底色 |

默认共 **4,197,755** 个参数，包含车牌字表和颜色头。论文中的不同字表、校正模块和参数统计范围会改变数值。

## 局部和全局混合的区别

每个[混合块](../layers/transformer.py)包含预归一化、多头自注意力、前馈网络和两次残差相加。每个头的通道数为 32，前馈隐层宽度是输入宽度的 4 倍。注意力权重为

$$
A=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{32}}+M\right).
$$

局部块允许行差不超过 3、列差不超过 5，即以每个位置为中心的 7 × 11 滑动窗口。窗口外的分数加上很大的负数，图像边缘自然截断。全局块去掉掩码。当前实现先算完整的注意力矩阵再加局部掩码，限制的是信息范围。显存与延迟仍需实测，不能按窗口面积推算节省量。

[CTC 损失](../layers/ctc.py)将 42 个时间步与七位或八位号码对齐，推理时先合并相邻重复再移除空白。比如同样的 `88` 需要两次字符输出之间有空白。即使视觉编码器能看到上下两行，最终仍按横向读出，双层车牌应单独统计。

## 训练与评测

项目使用固定四角校正，另加五色分类头。未提供匹配的预训练权重时随机初始化。可指定 `--recognition-weights`。在项目根目录执行，完整训练前检查 [数据清单](../../data/README.md)。

```bash
uv run --locked -m training train --target recognition --recognizer svtr --run svtr01 \
  --device mps --recognition-epochs 30 --recognition-batch 32
uv run --locked -m training evaluate --run svtr01
uv run --locked -m training.benchmark all --models training/output/svtr01/models \
  --output training/output/svtr01/benchmarks
```

[训练器](../train.py)每轮遍历训练清单，更新所有可训练参数。AdamW 初始学习率 0.0005，权重衰减 0.05，余弦退火。损失为 CTC 加 0.2 倍加权底色交叉熵，缺少底色时只用号码监督。MPS 模式下 CTC 损失在 CPU 计算并回传梯度。按验证集整牌正确数选模，平分时比较底色正确数。

`training/output/svtr01/recognition/` 保存 `recog_svtr.pt` 和 `validation.json`。`models/recog_svtr.onnx` 输出 `characters [1,42,86]`、`colors [1,5]`。Python 根据 `interface.json` 选择正确的步数与字表。发布后两端可选择 `svtr`，使用 42 步 CTC 解码，实际延迟需在目标设备测量。

做公平对照时固定训练清单、合成比例、更新次数、输入尺寸和纠错规则。对照组可用 `--recognizer cnn_ctc --ctc-scratch`，避免将预训练优势归到编码器结构。两者的时间步数和参数量仍有差别，应同时报告。

[模型总览](../README.md) · [单元测试](../../checks/test_vision.py) · [按来源评测](../../benchmark.py)
