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

每个[混合块](transformer.py)包含预归一化、多头自注意力、前馈网络和两次残差相加。每个头的通道数为 32，前馈隐层宽度是输入宽度的 4 倍。注意力权重为

$$
A=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{32}}+M\right).
$$

局部块允许行差不超过 3、列差不超过 5，即以每个位置为中心的 7 × 11 滑动窗口。窗口外的分数加上很大的负数，图像边缘自然截断。全局块去掉掩码。当前实现先算完整的注意力矩阵再加局部掩码，限制的是信息范围。显存与延迟仍需实测，不能按窗口面积推算节省量。

[CTC 损失](../layers/ctc.py)将 42 个时间步与七位或八位号码对齐，推理时先合并相邻重复再移除空白。比如同样的 `88` 需要两次字符输出之间有空白。即使视觉编码器能看到上下两行，最终仍按横向读出，双层车牌应单独统计。

## 可选的左右邻字辅助监督

[官方配置说明](https://www.paddleocr.ai/v2.9/algorithm/text_recognition/algorithm_rec_svtrv2.html#svtrv2)区分 SVTRv2 和 RepSVTR。这里保留 SVTR-T 的视觉主干，借鉴 [SVTRv2 论文第 3.4、3.5 节](https://arxiv.org/pdf/2411.15858#page=4)的训练期语义引导，针对固定长度车牌实现[轻量辅助分支](guidance.py)。

- 每个位置分别读取左侧和右侧最近三个字符。越界补空白，查询中排除目标位置。左右两组查询各自从 42 列视觉特征中提取信息，分类器只能看到加权后的视觉特征。
- 项目用邻字向量拼接、线性投影和可学习位置向量生成查询。左右预测共同计算交叉熵，忽略七位牌的第八位。总损失为 `0.1 × CTC + 邻字辅助交叉熵 + 0.2 × 底色交叉熵`。第一轮前 1,000 步线性预热，若不足则用完整第一轮。
- 辅助头只参与反向传播。验证、选模、保存识别权重和导出 ONNX 都只使用原有网络。视觉主干仍使用 SVTR-T，未引入 SVTRv2 的特征重排模块。

## 训练与评测

项目使用固定四角校正，另加五色分类头。训练前检查[数据清单](../../data/README.md)。默认从随机参数开始。如需对照 [PaddleOCR 中文 SVTR-Tiny](../../../models/reference/README.md) 的迁移效果，先在项目根目录执行以下命令。

```bash
uv run --locked -m training.pretrained --model svtr
uv run --locked -m training.pretrained.svtr
```

迁移脚本转换中文视觉主干，重新初始化车牌字符头和底色头。[PaddleOCR 车牌教程](https://www.paddleocr.ai/v2.9.1/applications/%E8%BD%BB%E9%87%8F%E7%BA%A7%E8%BD%A6%E7%89%8C%E8%AF%86%E5%88%AB.html)使用 PP-OCRv3。这里借用它的微调设置，在 SVTR-T 上以固定学习率 0.0005、零预热更新全网。Linux + NVIDIA GPU（CUDA）示例使用第 0 张卡。

```bash
training/linux/run start 0 train svtr-plate-01 --recognizer svtr \
  --recognition-weights training/pretrained/transfer/recog_svtr.pt \
  --svtr-constant-lr --recipe balanced --recognition-epochs 15 --recognition-batch 64 --seed 3912
```

续训时保留 `--svtr-constant-lr`，将 `--recognition-weights 路径` 换为 `--resume-from svtr-plate-01` 并使用新运行名。固定学习率与 `--svtr-guidance` 互斥。评测时把下面的 `svtr01` 换成实际运行名。

若在 macOS（MPS）上从头训练并启用邻字辅助监督，可以使用下面的命令。

```bash
uv run --locked -m training train --target recognition --recognizer svtr --run svtr01 \
  --recipe balanced --svtr-guidance --device mps --recognition-epochs 15 --recognition-batch 32
uv run --locked -m training evaluate --run svtr01
uv run --locked -m training.benchmark all --models training/output/svtr01/models \
  --by-province --output training/output/svtr01/benchmarks
```

[训练器](../train.py)按 [balanced](../../recipes/README.md) 的顺序取样，更新全部参数。AdamW 目标学习率 0.0005，权重衰减 0.05，余弦退火。以上命令启用邻字辅助监督。去掉 `--svtr-guidance` 后，损失为 CTC 加 0.2 倍加权底色交叉熵。缺少底色时只用号码监督。MPS 模式下 CTC 损失在 CPU 计算并回传梯度。按验证集整牌正确数选模，平分时比较底色正确数。

`training/output/svtr01/recognition/` 保存 `recog_svtr.pt` 和 `validation.json`。`models/recog_svtr.onnx` 输出 `characters [1,42,86]`、`colors [1,5]`。Python 根据 `interface.json` 选择正确的步数与字表。导出后可[试用候选模型](../../../models/README.md#试用与人工复核)。

## 查看进度与续训

训练进程将进度写到标准输出。若启动时用 `tee` 保存了同名日志，在项目根目录用 `tail -n 30 -f training/output/<run>.log` 追踪。按 Ctrl+C 退出日志查看。每条 `svtr` 进度依次显示轮次、本轮已处理车牌数、配额、平均损失和每秒处理量。每轮结束后查看 `recognition/validation.json` 的 `epochs`、`plate_accuracy` 和 `selected`。测试集结果在独立评测完成后生成。

使用 `--recipe` 时，读号训练每 512 个批次、每轮最后一个批次和验证结束时原子更新 `recognition/last.pt`。该文件包含模型、辅助头、AdamW、学习率调度、随机数状态、本轮样本位置和历史最佳模型。单独的 `recog_svtr.pt` 用于选模与导出。

确认原训练进程已退出后，保留原始参数并指定一个新的运行名。总轮数填原计划值。下面的命令从最近的完整断点继续，启动时会重新校验清单和每轮采样顺序。

```bash
uv run --locked --no-sync --offline -m training train --recognizer svtr --recipe balanced \
  --svtr-guidance --device mps --seed 3912 --recognition-epochs 15 --recognition-batch 32 \
  --resume-from svtr01 --run svtr01-restart
```

旧运行若只有读号权重和验证报告，显式加 `--resume-best`。这会从选中轮次的下一轮开头重跑，恢复原余弦学习率进度，重置优化器和辅助头。辅助头在预热步数内只学习自身参数，视觉主干仍接收 CTC 和颜色监督。该方式无法还原中断批次，报告中用 `restart` 和 `run.json` 的 `recovery` 记录差异。颜色补训阶段中断时，从最后一个完整读号断点恢复并重跑颜色阶段。

[模型总览](../README.md) · [单元测试](../../checks/test_vision.py) · [按来源评测](../../benchmark.py)
