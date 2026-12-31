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

[正式配置](../../configs/cnn_ctc.toml)沿用作者的[字符训练](https://github.com/we0091234/crnn_plate_recognition/blob/ffa75670573179d9ac646ec39679aac77d40cf34/train.py)和[冻结读号后训练颜色](https://github.com/we0091234/crnn_plate_recognition/blob/b77633af91f9a993604395d6055f33b28655e156/train_fix_color.py)两阶段流程。默认从 `models/reference/we0091234/recog_cnn_ctc.pt` 微调。保留项目 86 类输出和完整验证集。作者[未公开全部图片](https://github.com/we0091234/crnn_plate_recognition/issues/4#issuecomment-1864017890)，以下超参数取自[公开配置](https://github.com/we0091234/crnn_plate_recognition/blob/ffa75670573179d9ac646ec39679aac77d40cf34/lib/config/360CC_config.yaml)，无法确定发布权重的实际训练配比。

| 阶段 | 数据与更新范围 | 训练参数 | 选模 |
|---|---|---|---|
| 字符 | 实拍训练清单每轮打乱一次。主干与字符头只优化 CTC，颜色分支和其 BN 统计量保持冻结 | Adam，初始 0.001，第 60、80 轮后各乘 0.1，共 100 轮 | 验证集整牌正确数最高，平分保留较早轮次 |
| 颜色 | 加载最佳读号权重，全程冻结主干、字符头及其 BN。仅颜色训练图随机水平翻转，验证图保持原样 | SGD，初始 0.0025，动量 0.9，权重衰减 0.0005，余弦退火 120 轮，标签平滑 0.1 | 独立颜色验证集正确数最高，含第 0 轮 |

两阶段默认每批 256 块。磁盘上须有[独立颜色清单与裁图](../../data/README.md#颜色辅助训练)。上游[颜色库](https://github.com/we0091234/crnn_plate_recognition/tree/plate_color)按目录分色，需转换为项目清单并核对标签顺序。上游建议把[离线增强图](https://github.com/we0091234/crnn_plate_recognition/blob/ffa75670573179d9ac646ec39679aac77d40cf34/Text-Image-Augmentation-python-master/demo1.py)与原图混用，发布权重的比例未知。当前基线不额外生成增强图，不引入合成库。

在根目录预览，不启动训练。macOS 用 `mps`，Linux + NVIDIA GPU 用 `cuda`。

```bash
uv run --locked -m training formal --profile cnn_ctc --run cnn_ctc01 --device mps --plan
uv run --locked -m training sample --recipe baseline --ctc-upstream
```

常规训练时显式指定 `--ctc-upstream`。下列第一条串行执行两阶段。暂缺颜色库时可去掉 `--color` 只做字符阶段，这时底色输出尚未重新校准。正式训练另有[评测上限和验收预检](../../configs/README.md)。

```bash
uv run --locked -m training train --target recognition --recognizer cnn_ctc --run cnn_ctc01 \
  --ctc-upstream --recipe baseline --color --device cuda
uv run --locked -m training evaluate --run cnn_ctc01
uv run --locked -m training.benchmark all --models training/output/cnn_ctc01/models \
  --output training/output/cnn_ctc01/benchmarks
```

省略 `--ctc-upstream` 时，常规训练用 AdamW 优化 CTC，颜色仍在[第二阶段](../../color/README.md)单独训练。用 `--ctc-scratch` 可改为随机初始化。MPS 上 CTC 损失在 CPU 计算，梯度回传到 GPU。

## 输出与验证

`training/output/cnn_ctc01/recognition/` 下的 `recog_cnn_ctc.pt` 是最佳权重，`validation.json` 记录轮次、损失与验证计数。两阶段运行另存颜色训练前的 `ocr.pt`。完成独立颜色阶段后，`color.json` 记录颜色验证结果，最佳颜色头写回同一检查点。`models/recog_cnn_ctc.onnx` 输出 `characters [1,21,86]`、`colors [1,5]`。推理需同时保留 `interface.json`。

`test.json` 是项目留出集结果。分来源结果在 `benchmarks/`。训练、验证和整车标注评测默认都从原图直接校正到 168 × 48。用 `--rectification crop` 可对照先校正到 160 × 64 再缩放的效果。

[原版补读条件](../../../docs/architecture.md#原版-cnn--ctc-补读) · [模型总览](../README.md) · [CTC 回归测试](../../checks/test_cnn_ctc.py) · [SVTR-T](../svtr/README.md)
