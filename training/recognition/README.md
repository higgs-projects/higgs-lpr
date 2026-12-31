# 车牌识别模型

每个模型读取单块车牌，输出号码和底色。下表为项目实现的参数量，含默认颜色头。点模型名查看架构、损失、命令和产物。

| 模型与说明 | 输入，宽 × 高 | 如何读号 | 参数量 | 正式配置的字符训练 |
| --- | --- | --- | ---: | --- |
| [CNN + CTC](cnn_ctc/README.md) | 168 × 48 BGR | 21 步贪心 CTC | 180,621 | 上游主干和扩展字符头 |
| [ClearLPR](clearlpr/README.md) | 160 × 64 RGB | 8 张位置注意力图，逐位分类 | 1,162,790 | 主干、空间头和训练期辅助 CTC |
| [SVTR-T](svtr/README.md) | 168 × 48 BGR | 局部和全局混合，42 步 CTC | 4,197,755 | 迁移主干和车牌 CTC 头 |

## 网络代码与输出

| 训练参数 | PyTorch 网络 | 训练检查点 | 推理文件 |
| --- | --- | --- | --- |
| `cnn_ctc` | [CNNCTC](cnn_ctc/net.py) | `recog_cnn_ctc.pt` | `recog_cnn_ctc.onnx` |
| `clearlpr` | [ClearLPR](clearlpr/net.py) | `recog_clearlpr.pt` | `recog_clearlpr.onnx` |
| `svtr` | [SVTR](svtr/net.py) | `recog_svtr.pt` | `recog_svtr.onnx` |

原版 CNN+CTC 和 ClearLPR 的推理代码与各自的训练网络共用主干。`CNNCTCReference` 保留 78 类字表，`ClearLPRReference` 只输出号码。评测和打包时分别用 `cnn_ctc_ref` 和 `clearlpr_ref`。选择 `clearlpr` 会加载五色版。

[LPRNet](../pretrained/lprnet.py) 仅做单牌对照。SVTR-T 需先训练车牌分类头才能发布。详见[上游权重与校验](../../models/reference/README.md)。

## 训练图像增强

[采样器](../sampling/sampler.py)确定每轮图片顺序和省份拼接对象。[样本读取](../sampling/samples.py)按模型尺寸取图，拼接时同步修改号码。之后，三个模型共用[图像增强](augmentation.py)，在输入归一化前处理训练批次。

两份内置配方默认关闭下列通用增强。需要时，在自己的配方 TOML 中添加相应段落。验证和测试始终读取未增强的图片。

| 配置段 | 参数 | 效果 |
| --- | --- | --- |
| `[jitter]` | `probability`、`shift_pixels`、`corner_pixels` | 整体平移与四角扰动，单位为输入像素 |
| `[deformation]` | `segments`、`horizontal`、`vertical` | 按样本索引和轮次轮换原图、水平形变、双向形变 |
| `[blur]` | `probability` | 随机模拟运动模糊、失焦、降采样或 JPEG 压缩 |
| `[lighting]` | `probability` | 随机模拟低照度噪声、过曝或局部高光 |
| `[noise_sharpen]` | `probability` | 添加传感器噪声或锐化 |
| `[photometric]` | `probability` | 反相、灰度或颜色增益。只在字符训练阶段使用 |

增强不会改变抽样顺序。带配方的全网训练在完整断点中记录增强随机数状态，恢复后从中断的批次位置继续。

## 输入与解码

- **取图**　各模型从[识别清单](../data/README.md)关联整车图，按标注四角校正到目标尺寸。
- **文字**　[输入协议](__init__.py)定义字表和步数。项目 CTC 模型把上游 78 类扩至 86 类，先合并相邻重复再删空白。其余模型使用 83 类字表，保留相邻重复字符。
- **底色**　按黑、蓝、绿、白、黄输出。三个模型均在选定读号检查点后冻结读号路径，用独立颜色库训练各自的颜色头。

## 训练与导出

| 任务 | 入口 |
| --- | --- |
| 颜色阶段 | [冻结读号和训练五色头](../color/README.md) |
| 字符阶段 | [全网训练](train.py) · [ClearLPR 冻结特征](clearlpr/train.py) |
| 导出与发布 | [导出 ONNX](export.py)核对 PyTorch 和 ONNX 的号码与底色，保留配套 `interface.json`，再[发布模型](../../models/README.md) |

[训练指南](../README.md) · [评测口径](../../docs/evaluation.md) · [整车 Demo](../../tests/README.md)
