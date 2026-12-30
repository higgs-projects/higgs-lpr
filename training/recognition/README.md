# 车牌识别模型

每个模型读取单块车牌，输出号码和底色。下表为项目实现的参数量，含默认颜色头。点模型名查看架构、损失、命令和产物。

| 模型与说明 | 输入，宽 × 高 | 如何读号 | 参数量 | 默认训练范围 |
| --- | --- | --- | ---: | --- |
| [CNN + CTC](cnn_ctc/README.md) | 168 × 48 BGR | 21 步贪心 CTC | 180,621 | 全部 |
| [ClearLPR](clearlpr/README.md) | 160 × 64 RGB | 8 张位置注意力图，逐位分类 | 1,162,790 | 上下文、分类器和颜色头 |
| [SVTR-T](svtr/README.md) | 168 × 48 BGR | 局部和全局混合，42 步 CTC | 4,197,755 | 全部 |

## 网络代码与输出

| 训练参数 | PyTorch 网络 | 训练检查点 | 推理文件 |
| --- | --- | --- | --- |
| `cnn_ctc` | [CNNCTC](cnn_ctc/net.py) | `recog_cnn_ctc.pt` | `recog_cnn_ctc.onnx` |
| `clearlpr` | [ClearLPR](clearlpr/net.py) | `recog_clearlpr.pt` | `recog_clearlpr.onnx` |
| `svtr` | [SVTR](svtr/net.py) | `recog_svtr.pt` | `recog_svtr.onnx` |

原版 CNN+CTC 和 ClearLPR 的推理代码与各自的训练网络共用主干。`CNNCTCReference` 保留 78 类字表，`ClearLPRReference` 只输出号码。评测和打包时分别用 `cnn_ctc_ref` 和 `clearlpr_ref`。选择 `clearlpr` 会加载五色版。

[LPRNet](../pretrained/lprnet.py) 仅做单牌对照。SVTR-T 需先训练车牌分类头才能发布。详见[上游权重与校验](../../models/reference/README.md)。

## 输入与解码

- **取图**　各模型从[识别清单](../data/README.md)关联整车图，按标注四角校正到目标尺寸。
- **文字**　[输入协议](__init__.py)定义字表和步数。项目 CTC 模型把上游 78 类扩至 86 类，先合并相邻重复再删空白。其余模型使用 83 类字表，保留相邻重复字符。
- **底色**　按黑、蓝、绿、白、黄输出。只对已标注的样本计算[加权交叉熵](layers/color.py)，类别权重与频次的 −0.42 次幂成正比。

## 训练与导出

| 任务 | 入口 |
| --- | --- |
| 常规训练 | [全网训练](train.py) · [ClearLPR 冻结特征](clearlpr/train.py) |
| 导出与发布 | [导出 ONNX](export.py)核对 PyTorch 和 ONNX 的号码与底色，保留配套 `interface.json`，再[发布模型](../../models/README.md) |

[训练指南](../README.md) · [评测口径](../../docs/research.md) · [整车 Demo](../../tests/README.md)
