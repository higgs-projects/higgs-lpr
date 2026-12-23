# 车牌识别模型

每个模型读取单块车牌，输出号码和底色。下表为项目实现的参数量，含默认颜色头，单独训练的 [PTN](../geometry/README.md) 另计。点模型名查看架构、损失、命令和产物。

| 模型与说明 | 输入，宽 × 高 | 如何读号 | 参数量 | 默认训练范围 |
| --- | --- | --- | ---: | --- |
| [CNN + CTC](cnn_ctc/README.md) | 168 × 48 BGR | 21 步贪心 CTC | 180,621 | 全部 |
| [SpatialAttention](spatial_attention/README.md) | 160 × 64 RGB | 8 张位置注意力图，逐位分类 | 1,162,790 | 上下文、分类器和颜色头 |
| [SVTR-T](svtr/README.md) | 168 × 48 BGR | 局部和全局混合，42 步 CTC | 4,197,755 | 全部 |
| [TransLPRNet](translprnet/README.md) | 224 × 224 RGB | 根据图像与已读前缀逐字生成 | 4,343,848 | 全部 |

## 输入与解码

- **取图**　各模型从[识别清单](../data/README.md)关联整车图，按标注四角校正到目标尺寸。
- **文字**　[输入协议](__init__.py)定义字表和步数。项目 CTC 模型把上游 78 类扩至 86 类，先合并相邻重复再删空白。其余模型使用 83 类字表，保留相邻重复字符。
- **底色**　按黑、蓝、绿、白、黄输出。只对已标注的样本计算[加权交叉熵](layers/color.py)，类别权重与频次的 −0.42 次幂成正比。

## 训练与对照

| 任务 | 入口 |
| --- | --- |
| 常规训练 | [全网训练](train.py) · [SpatialAttention 冻结特征](spatial_attention/train.py) |
| 三种模型的训练消融 | [A–F 设计](../../experiments/ocr/README.md) · [配对训练](../../experiments/ocr/paired.py) · [按来源评测](../../experiments/ocr/scoring.py) |
| 导出与发布 | [导出 ONNX](export.py)核对 PyTorch 和 ONNX 的号码与底色，保留配套 `interface.json`，再[发布模型](../../models/README.md) |
| 端到端评测 | [推理策略消融](../../experiments/inference/README.md)固定已发布权重，单独测定位、筛选与补读的整体效果 |

[训练指南](../README.md) · [评测口径](../../docs/research.md) · [整车 Demo](../../tests/README.md)
