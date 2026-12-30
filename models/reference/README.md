# 原版识别权重

每个来源一个目录。原始权重用于复现实验，应用只打包已登记的 ONNX 和接口文件。

| 来源 | 原始权重 | 用途 |
| --- | --- | --- |
| [SunlifeV · ClearLPR](SunlifeV/source.json) | `recog_clearlpr.pt` | `clearlpr` 微调起点。原版 ONNX 用 `clearlpr_ref` 评测 |
| [we0091234 · plate_color](we0091234/source.json) | `recog_cnn_ctc.pt` | `cnn_ctc` 微调起点。原版 ONNX 用 `cnn_ctc_ref` 评测 |
| [sirius-ai · LPRNet](sirius-ai/source.json) | `recog_lprnet.pth` | 第三方 PyTorch 实现，94 × 24 输入，68 类字表，单牌读号对照 |
| [PaddleOCR · SVTR-Tiny](PaddleOCR/source.json) | `svtr_t_ch.tar` | 通用中文文字识别模型。迁移视觉主干后训练车牌字符头和颜色头 |

LPRNet 和 plate_color 都使用 CTC，但网络结构、输入尺寸、字表和空白索引不同。两者的权重不能互换。

## 准备和核验

在项目根目录运行。ClearLPR 和 plate_color 随仓库提供。LPRNet 与 SVTR-T 按需下载到本机，下载器仅补缺失文件，摘要不符会报错。

```bash
uv run --locked -m training.pretrained --model lprnet --model svtr
uv run --locked -m training.pretrained --check
```

核验命令还会检查 YOLO 检测权重。下载地址和 SHA-256 见[权重清单](../../training/pretrained/__init__.py)。

## 使用

- LPRNet 只接收裁好的车牌图。运行 `uv run --locked -m training.pretrained.lprnet /path/to/plate.jpg`。
- ClearLPR 与 plate_color 可直接[按来源评测](../../training/data/README.md#分来源评测)。
- SVTR-T 先运行 `uv run --locked -m training.pretrained.svtr`，再按[训练说明](../../training/recognition/svtr/README.md#训练与评测)显式指定迁移权重。重复转换保留已有文件。仅位置编码的双三次插值允许绝对误差不超过 `1e-6`，其余参数逐项核对。迁移得到的模型尚未学会车牌字表，不能作为车牌准确率基线。
