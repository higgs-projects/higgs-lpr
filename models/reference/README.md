# 检测与识别初始权重

按上游作者归档。原始权重用于复现实验，应用只打包已登记的 ONNX 和接口文件。

| 来源 | 原始权重 | 用途 |
| --- | --- | --- |
| [we0091234 · YOLO26s Pose](we0091234/pose26/source.json) | `pose26.pt` | 车牌定位初始权重。同目录的 `pose26.onnx` 直接从该权重导出，未在本项目微调 |
| [SunlifeV · ClearLPR](SunlifeV/source.json) | `recog_clearlpr.pt` | `clearlpr` 微调起点。原版 ONNX 用 `clearlpr_ref` 评测 |
| [we0091234 · plate_color](we0091234/source.json) | `recog_cnn_ctc.pt` | `cnn_ctc` 微调起点。原版 ONNX 用 `cnn_ctc_ref` 评测 |
| [sirius-ai · LPRNet](sirius-ai/source.json) | `recog_lprnet.pth` | 第三方 PyTorch 实现，94 × 24 输入，68 类字表，单牌读号对照 |
| [PaddleOCR · SVTR-Tiny](PaddleOCR/source.json) | `svtr_t_ch.tar` | 通用中文文字识别模型。迁移视觉主干后训练车牌字符头和颜色头 |

LPRNet 和 plate_color 都使用 CTC，但网络结构、输入尺寸、字表和空白索引不同。两者的权重不能互换。

## 准备和核验

在项目根目录运行。YOLO26s Pose、ClearLPR 和 plate_color 随仓库提供。LPRNet 与 SVTR-T 按需下载到本机，下载器仅补缺失文件，摘要不符会报错。

```bash
# 只核验随仓库提供的三份权重
uv run --locked -m training.pretrained --check --model detector --model clearlpr --model cnn_ctc

# 可选，补齐其余两份，再离线核验全部五份
uv run --locked -m training.pretrained --model lprnet --model svtr
uv run --locked -m training.pretrained --check
```

省略 `--model` 会选择全部。下载地址和 SHA-256 见[权重清单](../../training/pretrained/__init__.py)，许可见 [NOTICE](../licenses/NOTICE.txt)。

## 使用

- **原版对照**　用 `clearlpr_ref`、`cnn_ctc_ref` [按来源评测](../../docs/evaluation.md#分来源评测)。训练用 `clearlpr` 或 `cnn_ctc`，自动加载对应的原始权重。
- **LPRNet 单牌对照**　运行 `uv run --locked -m training.pretrained.lprnet /path/to/plate.jpg`，输入已裁好的车牌。
- **SVTR-T 主干迁移**　运行 `uv run --locked -m training.pretrained.svtr` 生成 `training/pretrained/transfer/recog_svtr.pt`。按[正式配置](../../training/configs/README.md)或[命令行](../../training/recognition/svtr/README.md#训练与评测)显式加载。迁移后还需训练车牌字表和颜色头。正式配置要求加载迁移文件，普通 `train` 未传入权重时才随机初始化。

## 检测权重来源

[`pose26.pt`](we0091234/pose26/source.json) 来自 [yolo26-plate](https://github.com/we0091234/yolo26-plate/blob/72fdaaf8b6b16115fa697f4c7f1bb101a34ae0c5/weights/yolo26s-plate-detect.pt)。[检测训练器](../../training/detector/README.md)使用两类布局和四个角点，导出时融合卷积和归一化层。

## 识别权重来源

- `recog_clearlpr.pt` 是 [ClearLPR 官方 best.pt](https://github.com/SunlifeV/ClearLPR/blob/ea25fb4a07aca54c319b4c0c23a0a7d0d225f988/runs/ccpd_cblprd_spatial_auxctc_20261217-222454/weights/best.pt)。[加载器](../../training/recognition/clearlpr/net.py)校验字表，加载卷积主干和空间读号头，[正式微调](../../training/recognition/clearlpr/auxiliary.py)另行加载训练专用辅助 CTC，导出时移除。项目新增的五色头在第二阶段单独训练。原版读号对照使用 `--recognizer clearlpr_ref`。
- `recog_cnn_ctc.pt` 对应 [plate_color 原版权重](https://github.com/we0091234/crnn_plate_recognition/blob/plate_color/saved_model/plate_rec_color.pth)。[CNN + CTC](../../training/recognition/cnn_ctc/README.md) 加载时保留上游 78 类的索引，追加八个字符。公共目录的 86 类模型已单独训练。
