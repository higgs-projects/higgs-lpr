# 初始权重

本目录存放检测权重和下载、校验、迁移工具。识别原始权重统一存入 [models/reference](../../models/reference/README.md)。训练产生的检查点放在 `training/output/<run>/`，客户端读取[公共模型](../../models/README.md)中的 ONNX 文件。

## 检测权重来源

`detector.pt` 来自 [yolo26-plate](https://github.com/we0091234/yolo26-plate/blob/72fdaaf8b6b16115fa697f4c7f1bb101a34ae0c5/weights/yolo26s-plate-detect.pt)。[检测训练器](../detector/README.md)使用两类布局和四个角点，导出时融合卷积和归一化层。

## 识别权重来源

运行 `uv run --locked -m training.pretrained` 补齐缺失文件，追加 `--check` 仅离线核验。LPRNet 单牌对照和 SVTR-T 中文主干迁移见[使用说明](../../models/reference/README.md#使用)。

- `recog_clearlpr.pt` 是 [ClearLPR 官方 best.pt](https://github.com/SunlifeV/ClearLPR/blob/ea25fb4a07aca54c319b4c0c23a0a7d0d225f988/runs/ccpd_cblprd_spatial_auxctc_20261217-222454/weights/best.pt)。[加载器](../recognition/clearlpr/net.py)校验字表，加载卷积主干和空间读号头，忽略辅助 CTC 分支。五色头在训练时随机初始化。原版读号对照使用 `--recognizer clearlpr_ref`。
- `recog_cnn_ctc.pt` 对应 [plate_color 原版权重](https://github.com/we0091234/crnn_plate_recognition/blob/plate_color/saved_model/plate_rec_color.pth)。[CNN + CTC](../recognition/cnn_ctc/README.md) 加载时保留上游 78 类的索引，追加八个字符。公共目录的 86 类模型已单独训练。

| 权重 | SHA-256 |
| --- | --- |
| `detector.pt` | `edb14a054b36d3edc6dfc06f4a9f7fe78912b28504bfb5dd261576886c3aeb0f` |
| `recog_clearlpr.pt` | `5d3e5aeee31e4901102b823f178d9d764290822bd34d7fe838bbe27106db3abe` |
| `recog_cnn_ctc.pt` | `786833c12c05aaaabf62db4e1acc94a83f72891c79ad22c1809389b26d802187` |

导出、发布和回退见[训练指南](../README.md)与[发布说明](../../models/README.md)。组件来源和许可文件见 [NOTICE](../../models/licenses/NOTICE.txt)。
