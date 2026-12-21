# 初始权重

检测与识别的训练起点存放在此目录。训练产生的检查点放在 `training/output/<run>/`，客户端读取[公共模型](../../models/README.md)中的 ONNX 文件。

## 检测权重来源

`detector.pt` 来自 [yolo26-plate](https://github.com/we0091234/yolo26-plate/blob/72fdaaf8b6b16115fa697f4c7f1bb101a34ae0c5/weights/yolo26s-plate-detect.pt)。[检测训练器](../detector/README.md)使用两类布局和四个角点，导出时融合卷积和归一化层。

## 识别权重来源

- `recog_spatial_attention.pt` 是基于 [ClearLPR 联合训练模型](https://github.com/SunlifeV/ClearLPR/tree/ea25fb4a07aca54c319b4c0c23a0a7d0d225f988) 微调的[空间注意力识别器](../recognition/spatial_attention/README.md)。保留视觉主干和空间注意力，微调字符上下文和分类器，增加五色分类头。论文报告中应标为项目微调版。
- `recog_cnn_ctc.pt` 对应 [plate_color 原版权重](https://github.com/we0091234/crnn_plate_recognition/blob/plate_color/saved_model/plate_rec_color.pth)。[CNN + CTC](../recognition/cnn_ctc/README.md) 加载时保留上游 78 类的索引，追加八个字符。公共目录的 86 类模型已单独训练。

| 权重 | SHA-256 |
| --- | --- |
| `detector.pt` | `edb14a054b36d3edc6dfc06f4a9f7fe78912b28504bfb5dd261576886c3aeb0f` |
| `recog_spatial_attention.pt` | `43a0f53659cbef7545dfd23a2d83b4b69899e0965f722501bd579b387cd904c9` |
| `recog_cnn_ctc.pt` | `786833c12c05aaaabf62db4e1acc94a83f72891c79ad22c1809389b26d802187` |

导出、发布和回退见[训练指南](../README.md)与[发布说明](../../models/README.md)。组件来源和许可文件见 [NOTICE](../../models/licenses/NOTICE.txt)。
