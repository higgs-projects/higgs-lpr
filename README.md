![Higgs LPR · 中国车牌离线识别](docs/demo.png)

**Higgs LPR** 在 Android、iPhone 和 Mac 上离线识别中国车牌，读出**号码、底色和单双层布局**。手机默认在四帧内三次读到同一号码后，用更高分辨率复核。Mac 版支持多选图片、批量扫描文件夹、按号码搜索和导出 CSV。

**[从零开始与文档导航](docs/README.md)**　·　[不下载数据集跑通训练](training/README.md#快速验证)　·　[第一次做对照实验](experiments/README.md#第一个对照实验)

[Android](apps/android/README.md)　·　[iOS](apps/ios/README.md)　·　[macOS 批量识别](apps/macos/README.md)　·　[树莓派车载采集](apps/raspberrypi/README.md)　·　[训练指南](training/README.md)　·　[模型发布](models/README.md)　·　[评测方法](docs/research.md)

## 实拍演示

<table>
<tr>
<td width="220"><a href="tests/samples/ccpd-green.jpg"><img src="tests/samples/ccpd-green.jpg" width="210" alt="CCPD-Green 实拍原图，单层新能源车牌"></a></td>
<td valign="middle">

### 皖AD45889 · 绿牌 · 单层

| 识别器 | 读号结果 | 字符均分 |
| --- | --- | ---: |
| SpatialAttention | 皖AD45889 | 0.986 |
| CNN + CTC | 皖AD45889 | 0.994 |

两种模型共用 YOLO26s Pose 检出的四角，检测分为 0.943。两个读号结果均与标注一致。

[CCPD-Green 实拍原图](tests/samples/ccpd-green.jpg) · [样本来源](tests/README.md#实拍样本) · [MIT 许可](tests/samples/CCPD-LICENSE.txt)

</td>
</tr>
</table>

安装 [uv](https://docs.astral.sh/uv/) 后，运行以下命令即可识别上图。仓库已包含 ONNX 权重，无需下载数据集或安装 PyTorch。

```bash
git clone https://github.com/higgs-projects/higgs-lpr.git
cd higgs-lpr
uv run --locked --no-group train -m tests.demo
```

识别自己的整车照片时，在命令末尾加上图片路径。输入已裁好的车牌时再加 `--crop`。

手机默认采集拍照和相册识别的照片，包括漏检和错读。Mac 支持从识别列表单张或批量选图，与手机样本一起[复核并导入自采测试集](docs/collection.md)。

## 同一张照片，换个模型读

[YOLO26s Pose](training/detector/README.md) 先定位四角，把斜拍的车牌校正为矩形。手机和 Mac 都能切换以下四款识别器。原版 ClearLPR 只读号码，其余三款还支持黑、蓝、绿、白、黄五种底色。

| 手机与 Mac 共用的识别器 | 识别方式 | 识别权重 |
| --- | --- | ---: |
| [SpatialAttention](training/recognition/spatial_attention/README.md) · 默认 | 每个字符位置独立选字，保留相邻重复数字 | 4.66 MB |
| [CNN + CTC](training/recognition/cnn_ctc/README.md) · 轻量 | 先合并相邻重复，再去掉空白 `#`，如 `8#88` → `88` | 0.73 MB |
| [原版 CNN + CTC](models/reference/we0091234/) | 78 类字表，双层车牌先拆行再横向拼接 | 0.72 MB |
| [原版 ClearLPR](models/reference/SunlifeV/) | 一次读出八个字符位置，双层牌直接读整牌 | 4.63 MB |

```bash
uv run --locked --no-group train -m tests.demo --recognizer cnn_ctc
```

点顶部模型名即可切换。[Mac 版](apps/macos/README.md#识别模型)另含 SVTR-T 和 TransLPRNet。六款识别器共用一个 39.16 MB 的检测器。

## 训练与评测

先选训练机器。数据和 `training/output/` 都放在运行训练的机器上。**只在 Mac 查看 Linux 进度时，直接[连接远端看板](experiments/linux/README.md#在-mac-查看远端看板)**，无需启动本地训练或监控。

| 运行位置 | 启动训练 | 查看进度 |
| --- | --- | --- |
| Mac · Apple Silicon | [MPS 单模型训练](training/README.md#mac-本地训练) · [后台实验队列](experiments/ocr/spatial_attention/context/README.md#mac-后台队列) | [本地看板](training/README.md#训练看板) · `8765` |
| Linux · NVIDIA | [CUDA 单模型训练](experiments/linux/README.md#单模型训练) · [双卡实验队列](experiments/linux/README.md#双卡实验队列) | [远端看板](experiments/linux/README.md#在-mac-查看远端看板) · `18765` |

| 想做什么 | 入口 |
| --- | --- |
| 准备训练 | [准备数据](training/data/README.md) → [选择采样配方](training/recipes/README.md) → [选择模型](training/README.md#选择模型) |
| 比较模型能否读对整块车牌 | [识别模型训练消融](experiments/ocr/README.md) · 固定评测裁图，对比三种模型的 A–F 组 |
| 将候选权重交付应用 | [正式训练或复用实验权重](training/configs/README.md) → 自动验收 → 真机复核 → 人工发布 |
| 判断扩框或补读是否值得开启 | [推理策略消融](experiments/inference/README.md) · 固定权重，比较整车识别的救回、误伤和耗时 |
| 排查某张照片为何读错 | [系统架构](docs/architecture.md) · [识别设置](apps/shared/inference/settings.md) · [验证与排错](docs/validation.md) |

[实验指南](experiments/README.md) · [模型原理](training/recognition/README.md) · [Python Demo 与测速](tests/README.md) · [权重来源](training/pretrained/README.md) · [项目许可](LICENSE) · [第三方许可](models/licenses/NOTICE.txt)
