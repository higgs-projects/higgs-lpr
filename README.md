![Higgs LPR · 中国车牌离线识别](docs/demo.png)

**Higgs LPR** 在 Android 和 iPhone 上离线识别中国车牌，读出**号码、底色和单双层布局**。相机连续三帧读到相同号码后，再用更高分辨率复核。一张照片里有多辆车时，可以逐块查看、修正和复制号码。

[Android 构建](android/README.md)　·　[iOS 构建](ios/README.md)　·　[训练指南](training/README.md)　·　[模型发布](models/README.md)　·　[评测方法](docs/research.md)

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

## 同一张照片，换个模型读

[YOLO26s Pose](training/detector/README.md) 先定位四角，把斜拍的车牌校正为矩形。识别器从整块车牌同时读取号码和底色，支持黑、蓝、绿、白、黄五色。

| 仓库自带识别器 | 如何读出连续的 `88` | 识别权重 |
| --- | --- | ---: |
| [SpatialAttention](training/recognition/spatial_attention/README.md) · 默认 | 每个字符位置独立选字，保留相邻重复数字 | 4.66 MB |
| [CNN + CTC](training/recognition/cnn_ctc/README.md) · 轻量 | 先合并相邻重复，再去掉空白 `#`，如 `8#88` → `88` | 0.73 MB |

```bash
uv run --locked --no-group train -m tests.demo --recognizer cnn_ctc
```

两个识别器共用 39.16 MB 的检测器。修改 [models/selection.json](models/selection.json) 可统一切换 Python、Android 和 iOS 的默认识别器。手机默认只打包一个检测器和一个识别器。

## 训练与评测

- **并行训练**　[配置数据集](training/data/README.md)后，可在 Apple Silicon 上用 MPS 同时训练检测器和识别器，按验证集表现选模并导出 ONNX。
- **架构对照**　[SVTR-T](training/recognition/svtr/README.md) 用局部和全局注意力读牌，[TransLPRNet](training/recognition/translprnet/README.md) 逐字解码，可搭配 [PTN](training/geometry/README.md) 研究透视校正。[双尺度 Transformer](training/recognition/dual_scale_transformer/README.md) 用高分辨率裁图研究易混字符。
- **分来源评测**　CCPD2019、CCPD2020、CRPD、CLPD 和 CBLPRD-330k 分别统计[整牌全对率](training/data/README.md#分来源评测)。[对比标注四角和检测四角](docs/validation.md)，区分定位偏差和字符误读。

[系统架构](docs/architecture.md)　·　[Python Demo 与测速](tests/README.md)　·　[双端重放](docs/validation.md#双端重放)　·　[权重来源](training/pretrained/README.md)　·　[项目许可](LICENSE)　·　[第三方许可](models/licenses/NOTICE.txt)
