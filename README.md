![Higgs LPR · 中国车牌离线识别](docs/demo.png)

**Higgs LPR** 从一张整车照片里找到车牌，读出号码、底色和单双层。识别在设备上完成。

[第一次使用](docs/README.md) · [训练模型](training/README.md) · [99.5% 研究路线与实验脚本](experiments/README.md) · [安装应用](docs/README.md#四端应用)

## 实拍演示

<table>
<tr>
<td width="220"><a href="tests/samples/ccpd-green.jpg"><img src="tests/samples/ccpd-green.jpg" width="210" alt="CCPD-Green 实拍原图，单层新能源车牌"></a></td>
<td valign="middle">

### 皖AD45889 · 绿牌 · 单层

这张照片来自 CCPD-Green。SpatialAttention 和 CNN + CTC 都读对了。

[查看原图](tests/samples/ccpd-green.jpg) · [样本来源与许可](tests/README.md#实拍样本)

</td>
</tr>
</table>

在项目根目录运行这条命令，就能识别上图。模型已随仓库提供。

```bash
uv run --locked --no-group train -m tests.demo
```

还没有代码？[从下载项目开始](docs/README.md#第一次运行)。想换自己的照片？[看单张和批量识别示例](tests/README.md#单张批量与裁图)。

## 在哪里用

- [Android](apps/android/README.md) 和 [iOS](apps/ios/README.md) 支持连续扫描。拍照和相册识别默认会保存采集样本，包括没读出来的照片。
- [Mac](apps/macos/README.md) 可以批量识别文件夹、导出 CSV，也可以[复核采集照片](docs/collection.md)。
- [树莓派](apps/raspberrypi/README.md) 负责车载采集。用手机浏览器就能查看和导出记录。

<details>
<summary>手机和 Mac 可以换哪些模型？</summary>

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

</details>

## 训练与评测

第一次训练，用 [12 张合成图试跑](training/README.md#快速验证)。已有数据集，直接选 [Mac 本机训练](training/README.md#mac-本地训练) 或 [Linux GPU 训练](experiments/linux/README.md)。训练在服务器上跑时，Mac 只需[打开远端看板](experiments/linux/README.md#在-mac-查看远端看板)。

[全部文档](docs/README.md#文档索引) · [项目许可](LICENSE) · [第三方许可](models/licenses/NOTICE.txt)
