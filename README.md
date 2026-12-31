![Higgs LPR · 中国车牌离线识别](docs/demo.png)

# Higgs LPR

从整车照片中定位中国车牌，读出号码、底色和单双层。可在手机、Mac 和树莓派离线运行，也可以用自己的训练配置复现检测、识别和评测流程。

[运行 Demo](#实拍演示) · [准备数据](training/data/README.md) · [训练模型](training/README.md) · [评测](docs/evaluation.md) · [全部文档](docs/README.md)

## 实拍演示

<table>
<tr>
<td width="230"><a href="tests/samples/ccpd-green.jpg"><img src="tests/samples/ccpd-green.jpg" width="220" alt="CCPD-Green 整车实拍样本"></a></td>
<td><strong>皖AD45889 · 绿牌 · 单层</strong><br>使用仓库自带的 YOLO26s Pose 和 ClearLPR，在 CPU 上即可复现。<br><a href="tests/README.md#实拍样本">样本来源与许可</a></td>
</tr>
</table>

安装 Git 和 [uv](https://docs.astral.sh/uv/)，在终端运行以下命令。已有代码时在项目根目录执行最后一行。

```bash
git clone https://github.com/higgs-projects/higgs-lpr.git
cd higgs-lpr
uv run --locked --no-group train -m tests.demo
```

[换自己的照片、批量识别或切换模型](tests/README.md#单张批量与裁图)

## 工作原理

```mermaid
flowchart LR
    A[整车图] --> B[YOLO26s Pose]
    B --> C[四角透视校正]
    C --> D[识别号码与底色]
    D --> E[应用显示与复核]
    F[已有车牌裁图] --> D
```

| 模型 | 用途 | 仓库提供的起点 |
| --- | --- | --- |
| [YOLO26s Pose](training/detector/README.md) | 定位四角和单双层 | 上游车牌检测权重及直接导出的 ONNX |
| [ClearLPR](training/recognition/clearlpr/README.md) | 默认识别器，逐位置读号 | 原版读号权重及已发布的五色版 |
| [CNN + CTC](training/recognition/cnn_ctc/README.md) | 轻量序列识别 | 原版号码与颜色权重及已发布版本 |
| [SVTR-T](training/recognition/svtr/README.md) | 局部与全局视觉特征建模 | 正式配置迁移 PaddleOCR 中文主干，重训车牌分类头 |
| [LPRNet](models/reference/README.md) | 单牌识别对照 | 可选下载，仅供研究 |

[系统架构](docs/architecture.md) · [四端共享 C++ 引擎](apps/shared/inference/README.md) · [模型规格与参数量](training/recognition/README.md)

## 在哪里用

- [Android](apps/android/README.md) 和 [iOS](apps/ios/README.md) 支持相册、拍照和连续扫描。相册与拍照默认保存采集样本。
- [macOS](apps/macos/README.md) 支持批量识别、导出 CSV 和[逐牌复核](docs/collection.md)。
- [树莓派](apps/raspberrypi/README.md) 支持车载采集、循环录像和手机浏览器管理。

## 训练与评测

CCPD2019、CCPD2020 和 CRPD 提供整车图。CBLPRD 提供合成车牌裁图，只补充识别任务。自采 `custom` 只用于测试。

[下载与建库](training/data/README.md) → [标注格式](training/data/FORMAT.md) → [采样配方](training/recipes/README.md) → [初始权重](models/reference/README.md) → [训练配置](training/configs/README.md) → [增强实验](experiments/ocr/README.md) → [评测](docs/evaluation.md) → [验收与发布](models/README.md#发布模型)

研究目标是实拍车牌的**单模型整牌全对率白天 ≥99.5%、夜晚 ≥98.5%**。目标值和实测成绩分开报告，整车端到端评测还要计入漏检。

[项目许可](LICENSE) · [上游模型与第三方许可](models/licenses/NOTICE.txt)
