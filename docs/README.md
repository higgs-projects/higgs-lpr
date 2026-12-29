# 从零开始

[返回项目首页](../README.md)

第一次使用，先跑一张照片。要研究模型，接着用 12 张合成图走通训练流程，再准备实拍数据。只想运行应用，可以直接跳到[四端应用](#四端应用)。

## 第一次运行

安装 Git 和 [uv](https://docs.astral.sh/uv/)，项目使用 Python 3.12。在终端执行以下命令，后续示例默认从仓库根目录运行。

```bash
git clone https://github.com/higgs-projects/higgs-lpr.git
cd higgs-lpr
uv run --locked --no-group train -m tests.demo
```

预期读到 **皖AD45889，绿牌，单层**。示例图片和 ONNX 权重随仓库提供。换照片或识别器见 [Python Demo](../tests/README.md)，了解定位、裁牌和读号见[系统架构](architecture.md)。

## 从训练到发布

| 步骤 | 操作 | 完成标志 |
| --- | --- | --- |
| 1. 验证环境 | [CPU 小样本训练](../training/README.md#快速验证)，无需外部数据或 GPU | 生成 ONNX 和 `test.json` |
| 2. 准备实拍数据 | [从原包建库](../training/data/README.md#从原包建库)或接入[已有共享库](../training/data/README.md#配置与校验)，核对[标注格式](../training/data/FORMAT.md) | 核对 train、val、test 数量和评测隔离结果 |
| 3. 选择训练方式 | [基础采样配方](../training/recipes/README.md) → [Mac MPS](../training/README.md#mac-本地训练) 或 [Linux CUDA](../experiments/linux/README.md#单模型训练) | `training/output/<run>/` 下有配置、验证记录和权重 |
| 4. 验证研究假设 | [实验指南](../experiments/README.md) → [首次对照](../experiments/README.md#第一个对照实验) → [评测方法](research.md) | 用[实验记录模板](experiment-template.md)记录数据版本、分母、误伤和结论 |
| 5. 发布候选模型 | [正式训练与验收](../training/configs/README.md) → [真机验证](validation.md) → [公共模型目录](../models/README.md) | 人工确认后更新端侧资源 |

**数据边界**　Git 包含源码、配置、[预训练权重](../training/pretrained/README.md)和应用模型。共享数据集、历史实验断点及逐牌结果留在训练机器上。文档中的 `training/output/…` 是本地路径。新实验使用新运行名，旧实验先核对[前置产物](../experiments/README.md#专项实验需要什么)。

## 模型与实验

| 研究对象 | 网络与训练 | 实验与结果解读 |
| --- | --- | --- |
| 定位和校正 | [YOLO26s Pose](../training/detector/README.md) · [PTN](../training/geometry/README.md) | [推理策略消融](../experiments/inference/README.md) · [历史回放](../experiments/inference/results.md) · [Python 与 C++ 对照](../experiments/inference/backend-comparison.md) |
| CNN + CTC | [网络结构](../training/recognition/cnn_ctc/README.md) | [原版与微调](../experiments/ocr/cnn_ctc/README.md) |
| SpatialAttention | [网络结构](../training/recognition/spatial_attention/README.md) | [长度与重复字符](../experiments/ocr/spatial_attention/README.md) · [逐层解冻](../experiments/ocr/spatial_attention/vision/README.md) · [省份首字](../experiments/ocr/spatial_attention/province/README.md) · [字符上下文](../experiments/ocr/spatial_attention/context/README.md) |
| SVTR-T | [网络结构](../training/recognition/svtr/README.md) | [CTC 诊断](../experiments/ocr/svtr/README.md) |
| TransLPRNet | [编码器、解码器与 PTN](../training/recognition/translprnet/README.md) | 单独训练，未纳入三模型 A–F |
| 跨模型比较 | [识别器总览](../training/recognition/README.md) · [消融配方](../training/recipes/ablation/README.md) | [三模型 A–F](../experiments/ocr/README.md) · [清晰度与昼夜分级](../experiments/ocr/quality/README.md) |

## 四端应用

[Android](../apps/android/README.md) · [iOS](../apps/ios/README.md) · [macOS](../apps/macos/README.md) · [树莓派](../apps/raspberrypi/README.md)

四端使用[共享 C++ 引擎](../apps/shared/inference/README.md)和[识别设置](../apps/shared/inference/settings.md)。用手机或树莓派采集后，在 Mac 上[逐牌复核并导入 custom](collection.md)。自采数据默认用于独立测试。
