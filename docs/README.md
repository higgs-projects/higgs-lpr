# 使用指南

[试用实拍 Demo](../README.md#实拍演示)只需 CPU，无须下载训练集。训练示例以 ClearLPR 为主线，命令都从仓库根目录执行。

## 复现一次训练

按顺序阅读，每一步都能检查自己的输出。

| 步骤 | 操作 | 完成标志 |
| --- | --- | --- |
| 1 | [下载原包并生成数据集](../training/data/README.md) | 生成 `metadata/release.json`，审计发现的训练重叠为零 |
| 2 | [查看标注格式](../training/data/FORMAT.md) | 能从识别清单定位到整车图中的第几块牌 |
| 3 | [预览采样](../training/recipes/README.md) | 确认来源、每轮抽取次数和首字分布 |
| 4 | [核对初始权重](../models/reference/README.md) | 所选模型的 SHA-256 校验通过 |
| 5 | [选择训练配置](../training/configs/README.md) | `--plan` 中的设备、权重和配方符合预期 |
| 6 | [启动训练](../training/README.md#训练与评测) | 有验证选模记录、检查点和 ONNX |
| 7 | [评测](evaluation.md) | 区分裁图读号、定位和端到端结果，能说明分母 |
| 8 | [验收和发布](../models/README.md#发布模型) | 自动验收和人工复核通过，发布目录有来源摘要 |

## 按任务查找

- **本机识别**　[单张、批量和裁图](../tests/README.md) · [推理流程](architecture.md) · [验证与排错](validation.md)
- **模型研究**　[定位](../training/detector/README.md) · [识别器对比](../training/recognition/README.md) · [无公开数据时的最小示例](../training/README.md#快速验证)
- **训练运维**　[macOS 与 Linux + NVIDIA GPU](../training/README.md) · [增强消融实验](../experiments/ocr/README.md) · [多 GPU 与远端看板](../training/linux/README.md) · [模型发布](../models/README.md)
- **采集数据**　[手机和树莓派采集、Mac 复核](collection.md) · [自采数据测试规则](../training/data/README.md#custom)

## 四端应用

[Android](../apps/android/README.md) · [iOS](../apps/ios/README.md) · [macOS](../apps/macos/README.md) · [树莓派](../apps/raspberrypi/README.md) · [共享引擎](../apps/shared/inference/README.md) · [识别设置](../apps/shared/inference/settings.md)
