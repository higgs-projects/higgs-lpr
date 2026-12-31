# 只训练车牌底色

[字符训练](../recognition/README.md)按验证集整牌正确数选模，同分保留较早轮次。[颜色训练器](train.py)重新加载最佳检查点，冻结主干、字符头和它们的归一化统计量，只更新当前模型的五色分类头。部署仍是一份检测 ONNX 和一份识别 ONNX。三个识别器共用训练流程，各自学习颜色权重。

| 模型 | 冻结后提取的特征 | 颜色训练与选模 |
| --- | --- | --- |
| CNN+CTC 正式配置 | 128 × 5 × 20 卷积特征，保留上游颜色头 | 参考 [plate_color](https://github.com/we0091234/crnn_plate_recognition/tree/plate_color)，原图和水平翻转图分别提特征，逐轮随机选朝向。SGD 0.0025，标签平滑 0.1，按验证正确数选模 |
| ClearLPR | 128 维主干均值和 12 维 RGB 统计 | 新增分类头，AdamW 0.003，按宏平均召回率选模，同分看正确数 |
| SVTR-T | 42 个时间步的均值，256 维 | 新增线性分类头，同 ClearLPR |

全部模式使用余弦退火并保留第 0 轮对照。CNN+CTC 省略 `--ctc-upstream` 时也用 AdamW。AdamW 模式用类别频次的 −0.42 次幂加权。验证始终用未翻转的图。

## 准备颜色库

[数据配置](../datasets.toml)的 `tasks.color` 默认优先使用 `$PLATE_ROOT/manifests/color`，没有时读取[导入](../data/README.md#可选的-openits-与颜色库)的 `datasets/plate_color`。原包沿用作者的 train 和 val 分区，同一分区按图片摘要去重并跳过短边不足 10 像素的图片。原包没有完整车牌号码，无法核验同号异图。库中分别放 `train/labels.jsonl` 和 `val/labels.jsonl`，图片路径相对各自清单。每行是一张单牌裁图，`kind` 为 `color`，仅含一个标注，例如 `"plates":[{"number":null,"corners":null,"color":"蓝"}]`。有号码时可用 [number_id](../data/manifest.py) 生成 `number_sha256` 放在该标注中，用于隔离同号样本。完整字段见[清单校验](../data/manifest.py)。

颜色标签按黑、蓝、绿、白、黄排列。使用独立清单，避免 OCR 变色增强污染标签。正式配置要求两个分区在隔离后都覆盖五色。未准备颜色库时，可单跑字符实验。测试集和 custom 不参与训练或选模。

## 运行

从仓库根目录执行。正式配置已包含两阶段，普通 `train` 命令需显式加 `--color`。它也接受颜色库根路径。下面两种方式任选其一，Linux + NVIDIA GPU 将 `mps` 换成 `cuda`。

```bash
# 一次完成字符微调、颜色训练和合并导出
uv run --locked -m training train --target recognition --recognizer clearlpr --run clear-both \
  --recipe balanced --full-network --clearlpr-aux-ctc --device mps \
  --recognition-epochs 15 --recognition-batch 32 --color --color-epochs 15

# 已有字符检查点时，只训练其颜色头，写入新运行目录
uv run --locked -m training train --target recognition --recognizer clearlpr --run clear-color \
  --recognition-weights training/output/clear-both/recognition/ocr.pt \
  --color-only --color-epochs 15 --recognition-batch 32 --device mps
```

`--color-only` 不使用 OCR 采样配方。换模型时，指定对应的 `--recognizer` 和已完成字符训练的检查点。CNN+CTC 复用上游设置时另加 `--ctc-upstream`。SVTR-T 的主干迁移文件尚未学过车牌号码，不能直接当成读号成品。

## 核对结果

两阶段运行在 `training/output/<run>/recognition/` 保存颜色训练前的 `ocr.pt`、字符报告 `validation.json` 和颜色报告 `color.json`。独立颜色任务直接读取已有字符权重。合并前重新加载候选检查点，逐项比较全部非颜色参数及缓冲区，变化时停止导出。合并成功后 `ocr_unchanged` 为真，`selected` 指向选中的颜色轮次，混淆矩阵行是真值，列是预测。

最终检查点为 `recog_<模型>.pt`。[导出器](../recognition/export.py)在 `models/` 写入同名 ONNX 和 `interface.json`，用固定输入对照 PyTorch 与 ONNX 的 `characters` 和 `colors` 两个输出。只跑字符实验的导出标记 `color_ready=false`，Python 评测跳过底色。正式发布使用完成两个阶段的同一运行。
