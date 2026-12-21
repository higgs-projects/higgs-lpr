# 双尺度 Transformer · 高分辨率车牌识别

[网络](net.py)从整车原图的同一组四角提取两种视图。低分辨率图提供字符位置，高分辨率图保留细小笔画。两路共享卷积主干，几何增强保持一致。

```mermaid
flowchart LR
    S["160 × 64"] --> A["主干提取特征"]
    A --> Q["8 个字符位置"]
    A --> C["底色分类"]
    Q --> H["辅助读号"]
    Q --> T["Transformer 解码器"]
    L["320 × 128"] --> B["同一主干提取特征"]
    B --> V["4 × 20 个局部特征"]
    V --> T
    T --> P["主读号"]
```

低分辨率分支另接[五色分类头](../layers/color.py)。解码器有 5 层、12 个注意力头，特征宽度 384。每层先在字符间做自注意力，再用交叉注意力读取 80 个局部特征。默认 11,732,861 个参数，纯读号对照为 11,723,512 个。

## 两种分辨率如何协作

用 [四角采样](data.py)从整车原图分别生成两张 RGB 裁图，输入归一化为 `像素 / 127.5 − 1`。从低分辨率图放大无法恢复被采样丢掉的笔画。只有独立裁图时，两路都从现有裁图缩放，这种输入不包含额外原图信息。

| 部件 | 特征形状，省略批次 | 参数量 |
| --- | --- | ---: |
| 共享卷积主干 | 小图 `128 × 8 × 40`，大图 `128 × 16 × 80` | 846,108 |
| 空间注意力与辅助分类 | `8 × 128` 位置向量与 `8 × 83` 字符分数 | 305,417 |
| 视觉特征池化 | `80 × 256` | 0 |
| Transformer 解码器 | `8 × 384` 查询，输出 `8 × 83` | 10,571,987 |
| 五色分类 | `140 → 64 → 5` | 9,349 |

**位置先验。** [空间注意力](../spatial_attention/README.md)在小图特征上为八个位置并行提取字符向量。每个向量经线性映射后加上对应的可学习查询。训练时随机丢弃一部分查询中的小图特征，促使解码器也利用大图信息。

**局部证据。** 大图特征按 4 × 4 区域分别做平均池化与最大池化。前者保留区域整体响应，后者保留局部峰值。拼接后得到 4 × 20 个 256 维向量，再投影到 384 维并加入位置编码。

**并行解码。** 每层先做八个位置间的自注意力，再将这些位置作为查询，从 80 个局部向量中读取笔画信息。交叉注意力在原始分数上增加水平位置偏置

$$
b_{ij}=-\frac12\left(\frac{x_j-(i+0.5)/7.5}{0.112}\right)^2,\quad i=0,\ldots,7.
$$

$x_j$ 是局部特征所在列的归一化中心。这个偏置倾向于按从左到右的顺序阅读，同时允许查询关注其他列。每层再经过 384 → 1152 → 384 的前馈网络。输出并行取最高分，移除空白补位。与 [TransLPRNet](../translprnet/README.md) 的逐字生成相比，两个模型对字符间依赖采用不同的建模方式。

八个查询没有硬编码真实车牌长度或省份。水平先验在双层牌上可能不适用，`rows` 配置用于检验先分行再识别的效果。启用低置信纠错时额外增加 98,515 个参数，联合图像恢复再增加 13,692 个。

## 训练目标

```text
总损失 = 主读号交叉熵 + 0.35 × 辅助读号交叉熵 + λ × 底色加权交叉熵
```

[训练器](train.py)从 `training/pretrained/recog_spatial_attention.pt` 加载主干、空间头和启用的颜色头，独立初始化解码器。各层都参与更新。`--color-weight` 设置 λ，默认 0.2，设为 0 移除颜色头。缺失底色的车牌只监督号码。

训练前将主干和空间头中的卷积与固定批归一化统计融合，随后解冻卷积。AdamW 权重衰减为 0.015，采用 OneCycle 调度。前四个主干模块的峰值学习率为 0.000008，后四个为 0.000022，空间头为 0.00005，解码器与底色头为 0.00011。从父权重续训时各组峰值乘 0.8。每轮记录各主干阶段的参数相对变化，便于核对真正参与更新的层。

可选的[难例强化](focus.py)只在训练组挖掘易混字符。它比较真值和得分最高的错误字符，对难分位置增加区分两者的损失，并提高难牌和八位牌的读号权重。父模型须使用相同的训练、验证清单和颜色头设置。

## 运行实验

在项目根目录执行，Mac GPU 使用 `mps`，也可选 `cpu` 或 `cuda`。以下三条命令分别运行联合训练、纯读号对照和难例强化。

```bash
uv run --locked -m training.recognition.dual_scale_transformer.train --run dual_scale01 --device mps
uv run --locked -m training.recognition.dual_scale_transformer.train --run dual_scale-ocr --device mps --color-weight 0
uv run --locked -m training.recognition.dual_scale_transformer.train --run dual_scale-focus --device mps --epochs 2 \
  --parent training/output/dual_scale01/recognition
```

默认训练 4 轮，批量 32，每轮遍历全部训练车牌。优先按验证集整牌正确数选模，平分时比较底色正确数。另加 `--color` 可在选模后用[独立五色库](../../data/README.md#颜色辅助训练)微调颜色头。该步骤冻结所有读号参数，在同一设备上更新颜色头。

## 同等训练步数对照

各组从同一父权重独立起跑，按表格顺序逐项增加训练方法。每组覆盖全部实拍训练牌，用复采或合成图补足 `--draws`，一轮完成。每组主网络更新次数相同。版式分类器另行训练，耗时和参数量不完全相同。

| 配置 | 相对上一组的变化 |
| --- | --- |
| `control` | 按原始频率复采，测量继续训练本身的影响 |
| `balance` | 复采概率按首字符频次调整，每块牌的权重为 max(频次, 1000) 的 −0.75 次方 |
| `hard` | 对增强后接近误判的实拍牌再乘 5，增加模糊、曝光变化和降采样 |
| `synthetic` | 用 CBLPRD 七类训练裁图替换部分实拍复采，保留原始版式 |
| `rows` | [版式分类器](rows.py)只看图像，双层概率超过 0.9 时把上、下行按阅读顺序拼接，两种尺度同步处理 |
| `joint` | [附加监督](supervision.py)在低分辨率特征上增加 40 步 CTC，在首字符特征上增加 31 类省份分类。损失权重分别为 0.10 和 0.15 |

[准备程序](prepare.py)只在实拍训练牌上挖掘难例。合成图从原始 ZIP 的训练组抽取，按图像摘要和完整号码排除实拍来源、合成验证集及重复标注。`sampling.npz` 保存难例标记和合成图索引，`sampling.json` 绑定父权重、数据版本和采样摘要。更换父模型或数据后重新生成。

```bash
parent=training/output/dual_scale01/recognition
study=training/output/ablation
uv run --locked -m training.recognition.dual_scale_transformer.prepare --parent "$parent" --device mps \
  --batch 64 --per-type 6144 --output "$study/inputs"
for recipe in control balance hard synthetic rows joint
do
  uv run --locked -m training.recognition.dual_scale_transformer.train --parent "$parent" --device mps \
    --run "ablation-$recipe" --recipe "$recipe" --inputs "$study/inputs" \
    --epochs 1 --batch 64 --draws 262144 --seed 842 || break
done
for recipe in control balance hard synthetic rows joint
do
  uv run --locked -m training.benchmark all --teacher "$study-$recipe/recognition" \
    --device mps --batch 64 --workers 4 --output "$study/$recipe" || break
done
```

各组都按主读号输出计分。CTC 损失在 CPU 计算并向 MPS 回传梯度。省份和 CTC 分支只提供训练监督。评测时版式分类器随权重加载，无需输入真实省份或单双层标注。验证记录中的 `province_macro` 对验证集中出现的各省份整牌全对率取等权平均，样本数见 `provinces`。使用 `dst.evaluate --split val` 可按同一口径复核父模型。

## 合成数据规模、恢复和纠错

使用上一轮验证集选出的普通双尺度权重作为共同起点。各组完整覆盖实拍训练集，在固定更新预算内逐步用不重复的合成图替换实拍复采。合成样本来自同一随机排列的前缀，按图像摘要和完整号码排除冲突。每种配置独立训练一轮。

| 配置 | 合成图 | 退化与恢复 |
| --- | --- | --- |
| `mix16` | 抽样预算的 16.40625% | 沿用难例增强 |
| `mix40` | 抽样预算的 40% | 同上 |
| `full` | 全部符合条件的合成训练图 | 同上 |
| `camera` | 与 full 相同 | 在同一观测图上模拟运动、失焦、曝光、噪声和 JPEG 压缩，再生成双尺度输入 |
| `restore` | 与 camera 相同 | [恢复网络](restoration.py)预测低分辨率残差，两路同步校正。读号损失之外增加 0.5 倍的像素与梯度重建损失 |

恢复目标是几何增强后、模拟退化前的训练裁图。自然模糊图缺少同场景清晰真值，因此只在验证集模拟配对上报告 PSNR。真实模糊场景另看 CCPD2019 的 `blur` 全对率。相机组和恢复组使用相同的源样本、顺序及随机种子。

五组都有[字符纠错分支](correction.py)，学习视觉位置特征、邻位预测和训练组中七八位车牌的字符类型分布。仅调整主输出最大概率低于 0.97 的位置。分支用真值交叉熵训练，输入断开梯度并单独裁剪梯度。一次推理同时记录原始正确数 `raw_exact`、改对 `rescued`、改错 `spoiled`、改后仍错 `changed_miss`。最终正确数等于原始正确数加改对数减改错数。

```bash
parent=training/output/ablation-synthetic/recognition
study=training/output/mixture
uv run --locked -m training.recognition.dual_scale_transformer.prepare --parent "$parent" --device mps \
  --batch 64 --all-synthetic --output "$study/inputs"
for recipe in mix16 mix40 full camera restore
do
  uv run --locked -m training.recognition.dual_scale_transformer.train --parent "$parent" --inputs "$study/inputs" \
    --run "mixture-$recipe" --recipe "$recipe" --device mps --epochs 1 --batch 64 --draws 524288 || break
done
for recipe in camera restore
do
  uv run --locked -m training.recognition.dual_scale_transformer.evaluate --folder "$study-$recipe/recognition" \
    --split val --camera-seed 3912 --device mps --batch 64 > "$study/$recipe-paired.json" || break
done
for recipe in mix16 mix40 full camera restore
do
  uv run --locked -m training.benchmark all --teacher "$study-$recipe/recognition" \
    --device mps --batch 64 --workers 4 --output "$study/$recipe" || break
done
```

## 评测

`training/output/<run>/recognition/` 保存 `recog_dual_scale_transformer.pt`、训练记录 `fit.json` 和字符格式统计 `layout.json`。选定模型后再评测测试集。以下命令将终端输出保存为实验目录下的 `test.json`。

```bash
uv run --locked -m training.recognition.dual_scale_transformer.evaluate --folder training/output/dual_scale01/recognition --device mps > training/output/dual_scale01/test.json
uv run --locked -m tests.dual_scale_transformer /path/to/car.jpg --folder training/output/dual_scale01/recognition
```

分来源评测和 [PTN 对照](../../geometry/README.md)可以共用同一份教师权重。

```bash
uv run --locked -m training.benchmark all --teacher training/output/dual_scale01/recognition \
  --device mps --batch 64 --workers 4 --output training/output/dual_scale01/benchmarks
```

[评测](evaluate.py)按标注四角裁图。`exact` 统计所有车牌的号码全对率。`color_accuracy` 和 `joint_accuracy` 只统计有底色标注的样本，后者要求号码与颜色同时正确。混淆矩阵按 `color_order` 排列，行是真值，列是预测。[整车 Demo](../../../tests/README.md#试用千万参数教师)使用检测器预测四角。
