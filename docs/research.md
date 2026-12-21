# 训练原理与评测

研究目标是提高**整牌全对率**。以 99.5% 为目标时，先固定评测单位、数据来源和输入方式。给定正确裁图时的读号能力、从整车找到并读对车牌的能力、手机最终显示的结果，分别受不同环节影响。

## 四角如何决定读号质量

[透视校正](../training/inference.py)用四对角点确定八个投影系数。对目标矩形的每个像素 $(u,v)$，从原图位置 $(x,y)$ 插值取样。

$$
x=\frac{au+bv+c}{gu+hv+1},\qquad y=\frac{du+ev+f}{gu+hv+1}
$$

角点偏移可能切掉边缘笔画，即使预测区域与真值大幅重叠。诊断时在同一批已匹配车牌上分别使用标注四角和预测四角，固定读号权重，比较逐牌对错。另用全部真值车牌计入漏检，报告级联结果。

## 识别模型与训练目标

**[SpatialAttention](../training/recognition/spatial_attention/net.py)** 在 [ClearLPR 并行空间注意力识别器](https://github.com/SunlifeV/ClearLPR/blob/ea25fb4a07aca54c319b4c0c23a0a7d0d225f988/models/recognizer.py)上增加五色分类头。[卷积主干](../training/recognition/layers/backbone.py)把 160 × 64 的裁图编码成 8 × 40 个位置，每个位置有 128 维特征。[空间注意力](../training/recognition/layers/spatial.py)为第 $i$ 个字符对图中各位置 $j$ 分配权重，汇集成向量 $v_i$。

$$
a_{ij}=\frac{\exp(s_{ij})}{\sum_{k=1}^{320}\exp(s_{ik})},
\qquad v_i=\sum_{j=1}^{320}a_{ij}f_j,\quad i=1,\ldots,8
$$

默认网络共 1,162,790 个参数，其中颜色头有 9,349 个。[训练器](../training/recognition/spatial_attention/train.py)冻结主干和空间注意力，缓存位置向量，只更新字符上下文、余弦分类器和颜色头。字符损失包含空白位。对初始模型预测正确的位置，额外约束微调后的分布接近初始分布，降低遗忘风险。

$$
L_{\rm spatial}=L_{\rm char}+0.21\,\mathrm{mean}_{i\in K}D_{\rm KL}(p_i^0\Vert p_i)+L_{\rm color}
$$

$K$ 为初始模型读对的位置，$p_i^0$ 和 $p_i$ 分别由微调前后的分数在温度 1.5 下计算。没有正确位置时跳过该项。参考分数来自初始 SpatialAttention，训练无需预先运行 Transformer。

**[双尺度 Transformer](../training/recognition/dual_scale_transformer/README.md)** 用 $v_i$ 初始化字符查询，在高分辨率特征中寻找补充证据，同时更新视觉主干。辅助读号头直接监督低分辨率分支，帮助它保留独立辨认字符的能力。

**[CNN + CTC](../training/recognition/train.py)** 用 21 个时间步表示号码。CTC 对所有能还原目标号码的对齐路径求和，训练无需字符框。解码先合并相邻重复，再移除空白，因此 `8、空白、8` 保留为 `88`。卷积主干和两个输出头共 180,621 个参数，联合损失为 CTC 损失加 0.2 倍底色损失。按标注四角评测时直接校正到 168 × 48。共享号码库中的既有裁图则从 160 × 64 缩放，论文中应区分这两种取样方式。

**[SVTR-T](../training/recognition/svtr/README.md)** 用六层局部与六层全局混合编码二维笔画，合并高度后保留 42 个时间步。与卷积模型共享 CTC 对齐规则。

**[TransLPRNet](../training/recognition/translprnet/README.md)** 将视觉网格转为 49 个特征向量，使用因果注意力逐字读取。独立的 [PTN](../training/geometry/README.md) 从矩形裁图估计角点，可用相同粗框单独验证校正收益。

五种识别模型只对已标注的底色计算[加权交叉熵](../training/recognition/layers/color.py)，各类权重与训练频次的负 0.42 次幂成正比。颜色梯度在 SpatialAttention 中只更新颜色头，在其余模型联合训练中也更新各自的视觉主干。

## 指标与分母

| 指标 | 正确条件 | 分母 |
| --- | --- | --- |
| 定位精确率 / 召回率 | 预测四边形与真值一对一匹配，IoU ≥ 0.5 | 预测数 / 真值牌数 |
| `recognition_accuracy` | 按标注四角校正后，号码整串一致 | 标注四角裁图数 |
| `crop_accuracy` | 直接读取独立车牌图，号码整串一致 | 独立裁图数 |
| `cascade_accuracy` | 定位匹配且号码整串一致，漏检计错 | 整车图中全部真值牌数 |
| `color_accuracy` | 底色正确 | 有底色标注的车牌数 |
| 教师 `joint_accuracy` | 号码和底色同时正确 | 有底色标注的车牌数 |

[端侧离线评测](../training/evaluate.py)按检测分降序匹配，每块真值最多匹配一次。分母为零时返回 `null`。手机还会筛选和排序，按照片评首选号码时需另列正确、误读、无结果三项。视频按一次识别会话统计错误定格、超时和确认耗时。

## 如何做对照

- **端侧基线**　从同一份 [SpatialAttention 权重](../training/README.md#spatialattention)出发，对照直接导出、仅微调底色和联合微调。仅微调底色时逐牌核对号码输出。
- **底色监督**　固定数据、种子、训练步数和选模规则，对比教师的 `--color-weight 0` 与默认设置。单列各颜色的样本数与召回率。
- **困难样本**　从同一检查点出发，比较常规续训和难例强化，保证额外训练步数相同。按号码配对统计纠正数和新增错误数。
- **跨来源泛化**　按[来源协议](../training/data/README.md#分来源评测)分别报告整牌全对率，并按首字、长度、单双层分组。按号码或拍摄会话分组估计区间，避免同车多帧重复计权。

用[实验模板](experiment-template.md)记录预训练来源、划分摘要和选模依据。若上游权重可能接触过评测样本，单列重叠风险，另用独立盲测验证泛化。

[系统架构](architecture.md) · [训练命令](../training/README.md) · [模型设计](../training/recognition/README.md) · [实验记录](experiment-template.md)
