# 训练消融配方

[基础配方 mixed](../mixed.toml)指定来源、种子和预算。[实验表](../../../experiments/ocr/study.toml)将 B–F 组映射到下列增量配置。A 组仅评测固定权重。

| 组 | 配方 | 参数 |
| --- | --- | --- |
| B | [province_balanced](province_balanced.toml) | 单省上限 10%，大省样本跨轮轮换 |
| C | [scene_balanced](scene_balanced.toml) | 继承 B。同省按来源和四项成像标记分层，可替换位置以 50% 概率重抽，单图权重与层内样本数的平方根成反比 |
| D | [deformation](deformation.toml) | 轮换原图、水平拉伸、拉伸加上下边缘形变。水平分 8 段，位移上限为段宽的 20% 和图高的 4.5% |
| E | [special_plate](special_plate.toml) | 按标注字符补抽特殊牌，每个入选号码每轮最多额外抽取一张 |
| F | [combined](combined.toml) | 引用 C、D、E，随 C 继承 B |

[采样器](orders.py)先分省，再按场景和特殊牌替换，保留每张训练图首次出现的位置。三种模型共用同组各轮索引。[增强](../augmentation.py)只处理训练批次，原图、缓存和评测输入不变。

## 修改与验证

1. 复制所需 TOML，用 `include` 引用本目录其他配方的文件名，省略扩展名。禁止循环、重复引用、重复配置段和未知字段。
2. 在实验表指定新文件。例如 `B = "province_15"` 只替换 B，C 和 F 仍按各自的 `include` 读取原配置。
3. 用新运行名执行 [`plan`](../../../experiments/ocr/README.md#数据与复现)，核对 `plan.json` 的 `recipes` 和 `orders.json`。`training sample` 只接受[基础配方](../README.md)。

[裁框扰动](crop_jitter.toml)供 [SpatialAttention 首字专项](../../../experiments/ocr/spatial_attention/province/README.md)使用，与 D 组的字符形变分开验证。
