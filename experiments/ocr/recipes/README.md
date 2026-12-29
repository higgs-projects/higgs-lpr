# OCR 实验增量配方

这里的 TOML 由人按研究问题编写，每份只描述要改变的条件。[基础配方](../../../training/recipes/README.md)给出来源和每轮抽样次数，[实验表](../study.toml)的 `[arms]` 为 B–F 组分别选择增量配方。A 组直接评测已有权重。

## F 组是怎么组成的

例如，要验证降低单省上限能否缓解首字偏差，B 组把 `mixed` 的 30% 改成 10%。C 组沿用这个上限，再做场景分层。比较 B 和 C 就能单独看场景分层的影响。F 组同时采用 C、D、E 的设置，不能从 F 组的成绩单独推断某一项的收益。

箭头表示 TOML 的 `include`。例如 F 组加载 `combined`，通过 `scene_balanced` 继承单省 10% 的上限。首字专项单独加载 `crop_jitter`。

```mermaid
flowchart LR
    combo["F · combined"] --> scene["C · scene_balanced"]
    combo --> deform["D · deformation"]
    combo --> special["E · special_plate"]
    scene --> cap["B · province_balanced"]
    jitter["首字专项 · crop_jitter"]
```

## 把实验配方交给正式训练

在仓库根目录执行。第一条只打印当前 F 组的完整配方。第二条写入新文件，已有同名文件时会退出。两条都不读取图片或启动训练。

```bash
uv run --locked --no-sync -m experiments.ocr.recipe --arm F
uv run --locked --no-sync -m experiments.ocr.recipe --arm F --output training/recipes/mixed_enhanced.toml
```

- `--arm B` 到 `--arm F` 读取当前 [study.toml](../study.toml)。也可改用 `--delta crop_jitter`，给当前基础配方加裁框扰动。
- 复用某次实验的实际配置时，给 `--arm F` 加 `--plan training/output/<run>/plan.json`，直接读取 `recipes.F`。缺少该记录或含测试专用来源的旧计划会报错。历史 [ocr-05](../README.md#复现-ocr-05-实验) 包含旧 custom，当前公开库配方无法复现它的训练池。

导出的 TOML 包含数据来源、种子、抽样和增强参数，可脱离实验目录使用。先预览，再按[正式训练说明](../../../training/configs/README.md)将所选配置的 `recipe` 改为 `"mixed_enhanced"`。模型初始化、解冻范围、损失和优化器仍由训练器及训练配置决定。导出不会改默认配置或发布权重。

```bash
uv run --locked --no-sync -m training sample --recipe mixed_enhanced --epoch 1
```

## 各配方的作用

| 配方 | 参数与作用 |
| --- | --- |
| [province_balanced](province_balanced.toml) | 单省上限 10%，大省样本跨轮轮换 |
| [scene_balanced](scene_balanced.toml) | 继承 `province_balanced`。同省按来源和四项成像标记分层，可替换位置以 50% 概率重抽，单图权重与层内样本数的平方根成反比 |
| [deformation](deformation.toml) | 轮换原图、水平拉伸、拉伸加上下边缘形变。水平分 8 段，位移上限为段宽的 20% 和图高的 4.5% |
| [special_plate](special_plate.toml) | 按标注字符补抽特殊牌，每个入选号码每轮最多额外抽取一张 |
| [combined](combined.toml) | 引用 `scene_balanced`、`deformation` 和 `special_plate` |
| [crop_jitter](crop_jitter.toml) | 以 50% 概率扰动裁图。整体平移上限 2 像素，各角点单独偏移上限 1 像素 |

[分组采样器](../../../training/sampling/orders.py)复用训练库的[省份配额](../../../training/sampling/province.py)、[场景分层](../../../training/sampling/scene.py)、[特殊牌补抽](../../../training/sampling/special.py)和[图像增强](../../../training/sampling/augmentation.py)。F 组按合并后的 10% 上限生成索引，不先用 30% 抽一轮。配对实验可以复用经过校验的历史索引和质量缓存。

## 配方组合

复制 TOML 后，用 `include` 引用同目录的其他配方，省略扩展名。[解析器](../../../training/sampling/recipe.py)拒绝循环引用、重复引用、重复配置段和未知字段。

`paired_recipes` 要求基础配方采用省份均衡并指定单省上限，不接受合成图、难例加权或裁框扰动。裁框扰动由调用方单独加载。具体用法见[修改实验配方](../README.md#修改实验配方)和[裁框扰动示例](../spatial_attention/province/README.md#对照与变量)。
