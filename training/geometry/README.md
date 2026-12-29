# PTN · 可学习的车牌透视校正

[PTN](ptn.py)依据 [TransLPRNet 论文第 3.2 节与表 3](https://arxiv.org/pdf/2507.17335#page=9)实现。输入为包含车牌的粗略矩形区域，网络预测车牌四角，再由几何公式求透视映射。它可以搭配不同识别器，训练时无需知道车牌号码。

当前 YOLO26 Pose 已输出四个角点。默认路径用这些点做 [OpenCV 透视变换](../inference.py#L104)。PTN 适用于只有矩形框或希望独立估计角点的实验，使用时从粗框开始，避免对同一车牌重复拉正。

## 回归四角

直接回归八个投影系数时，系数变化很难与具体图像位置对应。角点可以画在原图上，也可以直接与人工标注比较。项目固定顺序为左上、右上、右下、左下。回归器输入为 **94 × 24 RGB**，归一化到 −1 至 1。

| 阶段 | 输出，通道 × 高 × 宽 | 操作 |
| --- | --- | --- |
| 局部边缘 | `32 × 11 × 46` | 3 × 3 卷积、2 × 2 最大池化、LeakyReLU |
| 纹理提取 | `64 × 7 × 42` | 5 × 5 卷积和两层 3 × 3 卷积 |
| 特征压缩 | `64 × 7 × 42` | 3 × 3 卷积升到 128 通道，再用 1 × 1 卷积降到 64 |
| 空间汇集 | `32 × 2 × 14` | 3 × 3 卷积，3 × 3 步长 3 最大池化 |
| 角点坐标 | `4 × 2` | 展开后经 896 → 2084 → 32 → 8 三层全连接 |

共 **2,091,180** 个参数。最后一层以零初始化，从单位矩形开始。输出坐标为基准角点加 `0.49 × tanh(偏移)`，将每点限制在对应的角附近。这样可以避免四角交叉和退化投影，但也限制了能纠正的最大倾斜程度。坐标允许超出裁图，训练取样时复制边缘值。该约束属于工程选择，需单列极端倾斜场景的误差。

## 逆向映射与反向传播

设校正后图像上的横纵坐标 $u,v$ 均在 0 到 1 之间。对每个目标像素，在输入图中寻找对应的位置。

$$
x=\frac{a u+b v+c}{g u+h v+1},\qquad
y=\frac{d u+e v+f}{g u+h v+1}
$$

四个目标矩形顶点与四个预测角点提供八个约束。`sampling_grid` 利用目标为单位矩形这一条件，先由两个线性方程求 $g,h$，再代入求其余六个系数。`bilinear` 取输入坐标周围四个像素，按横纵距离加权。对这些权重求导即可将误差传回角点回归器。这样在本项目锁定的 PyTorch 2.6 MPS 后端可以避开缺失的 `grid_sample` 反向算子。

[单元测试](../checks/test_vision.py)比较 OpenCV 生成的逆向坐标、PyTorch 参考插值和本实现的输出，另外检查初始恒等映射及识别损失到角点回归层的梯度。

## 两阶段训练

```mermaid
flowchart TD
    A["训练组整车图与四角"] --> B["标注四角拉正，正例"]
    A --> C["扰动外接框，负例"]
    B --> D["第一阶段 训练正视图分类器"]
    C --> D
    B --> E["第二阶段 混合输入"]
    C --> E
    E --> F["PTN 回归四角与可微采样"]
    F --> G["冻结的正视图分类器"]
    D --> G
    G --> H["正视图交叉熵，更新 PTN"]
```

1. **训练正视图分类器。** [训练程序](train.py)使用 `manifests/detection` 的整车图。标注四角拉正得到正例。对外接矩形的左上、右下坐标施加标准差 4 像素的高斯扰动，各方向限制在对应边长的 20% 内，生成粗框负例。MobileNetV3-Small 做二分类，按固定验证样本的正负分类准确率选模。粗框偶尔也接近正视图，标签存在噪声。
2. **训练角点回归器。** 冻结并切换分类器到评估模式，保留对输入图的梯度。每张牌约有一半概率使用已拉正图，其余使用扰动粗框。以校正后图像被分类为正视图的交叉熵更新 PTN。已拉正图用于抑制过度校正。`--corner-weight` 默认为 0，正数时增加有标注的 Smooth L1 坐标损失，属于额外对照。
3. **选模。** 每轮使用相同的验证扰动。`box_mae` 是直接取矩形四角时的坐标平均绝对误差，`corner_mae` 是预测角点的误差，单位为归一化坐标。按后者最小选模。`front_rate` 仅反映冻结分类器的判断，号码是否受益还要跑读号对照。

与论文的弱监督思路一致，默认角点训练梯度来自正视图分类器。本项目由已有四角生成正负例，并使用验证集四角选模。几何标注仍参与数据构造和模型选择。

## 训练、评测和 Demo

从项目根目录执行。`--batch` 是每批车牌数，第一阶段会将每块牌的正负例同时送入分类器。两阶段均用 Adam，学习率 0.001。

```bash
uv run --locked -m training.geometry.train --run ptn01 --device mps \
  --batch 32 --classifier-epochs 5 --epochs 100 --seed 3912

models=training/output/trans01/models
ptn=training/output/ptn01/models/ptn.onnx
out=training/output/trans01/benchmarks
uv run --locked -m training.benchmark all --models "$models" --output "$out"
uv run --locked -m training.benchmark all --models "$models" --output "$out" --box
uv run --locked -m training.benchmark all --models "$models" --output "$out" --ptn "$ptn"
uv run --locked -m tests.demo /path/to/car.jpg --models "$models" \
  --detector-models models --ptn "$ptn"
```

`--run` 给校正模型命名，`--device` 可选 `mps`、`cuda` 或 `cpu`。`--classifier-epochs` 是正视图分类器的训练轮数，`--epochs` 是角点回归器的训练轮数，`--seed` 固定抽样随机种子。评测时 `--models` 指向识别模型，`--output` 是报告目录，`--box` 用矩形框，`--ptn` 指定校正权重。

[TransLPRNet](../recognition/translprnet/README.md) 的 `trans01` 可替换为其他已导出的识别器。`training/output/ptn01/geometry/` 下的 `view.pt` 是分类器，`ptn.pt` 是校正网络，`fit.json` 保存数据摘要、每轮指标和权重摘要。`models/ptn.onnx` 只导出角点回归器，输出 `corners [1,4,2]`。推理时[将粗框坐标还原到原图](crop.py)，再从原图一次性采样识别所需分辨率。

三组结果分别写入 `<来源>.annotated.json`、`<来源>.box.annotated.json`、`<来源>.ptn.annotated.json`。在有四角的来源上，前者用标注四角，后两者从同一标注外接矩形开始。比较后两者才能隔离 PTN 的贡献。只有独立裁图的 CBLPRD 跳过几何校正，记录为 `original_crop`。Demo 用检测四角的外接矩形，真实漏检必须在整车评测中另计。

[检测器](../detector/README.md) · [识别模型](../recognition/README.md) · [评测入口](../benchmark.py)
