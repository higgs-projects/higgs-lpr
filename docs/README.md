# 第一次使用 Higgs LPR

先用项目自带的照片认一块车牌。电脑能运行 Python 就可以试，不需要 GPU，也不用准备训练数据。

## 第一次运行

安装 Git 和 [uv](https://docs.astral.sh/uv/)，打开终端。已经下载项目的读者，在项目根目录执行最后一行即可。

```bash
git clone https://github.com/higgs-projects/higgs-lpr.git
cd higgs-lpr
uv run --locked --no-group train -m tests.demo
```

看到下面这行，说明程序找到了车牌，也读出了号码。

```text
1. 皖AD45889  绿牌  单层  检测分 0.943  字符均分 0.986  正常
```

“检测分”表示模型有多大把握认为这个位置有车牌。“字符均分”表示模型对所读字符的平均信心。**0.986 不能当作识别率 98.6%。** 要算识别率，需要拿一批有正确答案的照片逐张核对。

## 换成自己的照片

把一张整车照片命名为 `car.jpg`，放到项目根目录，再运行一次。

```bash
uv run --locked --no-group train -m tests.demo car.jpg
```

如果显示“未检测到车牌”，先检查原图里能否看清整块牌。也可以手动裁出车牌，保存为 `plate.jpg`，直接试读号码。

```bash
uv run --locked --no-group train -m tests.demo plate.jpg --crop
```

裁图能读对，优先检查检测框和裁图角度。裁图也读错，再检查字符是否模糊、遮挡，或[换个识别模型试试](../tests/README.md#单张批量与裁图)。

## 想自己训练模型

1. **手上没有数据**，先[用 CPU 训练一轮](../training/README.md#快速验证)。程序会生成 12 张图，带你走完训练、选模型和打分。
2. **已有车牌数据**，先[准备数据](../training/README.md#准备数据)，再选 [Mac](../training/README.md#mac-本地训练) 或 [Linux](../experiments/linux/README.md) 跑训练。
3. **想提高识别率**，看[99.5% 研究路线](../experiments/README.md)。先查[哪些模型有预训练权重](../experiments/README.md#哪些模型需要从头训练)，再按错误类型选实验。每一步都有命令和参数说明。

## 四端应用

[Android](../apps/android/README.md) · [iOS](../apps/ios/README.md) · [macOS](../apps/macos/README.md) · [树莓派](../apps/raspberrypi/README.md)

用手机或树莓派采集照片，在 Mac 上[核对号码并导入自采数据集](collection.md)。自采数据只用于测试，按[模型历史](../training/data/README.md#custom)判断能否独立评测。

## 文档索引

<details>
<summary>查架构、数据、模型和实验</summary>

- **识别过程**　[系统架构](architecture.md) · [Python 示例](../tests/README.md) · [四端共享引擎](../apps/shared/inference/README.md) · [识别设置](../apps/shared/inference/settings.md)
- **训练数据**　[数据集](../training/data/README.md) · [标注格式](../training/data/FORMAT.md) · [训练配方](../training/recipes/README.md) · [初始权重](../training/pretrained/README.md)
- **模型原理**　[YOLO 定位](../training/detector/README.md) · [PTN 矫正](../training/geometry/README.md) · [识别器总览](../training/recognition/README.md) · [CNN + CTC](../training/recognition/cnn_ctc/README.md) · [SpatialAttention](../training/recognition/spatial_attention/README.md) · [SVTR-T](../training/recognition/svtr/README.md) · [TransLPRNet](../training/recognition/translprnet/README.md)
- **模型实验**　[三模型 A–F 对照](../experiments/ocr/README.md) · [实验增量配方](../experiments/ocr/recipes/README.md) · [导出正式训练配方](../experiments/ocr/recipes/README.md#把实验配方交给正式训练) · [复现 ocr-05](../experiments/ocr/README.md#复现-ocr-05-实验) · [CNN + CTC 微调](../experiments/ocr/cnn_ctc/README.md) · [SVTR-T 错误分析](../experiments/ocr/svtr/README.md) · [清晰度与昼夜](../experiments/ocr/quality/README.md)
- **SpatialAttention 实验**　[长度与重复字符](../experiments/ocr/spatial_attention/README.md) · [逐层解冻](../experiments/ocr/spatial_attention/vision/README.md) · [省份首字](../experiments/ocr/spatial_attention/province/README.md) · [字符上下文](../experiments/ocr/spatial_attention/context/README.md)
- **应用效果**　[推理策略实验](../experiments/inference/README.md) · [历史结果](../experiments/inference/results.md) · [Python 与 C++ 对照](../experiments/inference/backend-comparison.md)
- **评测与发布**　[怎么算识别率](research.md) · [实验记录模板](experiment-template.md) · [正式训练与验收](../training/configs/README.md) · [真机验证](validation.md) · [应用模型](../models/README.md)

</details>

[返回项目首页](../README.md)
