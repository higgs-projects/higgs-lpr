# Python 识别 Demo

默认用 Python、OpenCV 和 ONNX Runtime 完成定位、裁牌和读号。Demo 从[共享规则表](../apps/shared/inference/generate_rules.py)读取号码格式、第二位 0 转 O 的显示规则和置信度阈值，逐牌显示正常或待核对。训练和单模型评测始终按模型原始读数计分。

## 首次运行

从仓库根目录运行下方 uv 命令即可。用 `--native` 对照四端完整照片流程时，首次需要 C++17 编译器和 ONNX Runtime 1.22.0 SDK。macOS 可运行 `python3 apps/ios/prepare.py --macos`，Linux 设置 `ORT_ROOT` 指向含 `include/` 和 `lib/` 的 SDK。

## 单张、批量与裁图

```bash
uv run --locked --no-group train -m tests.demo
uv run --locked --no-group train -m tests.demo /path/to/car.jpg --recognizer cnn_ctc
uv run --locked --no-group train -m tests.demo /path/to/car.jpg --native
uv run --locked --no-group train -m tests.demo /path/to/photos
uv run --locked --no-group train -m tests.demo /path/to/plate.jpg --crop
uv run --locked --no-group train -m tests.latency --repeats 50
```

默认模型见[公共配置](../models/selection.json)，用 `--recognizer` 切换，候选名称见 `--help`。输入目录时按文件名顺序处理当前层的图片，整批复用模型。

Python 模式支持 `--crop` 直接读裁图、`--retry` 在漏检时换尺寸重试。原版 CNN + CTC 对检测为双层的车牌拆行拼接，原版 ClearLPR 只输出号码。`--native` 可对照四端的强光补扫、扩框和补读结果。

## 实拍样本

[ccpd-green.jpg](samples/ccpd-green.jpg) 来自 [CCPD2020 的 CCPD-Green 测试集](https://github.com/detectRecog/CCPD)，保留原始 JPEG 字节，依照 [CCPD 的 MIT 许可](samples/CCPD-LICENSE.txt)提供。来源论文为 Xu 等人的 [Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline](https://github.com/detectRecog/CCPD/blob/master/Zhenbo_Xu_Towards_End-to-End_License_ECCV_2018_paper.pdf)。

- **原包路径**　`CCPD2020.zip` 内的 `CCPD2020/ccpd_green/test/03763649425287356-90_268-178&512_516&613-507&606_178&613_181&512_516&513-0_0_3_28_29_32_32_33-114-225.jpg`
- **SHA-256**　`2113cb567dc169cae50eba6632e060616c9b09eaa8cf7133cef48fda6473b111`
- **预期结果**　`皖AD45889`，绿牌，单层。此图用于演示，单张分数不能代表数据集准确率。

省略图片路径时，整车 Demo 和测速都读取这张照片。默认由检测器预测四角。仅在省略图片且显式指定 `--crop` 时，使用原图标注四角模拟裁好的输入。封面蓝牌是另一个[合成示例](../docs/demo.png)，可用 `uv run --locked --no-group train -m tests.demo docs/demo.png` 识别。

## 试用端侧实验模型

```bash
models=training/output/exp01/models
uv run --no-group train -m tests.demo /path/to/car.jpg --models "$models"
uv run --no-group train -m tests.latency /path/to/car.jpg --models "$models" --threads 2 --repeats 60
```

整车模式需要两份 ONNX 和 `interface.json`。测速只读检测分最高的车牌，分别统计定位、校正、读号及合计耗时的 P50 和 P95，排除文件读取、会话初始化与预热。

识别器和检测器分别训练时，可指定各自的模型目录。默认根据预测四角校正。传入 `--box` 时使用四角外接矩形，`--ptn` 则用[角点回归器](../training/geometry/README.md)校正该矩形，两者互斥。

```bash
uv run --locked --no-group train -m tests.demo /path/to/car.jpg \
  --models training/output/trans01/models --detector-models models \
  --ptn training/output/ptn01/models/ptn.onnx
```
