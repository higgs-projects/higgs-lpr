# 识别 Demo

在项目根目录执行。`tests/` 用于演示，[训练和评测](../training/README.md)读取共享数据清单，自动化测试位于 [training/checks](../training/checks/)。

## 整车与裁图

```bash
uv run --no-group train -m tests.demo
uv run --no-group train -m tests.demo /path/to/car.jpg --recognizer cnn_ctc
uv run --no-group train -m tests.demo /path/to/plate.jpg --crop
```

默认读取[公共配置](../models/selection.json)。`tests.demo`、`tests.latency` 和 `tests.parity` 可用 `--recognizer spatial_attention` 或 `--recognizer cnn_ctc` 单次切换识别器。整车照片先定位再读号，`--crop` 直接读取校正好的车牌。`--retry` 只在整车首轮未检出时换尺寸重试。终端会打印号码，请使用已获授权的照片。

无参数时绘制合成蓝牌，默认使用 macOS 字体。其他系统可通过 `PLATE_CJK_FONT` 和 `PLATE_LATIN_FONT` 指定字体文件。真实照片无需字体。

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

## 试用千万参数教师

```bash
uv run -m tests.dual_scale_transformer /path/to/car.jpg --folder training/output/dual_scale01/recognition
uv run -m tests.dual_scale_transformer /path/to/plate.jpg --crop --folder training/output/dual_scale01/recognition
```

[教师模型](../training/recognition/dual_scale_transformer/README.md)需要 PyTorch。联合训练权重显示号码和底色，纯读号权重只显示号码。`--layout` 使用训练组字符格式统计，`--joint` 另需本地实验权重 `training/output/fusion/models/recog_fusion.onnx`，仅融合号码分数。

## 双端重放

在 Mac 上把同一帧像素交给 Android Java 和 iOS C++ 引擎，比较首选号码、底色、布局和候选数。需要 JDK 17+、clang++ 和[桌面 ONNX Runtime JAR](https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime/1.22.0/onnxruntime-1.22.0.jar)。

```bash
python3 ios/prepare.py
export PLATE_ORT="$PWD/tests/cache/onnxruntime-1.22.0.jar"
uv run --no-group train -m tests.parity
uv run --no-group train -m tests.parity --recognizer cnn_ctc
uv run --no-group train -m tests.parity /path/to/car.jpg
```

将 `PLATE_ORT` 指向已下载的 JAR。无参数时检查空白帧和合成蓝牌。桌面重放能隔离推理差异，相机与实际延迟需在手机上验证。

## Java 批量演示

```bash
mkdir -p tests/cache/classes
javac --release 17 -encoding UTF-8 -cp "$PLATE_ORT" -d tests/cache/classes \
  android/app/src/main/java/dev/higgs/lpr/engine/*.java tests/java/ScanFolder.java
python3 -m training.bundle --output tests/cache/staged-models --recognizer cnn_ctc
java -cp "tests/cache/classes:$PLATE_ORT" ScanFolder tests/cache/staged-models /path/to/photos
```
