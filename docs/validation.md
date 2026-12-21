# 验证与排错

从固定输入开始，每次只更换一个环节。先确认接口和推理结果，再比较真实数据上的整牌全对率。

| 现象 | 如何定位 |
| --- | --- |
| 号码或底色整体错位 | 检查 `recog_<模型名>.onnx` 与 `interface.json` 的摘要、字表、空白索引和颜色顺序。用[回归测试](../training/checks/test_bundle.py)核对双端常量 |
| 裁图能读对，整车读错 | 比较标注四角与预测四角生成的裁图，依次排查漏检、角点偏移、号码解码和候选排序 |
| Python 与手机结果不同 | Python 用 OpenCV 一次校正，手机先按四边形尺寸采样再缩放。先比较校正后的 RGB 像素，再比较格式过滤和分数阈值 |
| Android 与 iOS 结果不同 | 用[双端重放](#双端重放)固定输入像素和模型。若重放一致，在真机上检查旋转、裁切和色彩转换 |
| 相机误定格或长时间无结果 | 分别记录单帧读数、三帧一致性与复核结果。按会话统计错误定格率、超时率和首次正确确认的 P50、P95 |

## 为什么检测匹配后还会读错

[合成样例](../training/README.md#快速验证)使用 12 张单层蓝牌，训练、验证、测试各 4 张。下表两组的识别器权重相同，检测器的训练尺寸不同。

| 检测训练尺寸 | 定位匹配 | 标注四角读号正确 | 预测四角读号正确 |
| --- | ---: | ---: | ---: |
| 128 | 4/4 | 4/4 | 0/4 |
| 640 | 4/4 | 4/4 | 3/4 |

第一组的四边形 IoU 约为 0.845 至 0.871，四张图都把首个 1 误读成 7。IoU 衡量区域重合程度，无法说明边缘笔画是否完整。这组样例用于诊断处理流程，道路准确率需使用独立实拍数据测量。

## 验证范围

- 在项目根目录运行 `uv run -m unittest discover -s training/checks` 检查数据隔离、模型接口和训练逻辑。ONNX 导出样例还会核对 PyTorch 和 ONNX 的预测类别。
- [Android 构建](../android/README.md)和 [iOS 构建](../ios/README.md)分别验证客户端。桌面重放覆盖空白帧和合成牌，真机还需检查相机授权、相册方向、多牌切换、前后台恢复和长时间运行。
- 用[实验模板](experiment-template.md)记录设备、权重摘要、阈值和输入范围。无牌误报、连续帧误定格和真机延迟分别测量。

## 双端重放

在 Mac 上把同一帧像素交给 Android Java 和 iOS C++ 引擎，比较首选号码、底色、布局和候选数。需要 JDK 17+、clang++ 和[桌面 ONNX Runtime JAR](https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime/1.22.0/onnxruntime-1.22.0.jar)。

```bash
python3 ios/prepare.py
export PLATE_ORT="$PWD/android/tools/cache/onnxruntime-1.22.0.jar"
uv run --no-group train -m training.checks.mobile_parity
uv run --no-group train -m training.checks.mobile_parity --recognizer cnn_ctc
uv run --no-group train -m training.checks.mobile_parity /path/to/car.jpg
```

将 `PLATE_ORT` 指向已下载的 JAR。无参数时检查空白帧、CCPD 绿牌实拍和合成蓝牌。桌面重放能隔离推理差异，相机与实际延迟需在手机上验证。
