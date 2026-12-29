# 四端共享推理引擎

给定一张已转正的整车图，`plate::Engine` 用 YOLO 定位车牌四角和单双层布局，从原图透视裁牌，调用所选 ONNX 识别器，返回号码、底色（模型支持时）、置信度和补读原因。强光补扫、自适应扩框、CTC 补读和实时连续确认都在这里实现。相机取帧、曝光与变焦、温度监测、界面展示、历史和采集导出由各端负责。

## C++ 调用约定

引擎以 C++17 头文件交付。平台目标编译包含 [Runtime.hpp](Runtime.hpp) 的源文件，并链接本平台的 ONNX Runtime。每个串行推理工作线程复用一个引擎实例。最小的单图调用如下，`pixels` 为调用方持有的连续像素缓冲区。

```cpp
#include "Runtime.hpp"

plate::Engine engine(detectorPath, recognitionPath);
plate::Image frame{pixels.data(), width, height};  // 每像素 0xAARRGGBB，每行 width 个像素
auto results = engine.scan(frame, false);
```

| 调用 | 何时使用 | 返回或副作用 |
| --- | --- | --- |
| `scan(frame, false)` | 照片、批处理、车载抽帧 | 返回多个候选。已定位但读号失败的框也可返回，用 `plausible()` 区分有效读数 |
| `recognize(frame, box)` | 已知车牌四角，单独检查 OCR | 返回该框的识别结果 |
| `process(frame, true, ms, mobile, hot, …)` | 连续扫描，传入单调递增的毫秒时间 | 累计匹配帧后高清复核。等待确认时可返回空列表，诊断预览通过单独参数传回 |
| `hasNewPlate(frame)` | 手机自动变焦搜索 | 探测画面中的新车牌，保留当前确认进度 |
| `selectRecognitionModel(…)`、`configure(…)` | 用户切换模型或修改规则 | 复用检测会话，重置跟踪状态 |

结果四角按左上、右上、右下、左下排列，使用传入图像的像素坐标。界面绘制时需再应用预览的缩放与裁切。固定槽位和 CTC 解码、透视采样、车牌格式及跟踪算法见 [Core.hpp](Core.hpp)。阈值和开关由 [规则定义](generate_rules.py) 生成 [Rules.hpp](Rules.hpp) 和 Android 设置定义。默认值、设置入口及生成命令见[识别设置](settings.md)。

[Python Demo](../../../tests/README.md) 指定 `--native` 时将已转正的整车照片传给 [Photo.cpp](Photo.cpp)，用同一个 `scan(frame, false)` 获取照片结果。批量处理时复用会话。比较各端时须使用相同输入像素、检测和识别权重、补读权重、规则及 ONNX Runtime 版本；各端的 JPEG 解码、缩放和实时多帧确认会改变输入或判定条件。

## 四端怎样编译和调用

| 平台 | 构建与运行库 | 调用路径 |
| --- | --- | --- |
| [Android](../../android/README.md#构建与验证) | Gradle 从 ONNX Runtime AAR 提取头文件和各 ABI 的动态库，NDK/CMake 编译 [bridge.cpp](../../android/app/src/main/cpp/bridge.cpp) 为 `libhiggs_lpr.so`，随 APK 打包 | CameraX 或相册 → Java [PlateEngine](../../android/app/src/main/java/dev/higgs/lpr/engine/PlateEngine.java) → JNI。照片调 `scan`，实时调 `process`，结果转换为 Java 对象 |
| [iOS](../../ios/README.md) | `apps/ios/prepare.py` 准备依赖，Xcode 编译 Objective-C++ [Bridge.mm](../../ios/HiggsLPR/Bridge.mm) 并链接 iOS 版 ONNX Runtime | Swift Camera → PLScanner → 将 CGImage 转为连续像素 → `process`。拍照关闭 automatic，实时扫描开启 |
| [macOS](../../macos/README.md) | `bash apps/macos/build.sh` 准备 macOS 版运行库并构建 Xcode 目标，直接编译 iOS 使用的同一份 Bridge.mm | [Batch.swift](../../macos/HiggsLPR/Batch.swift) 通过共享 Camera/PLScanner 逐图识别；实时扫描时桥接传入 `mobile=false` |
| [树莓派](../../raspberrypi/README.md) | [CMake](../../raspberrypi/CMakeLists.txt) 从 `ORT_ROOT` 查找头文件和运行库，将引擎编入 `higgs-capture` | [capture.cpp](../../raspberrypi/capture.cpp) 解码 JPEG 为 BGRA，直接调 `scan(frame, false)`。采集器自行去重和落盘，单帧读数即可进入采集流程 |

Android、iOS 和 macOS 在构建时从公共模型库打包权重。树莓派采集器启动时接收检测和识别模型的文件路径。模型接口与打包规则见[模型目录](../../../models/README.md)，同一帧经 JNI 和直接 C++ 调用的对照方法见[双端重放](../../../docs/validation.md#双端重放)。

评测适配器支持单次定位和给定四角读号。研究后端对照从 [native_photo.py](native_photo.py) 的 `single_model` 进入，使用原始单模型读数。历史 Python 评测入口和四端照片流程继续按各自协议计分。[配对方法与复现命令](../../../experiments/inference/README.md#单模型评测后端对照)
