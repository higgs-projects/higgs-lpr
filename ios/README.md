# Higgs LPR · iOS

Bundle ID 为 `dev.higgs.lpr`。面向 iOS 17 及以上的竖屏 iPhone。相机和相册都在本机识别。应用不上传照片，PhotosPicker 可能从 iCloud 获取选中的图片。

## 图像与推理

| 模块 | 职责 |
| --- | --- |
| [SwiftUI](HiggsLPR/HiggsLPR.swift) 和 [Camera](HiggsLPR/Camera.swift) | 选择照片、采集相机帧、处理方向和叠框。切换图片或进入后台时重置连续帧状态 |
| [Bridge.mm](HiggsLPR/Bridge.mm) | 校验接口和字表，将图像转成 C++ 使用的像素与坐标 |
| [Runtime.hpp](HiggsLPR/Runtime.hpp) 和 [Core.hpp](HiggsLPR/Core.hpp) | 在串行队列复用 ONNX 会话，完成定位、透视校正、解码和连续帧复核 |

相机连续三次读到相同号码且位置接近时，以更高分辨率复核。也可用“拍照识别”或“相册”手动核对，多牌照片点“下一块”切换。复制内容仅限本机，两分钟后过期。“本帧处理”只统计桥接和推理耗时。

## 构建与验证

在 macOS 安装 Xcode、Python 3.9+、curl 和 unzip，从项目根目录执行。

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
python3 ios/prepare.py
bash ios/test.sh
xcodebuild -project ios/HiggsLPR.xcodeproj -scheme HiggsLPR \
  -configuration Debug -destination 'generic/platform=iOS' \
  -derivedDataPath ios/build/DerivedData CODE_SIGNING_ALLOWED=NO build
```

[prepare.py](prepare.py)下载并校验 ONNX Runtime 1.22.0。下载受限时，把[官方包](https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.22.0/microsoft.ml.onnxruntime.1.22.0.nupkg)保存到 `ios/build/ort.nupkg` 后重跑。Xcode 的 Bundle selected plate models 构建阶段从[公共模型目录](../models/README.md)读取[默认配置](../models/selection.json)，打包检测器、所选识别器与接口。许可目录通过资源阶段复制。

单次覆盖可在上面的 `xcodebuild` 命令中加入 `LPR_RECOGNIZER=cnn_ctc`，或在目标的 Build Settings 中添加同名自定义设置。对应的桌面引擎测试为 `bash ios/test.sh --recognizer cnn_ctc`。

上述构建只验证编译与链接。真机运行时打开 [Xcode 工程](HiggsLPR.xcodeproj)，在 Signing & Capabilities 选择开发团队和可用的 Bundle ID，连接 iPhone 验证相机流程。

[系统架构](../docs/architecture.md) · [引擎测试](Tests/EngineTests.cpp) · [双端重放](../docs/validation.md#双端重放)
