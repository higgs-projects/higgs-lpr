# Higgs LPR · iOS

支持 iOS 17+ 竖屏 iPhone，Bundle ID 为 `dev.higgs.lpr`。识别在本机完成，PhotosPicker 可能从 iCloud 获取选中的照片。

## 扫描与回看

- **相机**　远处车牌放在取景框中央。默认四帧内三次同号后高清复核。点「已扫」查看最近 50 个不同号码。
- **照片**　点「下一块」切换车牌。[预览](HiggsLPR/PhotoPreview.swift)支持双指缩放 1–8 倍、拖动和双击局部放大。读号失败仍显示可用裁图和原因。复制的号码仅限本机使用，两分钟后过期。
- **模型**　点顶部模型名切换[识别器](../models/README.md)或打开[识别设置](../inference/README.md)。切换模型会重读当前照片，清除手动修正前会询问。
- **历史和采集**　点右上角时钟回看[最近 200 条记录](../docs/architecture.md#手机识别历史)，左滑删除。[历史](HiggsLPR/ScanHistory.swift)启用文件保护并排除系统备份。照片和通过复核的实时读数默认另存入本机[样本采集](../docs/collection.md)，可关闭或分包导出。

## 构建与验证

在 Xcode 的 Debug 配置中将 `LPR_CANDIDATE` 设为训练运行目录的绝对路径，即可[试用候选模型](../training/configs/README.md#试用与人工复核)。Release 构建沿用公共模型。

在 macOS 安装 Xcode、Python 3.9+、curl 和 unzip，从项目根目录执行。

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
python3 ios/prepare.py
bash ios/test.sh
xcodebuild -project ios/HiggsLPR.xcodeproj -scheme HiggsLPR \
  -configuration Debug -destination 'generic/platform=iOS' \
  -derivedDataPath ios/build/DerivedData CODE_SIGNING_ALLOWED=NO build
```

[prepare.py](prepare.py)下载并校验 ONNX Runtime 1.22.0。下载受限时，把[官方包](https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.22.0/microsoft.ml.onnxruntime.1.22.0.nupkg)保存到 `ios/build/ort.nupkg` 后重跑。Xcode 的 Bundle selected plate models 构建阶段从[公共模型目录](../models/README.md)读取[默认配置](../models/selection.json)，打包检测器、已发布的端侧识别器、两款原版和模型清单。许可目录通过资源阶段复制。

要修改首次使用的模型，可在上面的 `xcodebuild` 命令中加入 `LPR_RECOGNIZER=cnn_ctc`，或在目标的 Build Settings 中添加同名自定义设置。原版模型可选 `cnn_ctc_ref` 或 `clearlpr`。对应的桌面引擎测试为 `bash ios/test.sh --recognizer cnn_ctc`。

上述构建只验证编译与链接。真机运行时打开 [Xcode 工程](HiggsLPR.xcodeproj)，在 Signing & Capabilities 选择开发团队和可用的 Bundle ID，连接 iPhone 验证相机流程。

## 图像与推理

| 模块 | 职责 |
| --- | --- |
| [SwiftUI](HiggsLPR/HiggsLPR.swift) 和 [Camera](HiggsLPR/Camera.swift) | 选择照片、采集相机帧、处理方向和叠框。切换图片或进入后台时重置连续帧状态 |
| [Bridge.mm](HiggsLPR/Bridge.mm) | 校验接口和字表，将图像转成 C++ 使用的像素与坐标 |
| [Runtime.hpp](HiggsLPR/Runtime.hpp) 和 [Core.hpp](HiggsLPR/Core.hpp) | 在串行队列复用 ONNX 会话，完成定位、透视校正、解码和连续帧复核 |

[系统架构](../docs/architecture.md) · [引擎测试](Tests/EngineTests.cpp) · [双端重放](../docs/validation.md#双端重放) · [推理策略消融](../experiments/inference/README.md)
