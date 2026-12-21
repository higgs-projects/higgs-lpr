# Higgs LPR · Android

应用 ID 和命名空间均为 `dev.higgs.lpr`。支持 Android 9 及以上，覆盖 ARM64、ARMv7、x86_64。应用在设备上完成识别，无网络权限。系统相册可能从云端获取用户选中的图片。

## 从取景到识别

- [CameraFeed](app/src/main/java/dev/higgs/lpr/CameraFeed.java) 使用 CameraX 采集和旋转画面。实时流只保留最新帧，后台串行推理，采样间隔至少 300 毫秒。
- [PlateEngine](app/src/main/java/dev/higgs/lpr/engine/PlateEngine.java) 复用两个 ONNX 会话。检测器定位四角，识别器从校正后的整牌同时读取号码和底色。
- [Stability](app/src/main/java/dev/higgs/lpr/engine/Stability.java) 检查三次读数和位置，再以更高分辨率复核。[MainActivity](app/src/main/java/dev/higgs/lpr/MainActivity.java) 负责叠框、切换车牌、修正和复制。

点“开启相机”后将车牌置于取景区中央，也可以选“拍照识别”或“相册”。有多块车牌时用“上一块 / 下一块”切换。修正只影响界面和复制内容。

## 构建与验证

用 Android Studio 打开 `android/`，准备 Python 3.9+、JDK 17 或 21、Android SDK Platform 35 和 Build Tools 35.0.0。在项目根目录执行以下命令。

```bash
cd android
./gradlew :app:testDebugUnitTest :app:assembleDebug
./gradlew :app:assembleDebug -PLPR_RECOGNIZER=cnn_ctc
```

Windows 使用 `gradlew.bat`。调试包位于 `app/build/outputs/apk/debug/app-debug.apk`。首次构建需要下载 Gradle 和依赖，发布包需自行签名。

## 模型资产

Gradle 从[公共模型目录](../models/README.md)读取[默认配置](../models/selection.json)。第二条命令仅对本次构建选择 CNN + CTC。打包使用 Python 标准库，解释器默认 `python3`，可传 `-PPYTHON=python`。生成文件位于 `app/build/generated/plateAssets/`。

需要在同一照片上对照上游模型时追加 `-PLPR_REFERENCE=true`，应用会带上 `recog_cnn_ctc_ref.onnx` 并显示“对比原版”。普通包只带检测器和选中的识别器。更新权重后运行[双端重放](../docs/validation.md#双端重放)。

[推理与筛选规则](../docs/architecture.md) · [单元测试](app/src/test/java/dev/higgs/lpr/engine/) · [组件许可](../models/licenses/NOTICE.txt)

## Android 引擎批量检查

在项目根目录执行，`PLATE_ORT` 指向[双端重放](../docs/validation.md#双端重放)所用的桌面 JAR。

```bash
mkdir -p android/tools/cache/classes
javac --release 17 -encoding UTF-8 -cp "$PLATE_ORT" -d android/tools/cache/classes \
  android/app/src/main/java/dev/higgs/lpr/engine/*.java android/tools/ScanFolder.java
python3 -m training.bundle --output android/tools/cache/staged-models --recognizer cnn_ctc
java -cp "android/tools/cache/classes:$PLATE_ORT" ScanFolder android/tools/cache/staged-models /path/to/photos
```
