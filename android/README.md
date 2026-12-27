# Higgs LPR · Android

Android 9+，支持 ARM64、ARMv7 和 x86_64，应用 ID 为 `dev.higgs.lpr`。应用无网络权限。系统相册可能从云端获取选中的照片。

## 扫描与回看

- **相机**　远处车牌放在取景框中央。默认四帧内三次同号后高清复核。点「已扫」回看最近 50 个不同号码，相机继续扫描。
- **变焦**　自动扫描从 1× 渐进放大，优先在原生长焦倍率停留，无长焦信息时尝试 2×、3×（如支持），再平滑缩回。双指缩放或点倍率可接管，点「手动变焦」恢复自动。取景器左下角显示倒计时、核对状态或温度提示。
- **放大条件**　开启自动识别和自动变焦后，首次在 1× 等待 2.4 秒，至少连续 5 次采样没有待确认的号码才放大。回到 1× 或只见已扫车辆时通常等待 6 秒。核对新号码时保持倍率，Android 10 及以上按系统温度等级调节，轻度或中度发热时降频，严重及以上暂停自动搜索。Android 9 使用常规采样间隔。
- **连续扫描**　自动变焦下，复核成功后平滑缩回 1×。途中发现新车牌就暂停，等待 300 毫秒后重新累计确认帧。手动锁定时始终保留所选倍率。
- **去重与功耗**　已确认的号码至少保留 8 秒，之后要在完整检测中消失才解除跟踪去重。变焦时约每 360 毫秒做一次 384 尺寸定位，轻度发热时改为 600 毫秒。独立车牌框多于已确认号码时直接停下，否则最多快读两个框区分新旧号码。快读不计入确认、历史或采集。温度达到严重或危急时，复核成功后的缩回过程跳过推理。
- **镜头状态**　根据 1× 时的物理镜头、焦距和传感器宽度估算长焦档位。优先读取实际物理镜头和传感器裁切区域。缺少裁切数据时标为估计，缺少镜头信息时显示未知。系统决定实际用哪颗镜头，弱光或近距离时可能仍用主摄。
- **照片**　用「上一块 / 下一块」切换车牌。双指缩放 1–8 倍，单指拖动，双击局部放大到 3 倍或复原。读号失败仍显示可用裁图和原因。
- **模型**　点顶部模型名切换[识别器](../models/README.md)或打开[识别设置](../inference/README.md)。切换模型会重读当前照片，清除手动修正前会询问。
- **历史和采集**　右上角时钟可回看、修正或删除[最近 200 条记录](../docs/architecture.md#手机识别历史)。照片和通过复核的实时读数默认另存入本机[样本采集](../docs/collection.md)，可关闭或分包导出。

## 构建与验证

用 Android Studio 打开 `android/`，准备 Python 3.9+、JDK 17 或 21、Android SDK Platform 35 和 Build Tools 35.0.0。在项目根目录执行以下命令。

```bash
cd android
./gradlew :app:testDebugUnitTest :app:assembleDebug
./gradlew :app:assembleDebug -PLPR_RECOGNIZER=cnn_ctc
```

Windows 使用 `gradlew.bat`。调试包位于 `app/build/outputs/apk/debug/app-debug.apk`。首次构建需要下载 Gradle 和依赖，发布包需自行签名。

## 模型资产

用 `assembleDebug -PLPR_CANDIDATE=/绝对路径/运行目录` [试用候选模型](../training/configs/README.md#试用与人工复核)。Release 构建请移除该参数。

Gradle 从[公共模型目录](../models/README.md)读取[默认配置](../models/selection.json)。第二条命令将首次使用的模型改为 CNN + CTC，四款模型均随包提供。打包使用 Python 标准库，解释器默认 `python3`，可传 `-PPYTHON=python`。生成文件位于 `app/build/generated/plateAssets/`。

构建时可用 `-PLPR_RECOGNIZER=cnn_ctc_ref` 或 `-PLPR_RECOGNIZER=clearlpr` 指定原版为默认值。可选参数 `-PLPR_REFERENCE=true` 在结果页额外显示“对比原版”快捷键，使用原版 CNN + CTC 重读当前照片。已选该模型时隐藏快捷键。更新权重后运行[双端重放](../docs/validation.md#双端重放)。

## 引擎与验证

[CameraFeed](app/src/main/java/dev/higgs/lpr/CameraFeed.java) 用 CameraX 采集最新帧。[PlateEngine](app/src/main/java/dev/higgs/lpr/engine/PlateEngine.java) 负责定位、读号、[按需补读](../docs/architecture.md#原版-cnn--ctc-补读)，[Stability](app/src/main/java/dev/higgs/lpr/engine/Stability.java) 负责连续确认。[ScanHistory](app/src/main/java/dev/higgs/lpr/ScanHistory.java) 将记录保存在私有免备份目录。

[推理策略消融](../experiments/inference/README.md) · [单元测试](app/src/test/java/dev/higgs/lpr/engine/) · [组件许可](../models/licenses/NOTICE.txt)

### Android 引擎批量检查

在项目根目录执行，`PLATE_ORT` 指向[双端重放](../docs/validation.md#双端重放)所用的桌面 JAR。

```bash
mkdir -p android/tools/cache/classes
javac --release 17 -encoding UTF-8 -cp "$PLATE_ORT" -d android/tools/cache/classes \
  android/app/src/main/java/dev/higgs/lpr/engine/*.java android/tools/ScanFolder.java
python3 -m training.bundle --output android/tools/cache/staged-models --recognizer cnn_ctc
java -cp "android/tools/cache/classes:$PLATE_ORT" ScanFolder android/tools/cache/staged-models /path/to/photos
```
