# Higgs LPR · macOS

macOS 14+，支持 Apple Silicon 和 Intel。离线识别单张照片或整个目录。点「试用示例照片」可检查内置模型。

| 操作 | 用法 |
| --- | --- |
| 多选照片 | ⌘O 打开选择器，按住 ⌘ 逐张选择或按住 Shift 连选 |
| 导入文件夹 | ⇧⌘O 选择一个或多个目录，递归扫描子目录，跳过隐藏文件、软件包和目录中的符号链接 |
| 追加到队列 | 从 Finder 拖入图片和文件夹，同一路径只加入一次。暂停会让当前图片完成，点继续处理余下图片 |
| 查找和核对 | 按文件名或车牌号搜索，按状态筛选。选中行看原图、车牌局部和定位框。多牌图可点框切换，铅笔按钮修正号码 |
| 切换模型 | 更换识别模型后经确认重跑整个列表，原有修正会被清除。预览区注明强光、单行、格式或警牌补读 |
| 识别设置 | 批处理结束后点调节图标或按 ⌘,，修改[识别参数](../shared/inference/settings.md)。已有结果保留 |
| 加入复核 | 预览区选中目标牌，点「加入复核」。漏检照片可手动画框 |
| 批量复核 | 按状态或号码筛选，点「批量复核」保存当前列表中已处理的照片 |
| 样本复核 | 复核 Mac 照片或[手机采集包](../../docs/collection.md)，校正四角、号码、底色和版式，确认后点「导入测试集」 |
| 摄像头 | 手动拍照或多帧一致后自动复核，默认三帧，结果追加到列表。摄像头窗口关闭后恢复之前的批量进度 |
| 导出结果 | ⌘E 导出整个列表的 UTF-8 CSV。每块牌一行，未定位、失败及尚未处理的图片也有状态行 |

「待核对」可查看裁图、候选号码及异常原因。「未定位」表示没有可用框，「失败」表示读取或推理出错。筛选决定批量复核范围，CSV 始终导出全部结果。关闭窗口前导出列表，样本复核进度另存本机。

Mac 的本地照片和摄像头画面经确认后写入 `custom/batches/<批次 ID>/macos/test/`。同图候选可逐牌确认、修正或排除，已确认的车牌合并到一条整车标注。内置示例、失败和未处理的文件不会加入。详见[采集与导入](../../docs/collection.md#mac-识别列表)。

## 识别模型

在 Xcode 的 Debug 配置中将 `LPR_CANDIDATE` 设为训练运行目录的绝对路径，即可[试用候选模型](../../training/configs/README.md#试用与人工复核)。Release 构建沿用公共模型。

点窗口顶部「识别模型」切换。首次启动默认用 SpatialAttention，之后记住上次选择。所有已打包的识别器共用 YOLO26s Pose。格式异常、低置信度双层框和疑似警牌按需用原版 CNN + CTC [补读](../../docs/architecture.md#原版-cnn--ctc-补读)。CSV 的模型列记录实际读号的模型，备注列标出补读原因。

| 模型 | 构建默认值 | 用途 |
| --- | --- | --- |
| SpatialAttention | `spatial_attention` | 默认。八个字符位置并行读号 |
| CNN + CTC | `cnn_ctc` | 轻量模型，86 类字表，21 步序列 |
| SVTR-T（需另行导出） | `svtr` | 局部和全局视觉特征，42 步 CTC |
| TransLPRNet（需另行导出） | `translprnet` | 根据已识别字符逐字解码 |
| 原版 CNN + CTC | `cnn_ctc_ref` | [原版识别权重](../../models/reference/we0091234/source.json)，78 类字表，双层车牌先拆行再左右拼接 |
| 原版 ClearLPR | `clearlpr` | [官方联合训练权重](../../models/reference/SunlifeV/source.json)，只读号码，预览显示「未提供底色」，CSV 底色留空 |

「预览第 N 轮」指打包所用的检查点。[更新模型](../../models/README.md#mac-实验模型)后需重新构建应用。

## 构建

安装 Xcode，在项目根目录执行。首次构建使用 [Apple 平台依赖脚本](../ios/prepare.py) 下载并校验 ONNX Runtime 1.22.0。若 iOS 构建已缓存 `apps/ios/build/ort.nupkg`，会复用它。

```bash
bash apps/macos/build.sh
open "apps/macos/build/DerivedData/Build/Products/Release/Higgs LPR.app"
```

同时生成 `apps/macos/build/Higgs-LPR-macOS.zip`，包含本地签名的通用应用。公开分发需另行完成 Developer ID 签名和公证。要更改首次启动的识别器，使用 `LPR_RECOGNIZER=cnn_ctc bash apps/macos/build.sh`。

开发时先执行 `python3 apps/ios/prepare.py --macos`，再打开 [Xcode 工程](HiggsLPR.xcodeproj)。[模型脚本](bundle.sh) 从 [公共模型库](../../models/README.md) 读取权重。Mac 和 iPhone 共用 [相机与图像解码](../ios/HiggsLPR/Camera.swift)、[桥接层](../ios/HiggsLPR/Bridge.mm) 和 [推理引擎](../shared/inference/Runtime.hpp)。

## 验证

`bash apps/macos/test.sh` 构建并启动调试版，逐一加载所有已打包的识别器并处理同一批图片，检查多选导入、递归查找、去重、损坏文件、暂停与继续、查找、修正和 CSV。输出包含识别数、整牌读对数和补读数。测试使用临时目录，不请求摄像头权限，结束后自动退出。

[推理策略消融](../../experiments/inference/README.md) · [评测方法](../../docs/research.md)
