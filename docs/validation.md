# 验证与排错

先用[单张 Demo](../tests/README.md)复现问题，再固定输入，逐步替换定位、读号或应用规则。[评测方法](research.md)列出各步骤的分母。

| 现象 | 优先检查 |
| --- | --- |
| 同一批标注裁图微调后读错更多 | 用[训练消融](../experiments/ocr/README.md)核对权重、配方、验证选模和首字混淆矩阵 |
| 裁图正确，整车错误 | 对照标注与预测四角，检查漏检、边缘裁切、格式校验及候选排序 |
| 补读后正确数上升 | 用[推理消融](../experiments/inference/README.md)逐图核对救回、误伤、新增误读及配对耗时 |
| 号码或底色整体错位 | 核对 ONNX 摘要、字表、空白索引和颜色顺序，运行[模型包测试](../training/checks/test_bundle.py) |
| Python 与应用不同 | 对比校正像素。Python 一次投影，手机先按四边形尺寸采样再缩放，还会筛选和补读 |
| Android 与 iOS 不同 | 先做[双端重放](#双端重放)，再查相机旋转、裁切和色彩转换 |

## 为什么检测匹配后还会读错

同一识别器在[合成测试](../training/README.md#快速验证)的四张标注裁图上全对。检测训练尺寸为 128 和 640 时均匹配 4/4，用预测四角读号却分别只有 0/4 和 3/4。前者把首个 1 都读成 7。区域重叠率高仍可能损失边缘笔画。此例仅用于排错。

## 验证范围

- **代码**　在根目录运行 `uv run --locked -m unittest discover -s training/checks` 和 `uv run --locked -m unittest experiments.inference.test_ablation`。平台构建见 [Android](../android/README.md)、[iOS](../ios/README.md)、[macOS](../macos/README.md)。
- **真机**　检查相机权限、相册方向、切换车牌、前后台恢复和持续运行。按会话记录首次正确确认 P50/P95、误确认及超时，另测无牌误报。
- **历史**　验证同车去重、多车分别入列、重启回看、修正与删除。第 201 条淘汰最早记录，多牌共用的照片在最后一条记录移除后释放。[样本采集](collection.md)单独验证。

## 夜间强光

原图分别走照片、连续扫描和严重发热路径。覆盖左灯、右灯、双侧亮光、暗光、白天和无牌画面。记录检测分、四角、扩框方向、补读标记、号码、最低字符分和底色。高分冲突核对两次扩框读数。同一帧的多次增强只计一次。

## 远距连续扫描

固定同一套检测和识别权重，分别记录全图快扫、两级中心补扫和第三次命中后复核的结果。基准重放仍以三帧为一组，分别统计正确确认、错误确认和未确认。另用四帧序列验证漏读容忍。单帧照片识别不经过连续确认逻辑。

- **原图重放**。选 CCPD2019 的 `fn` 和 CCPD2020 的 `green` 测试图，跳过有问题标记的记录，要求车牌中心位于画面中央 78% 宽、36% 高的区域。按四角的水平跨度占图像长边的比例分为 ≤8%、8% 至 13% 和 >13% 三组。每组按索引顺序用 `random.Random(3912).sample` 最多抽 32 张。每张原图重复送入三次，间隔 300 毫秒，每组帧开始前清空跟踪状态。
- **模拟远距**。从上述两个测试子集中分别选取无问题标记、标注水平跨度至少 180 像素的图片，用 `random.Random(1207).sample` 各抽 24 张。整图等比缩小，车牌宽度依次循环设为 60、72、96 像素。将车牌中心对齐到 1080 × 1920 画布中心，三帧分别偏移 `(-4, 0)`、`(0, 2)`、`(4, -1)` 像素，间隔 300 毫秒。
- **真机复测**。同一辆车保持相同距离和光线，记录实际采集尺寸、原帧车牌宽度、首次正确确认时间、漏读和误读。加入手持抖动、逆光及近远车同时入框的场景。模拟缩小无法覆盖相机对焦、曝光和运动模糊。
- **连续确认**。重放「正确、空帧、正确、正确」，只允许在第四帧复核。再插入连续两次漏读、不同的高分号码、位置跳变或超过 1.3 秒的有效读数间隔，均应重新计数。同一时间戳不能累计两次。
- **功耗**。空画面以 300 毫秒间隔输入 60 个采样帧，应触发 30 次中心补扫、10 次高清补扫。跟踪期间应允许及时补扫，跳过高清帧时避免把已确认的远牌当作新目标。真机分别记录空场景、近车、远车连续运行时的温度等级、耗电和确认延迟，检查严重发热时禁用补扫以及降温后恢复。

## 双端重放

[正式发布前](../training/configs/README.md#试用与人工复核)可传 `--candidate training/output/<run>` 直接试用候选权重。

在 Mac 上把同一帧像素交给 Android Java 和 iOS C++ 引擎，比较首选号码、底色、布局和候选数。重放使用完整手机模型包，包含[暗光与强光处理](architecture.md#暗光与强光)。选中模型的端到端结果可能包含 CNN + CTC 补读，单模型精度应使用独立评测。需要 JDK 17+、clang++ 和[桌面 ONNX Runtime JAR](https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime/1.22.0/onnxruntime-1.22.0.jar)。

```bash
python3 ios/prepare.py
export PLATE_ORT="$PWD/android/tools/cache/onnxruntime-1.22.0.jar"
uv run --no-group train -m training.checks.mobile_parity
uv run --no-group train -m training.checks.mobile_parity --recognizer spatial_attention --switch-to cnn_ctc
uv run --no-group train -m training.checks.mobile_parity --recognizer clearlpr --switch-to cnn_ctc_ref
uv run --no-group train -m training.checks.mobile_parity /path/to/car.jpg
```

将 `PLATE_ORT` 指向已下载的 JAR。无参数时检查空白帧、CCPD 绿牌实拍和合成蓝牌。加 `--switch-to` 后，两端在同一进程内切换识别器再切回，分别重放相同输入。桌面重放能隔离推理差异，相机与实际延迟需在手机上验证。
