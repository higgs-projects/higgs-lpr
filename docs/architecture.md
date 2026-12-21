# 系统架构

Higgs LPR 把识别分成定位和读牌两步。检测器确定每块车牌在原图中的四角，识别器只处理校正后的整牌。训练时可以直接使用标注四角，两个模型能并行训练。评测时换用预测四角，就能量化定位误差对读号的影响。

```mermaid
flowchart TD
    A["相机帧或照片"] --> B["YOLO26s Pose"]
    B --> C["按每块牌的四角做透视校正"]
    C --> D["SpatialAttention 卷积主干"]
    D --> E["空间注意力 → 8 个字符位置"]
    D --> F["池化特征 + RGB 统计量"]
    E --> G["解码号码并计算字符分数"]
    F --> H["五类底色"]
    B --> I["候选筛选与排序"]
    G --> I
    I --> J["照片点选或相机连续帧复核"]
    J --> K["展示号码、底色和单双层布局"]
    H --> K
```

## 定位与校正

[检测器](../training/detector/train.py)从整车图同时预测外接框、检测分数、单双层类别和四个角点。外接框内可能包含车身，四角则直接描述斜拍车牌的边界。将左上、右上、右下、左下四点映射到矩形后，字符位置更容易对齐。双层牌保留两行布局。

手机快扫的输入长边为 384 像素，照片和复核用 640。等比缩放并居中补灰边后，模型输出的角点需先扣除补边，再除以缩放比例，才能回到原图取样。检测分低于 0.35、框过小或四角无法组成有效凸四边形时，跳过该候选。快扫最多处理 4 块，照片最多 12 块。

[PTN](../training/geometry/README.md) 可从外接矩形重新预测四角，用于 Python 离线对照。手机默认使用检测器输出的四角。

## 识别模型

| 网络 | 输入尺寸，宽 × 高 | 号码如何产生 |
| --- | --- | --- |
| [SpatialAttention](../training/recognition/spatial_attention/net.py) · 端侧 | 160 × 64 | 8 个字符位置并行汇集笔画特征，结合相邻字符的上下文逐位分类，同时预测底色 |
| [CNN + CTC](../training/recognition/cnn_ctc/net.py) · 轻量对照 | 168 × 48 | 卷积沿水平方向给出 21 组字符分数，合并相邻重复并去掉空白，得到可变长度号码 |
| [SVTR-T](../training/recognition/svtr/README.md) | 168 × 48 | 先局部后全局的视觉混合，沿宽度用 42 步 CTC 对齐 |
| [TransLPRNet](../training/recognition/translprnet/README.md) | 224 × 224 | 从 49 个视觉位置提取证据，结合已生成的前缀逐字解码 |
| [双尺度 Transformer](../training/recognition/dual_scale_transformer/net.py) · 教师 | 160 × 64 和 320 × 128 | 两路共用一套主干。8 个字符位置先交换上下文，再从高分辨率的 80 个局部特征中查找笔画。空间头同时提供辅助读号监督 |

教师从**原图同一组四角**分别裁出两种尺寸。放大 160 × 64 的裁图无法找回缩小时丢失的笔画。教师用于独立实验，移动端在[构建时选择](../models/README.md)一个单尺度识别器。

SpatialAttention 和 双尺度 Transformer 复用 [ClearBackbone](../training/recognition/layers/backbone.py) 和 [SpatialHead](../training/recognition/layers/spatial.py) 的实现，各自加载独立权重。SpatialAttention 和 双尺度 Transformer 的[颜色头](../training/recognition/layers/color.py)拼接 128 维视觉特征和 12 维 RGB 统计量，经过 64 维隐层预测黑、蓝、绿、白、黄。底色单独显示，解码器按字符分数决定号码。

CNN + CTC 从 BGR 裁图提取特征，读号分支沿高度池化，颜色分支通过卷积和全局平均池化输出五色分数。它没有循环层。

## 移动端模型接口

| 文件 | 输入 | 输出 |
| --- | --- | --- |
| `pose26.onnx` | RGB，`1 × 3 × H × W`，像素除以 255 | `plates [1,300,14]`，每行包含框 4 值、分数、布局和四角 8 值 |
| SpatialAttention | RGB，`1 × 3 × 64 × 160`，像素除以 127.5 再减 1 | `characters [1,8,83]` 和 `colors [1,5]` |
| CNN + CTC | BGR，`1 × 3 × 48 × 168`，`(x/255-0.588)/0.193` | `characters [1,21,86]` 和 `colors [1,5]` |
| SVTR-T | 与 CNN + CTC 相同 | `characters [1,42,86]` 和 `colors [1,5]` |
| TransLPRNet | RGB，`1 × 3 × 224 × 224`，像素除以 127.5 再减 1 | `characters [1,8,83]` 和 `colors [1,5]` |

所选权重以 `recog.onnx` 随包分发。[接口示例](../models/recognition/spatial_attention/interface.json)记录字表、空白索引、颜色顺序和识别权重摘要。CTC 从左到右先折叠相邻重复、再移除空白。八位置输出逐位取最大分数并删除空白，保留相邻重复字符。例如 `粤B88888#` 解码为 `粤B88888`，末尾的 `#` 是空白。

## 从候选到确认

1. **照片**按格式、检测分和字符均分筛选。检测分至少 0.40，非空字符均分至少 0.65，按两者乘积降序排列。
2. **相机**优先选择取景区内靠近中心的普通牌或新能源牌。自动确认要求检测分至少 0.53、字符均分至少 0.88、最低字符分至少 0.58。
3. **复核**要求连续三次读到同一号码，相邻间隔不超过 1.3 秒、位置接近。再用第三帧以长边 640 复读，仍满足条件才定格。连续帧可能共享反光和遮挡，仍需人工核对。

[Android 引擎](../android/app/src/main/java/dev/higgs/lpr/engine/)与 [iOS 引擎](../ios/HiggsLPR/Runtime.hpp)各自复用 ONNX Runtime 会话。两端共享模型文件，图像采样和筛选代码分别实现。[双端重放](../tests/README.md#双端重放)固定输入像素以检查实现差异。[Python 评测](research.md)直接用 OpenCV 校正，单独统计定位和读号效果。
