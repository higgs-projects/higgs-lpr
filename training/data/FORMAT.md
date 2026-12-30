# 车牌数据格式 plate/v1

本地图片集合可以独立搬迁。读取时只需要该目录里的 `labels.jsonl` 和 `images/`。文件名按图片原始字节的 SHA-256 生成，前两位用于分目录，扩展名按实际编码确定。原图不重新压缩。清单和溯源文件含车牌信息，请仅在授权范围内使用。

## 实拍整车图和识别引用

`lpr/v2` 的 `manifests/detection/<split>/labels.jsonl` 使用同一标注结构，增加 `storage=originals`。`source` 指定白名单中的 ZIP，`image` 是 ZIP 内成员名，`sha256` 对应解压后的文件字节。优先按摘要读取 `datasets/<source>/images/<前两位>/<sha256>.jpg`，缺失才访问 ZIP。`origin_split` 和 `subset` 分别保留来源划分和子集。独立裁图使用本地文件。读取关联车牌时，用 `training.data.manifest.samples` 传入识别库、划分和 `scenes` 整车库，再调用样本的 `read(size)`。

识别清单为 `plate/ref-v1`。每块牌保存父图 `scene_sha256`、从零起算的 `plate_index` 和基准裁图 `sha256`。按整车清单中的图片顺序和 `plates[]` 顺序一一对应。号码、颜色、四角、来源和子集从整车记录读取。错序、多行或缺行均报错。独立裁图沿用 `plate/v1`。

## 读取本地样本

`labels.jsonl` 使用 UTF-8，每行对应一张图。用 Python 读取训练集第一张图并校验文件内容的示例如下。运行位置为数据版本目录，示例使用默认布局。

```python
from pathlib import Path
import hashlib
import json

folder = Path("train").resolve()
with (folder / "labels.jsonl").open(encoding="utf-8") as stream:
    sample = json.loads(next(stream))
path = (folder / sample["image"]).resolve()
assert path.is_relative_to(folder)
assert hashlib.sha256(path.read_bytes()).hexdigest() == sample["sha256"]
print(sample["kind"], sample["width"], sample["height"], len(sample["plates"]))
```

| 字段 | 含义 |
| --- | --- |
| `schema` | 固定为 `plate/v1` |
| `split` | `train` 用于训练，`val` 用于选模，`test` 用于单独评测 |
| `time_of_day` | 可选。整张图的实际拍摄时段，`day`、`night` 或 `unknown`，省略按未知处理。见[自采数据验收](README.md#自采数据的昼夜验收) |
| `source` | 原始来源代号，v2 来源索引在 `datasets/<source>/index.jsonl` |
| `kind` | `scene` 表示包含车牌位置的场景图，`crop` 表示已有号码的车牌裁图，`color` 表示仅有颜色监督的裁图 |
| `image` | 相对路径、ZIP 内成员名或关联车牌的逻辑路径，禁止路径越界 |
| `sha256` | 文件字节或关联车牌的基准 PNG 字节摘要，64 位小写十六进制 |
| `width`、`height` | 忽略 EXIF 方向解码后的原始像素宽高 |
| `plates` | 场景图允许零块或多块，裁图恰好一块 |

在场景和读号裁图中，`number` 是 7 或 8 个字符，使用大写字母，去掉空格与分隔点。`color` 可为黑、蓝、绿、白、黄，未知用 `null`。`double_row` 为布尔值，裁图若未知可填 `null`。场景图的 `corners` 为四组 `[x,y]` 像素坐标，左上角为原点，向右、向下为正，依次为左上、右上、右下、左下。裁图的 `corners` 固定为 `null`，只用于读号。可选的 `plate_type` 保留原始车型或牌型标签。

颜色库单独使用 `kind="color"`。每图恰好一块牌，`color` 必填，`number` 和 `corners` 均为 `null`，只在有明确版式标注时填写 `double_row`。若图像与已知读号样本字节完全相同，可在牌对象内保存 `number_sha256`，仅用于排重和分组。只有 train 和 val 两组。分组摘要仍需按敏感信息保管。

## 任务与来源

定位库只收录 `scene`，一张图可以有多块车牌。确认无牌的场景用空数组 `plates: []`。号码库只收录 `crop`。带 `scene_sha256` 和 `plate_index` 的记录通过父图和牌序号取图。`image` 中的 `images/rectified/…` 是逻辑路径。建库时在内存中生成 160 × 64 PNG 的摘要用于去重和划分校验，保留原有尺寸和摘要，不写出 PNG。整车与裁图必须同组，每个父图标注只能生成一条裁图记录。

[任务校验](tasks.py)对照 `metadata/dataset.json` 中的计数和分组摘要，检查车牌号码、文件内容和父图关联。底色来自辅助库时，`color_source="color"` 表示颜色与同组、同文件摘要的颜色库记录相符。

`datasets/<source>/index.jsonl` 记录原始文件名、来源划分和子集。`benchmarks/<source>.json` 定义分来源评测范围，`metadata/release.json` 保存本次发布的索引摘要与样本数。详情见[数据划分](README.md)。

集合摘要的计算方式为先输入完整的 `labels.jsonl` 字节，再按清单顺序输入每张图片 SHA-256 的 32 字节二进制值，最后取 SHA-256 的十六进制结果。移动目录不改变摘要。保持同一号码的不同照片在同一集合中，禁止同图在多个集合重复。摘要无法判断近似帧、错标或预训练时是否见过某辆车。

## 本地来源

`custom` 仅接收自采或自主标注数据。带标注的目录使用分组内的 `labels.jsonl` 和 `split`，Mac 导入批次使用 `split="test"`。`custom` 只用于测试。昼夜字段 `time_of_day` 取 `day`、`night`、`unknown`。历史整车图用 [SHA-256 关联表](README.md#自采数据的昼夜验收)补充时段。
