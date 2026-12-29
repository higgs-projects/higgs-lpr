# SpatialAttention 省份首字消融

对比独立首字监督、易混淆字损失和裁框扰动。检查哪些省份的首字改善，整牌全对率是否同步提高。

## 对照与变量

采用[逐层解冻实验](../vision/README.md#数据和选模)验证分最高的解冻范围，同分时按 `attention`、`last`、`full` 顺序选择。四组独立从 ClearLPR 启动，沿用同一冻结颜色头、八位置交叉熵和分层学习率。

| 组名 | 实验设计 |
| --- | --- |
| prefix | 在位置上下文混合前取第一个视觉槽，连接独立的 31 类余弦分类头。用原字符分类器的省份权重初始化，学习率 1e-4。首字交叉熵权重 0.10。 |
| confusion | 在主模型首位的省份得分中，逐样本选得分最高的错误省份。附加损失为 0.05 × max(0, 1 + 错字得分 − 真字得分)。已拉开间隔的样本没有额外惩罚。 |
| jitter | [裁框扰动配方](../../recipes/crop_jitter.toml)默认对 50% 的训练裁图做透视扰动。四角共用水平和垂直各 ±2 像素的均匀平移，每角每轴再独立偏移 ±1 像素，越界复制边缘。 |
| combined | 同时使用以上三项，参数与各单项组相同。 |

这里的 `jitter` 改变整块车牌的裁图位置。[三模型 D 组](../../README.md#对照设计)改变字符形状，两项分别验证。

首字损失只作用于有省份标注的样本。辅助头仅用于训练，不随 ONNX 导出。扰动限于训练时的 160 × 64 裁图。验证和测试用未扰动的标注裁图，无检测、补读或格式修正。

## 数据与执行

复用 `spatial-03` 的缓存和采样顺序。训练 307,904 张，开发 16,312 张，验证 22,438 张。种子 3912，批量 32，每轮抽取 262,144 次，15 轮覆盖训练池。各组串行使用 MPS 训练，CPU 评测 ONNX。

```bash
module=experiments.ocr.spatial_attention.province
run=spatial-04-next
uv run --offline --locked --no-sync python -Bu -m "$module" plan --run "$run" --after spatial-03-next
uv run --offline --locked --no-sync python -Bu -m "$module" queue --run "$run" --after spatial-03-next
```

`--run` 是本轮新名称，`--after` 指向实际解冻实验。若使用已保存的 `spatial-03`，两行都改为 `--after spatial-03`。`plan` 固定输入，`queue` 等待上轮完成并释放锁，核验报告后开始训练。中断后重复 `queue` 从完整轮次恢复。队列停止后用 `report` 重建汇总。

## 阅读结果

在 `training/output/<run>/` 查看以下文件。

| 文件 | 内容 |
| --- | --- |
| `status.json` | 当前阶段。各组日志在同级 `<run>-<组名>.log` |
| `comparison.md`、`comparison.json` | 各来源对比 ClearLPR、上轮三组和本轮四组，差值单位为百分点 |
| `provinces.csv` | 各省首字及整牌准确率，取值 0–1，无样本留空 |
| `matrices/<来源>/<模型>.csv` | 行为真实省份，列为预测首字，含其他字符、空读及无有效裁图 |
| `baselines/` | 按相同裁图复算的对照结果，保留原报告 |

[指标与分母](../../../../docs/research.md#指标与分母) · [三模型 A–F](../../README.md)
