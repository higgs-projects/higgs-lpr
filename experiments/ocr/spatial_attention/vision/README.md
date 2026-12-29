# SpatialAttention 逐层解冻

固定训练数据和损失，从同一份 ClearLPR 读号权重分别训练三次，比较解冻范围对整牌、八位牌和模糊首字的影响。这里的组名独立于[三模型 A–F](../../README.md)。

| 组 | 训练模块 | 初始学习率 |
| --- | --- | --- |
| A · ClearLPR | 固定读号网络，作为配对参照 | — |
| B · attention | 生成 8 张位置注意力图的三层卷积 | 3e-5 |
| C · last | B 加主干最后两个残差块 | 新增层 1e-5 |
| D · full | C 加主干前六层、位置上下文、共享分类器 | 早期主干 3e-6，上下文与分类器 1e-5 |

[训练器](train.py)缓存 160 × 64 RGB 像素，每批重新提取特征。固定 BatchNorm 统计和[上一轮](../README.md#全量消融与选模)的颜色头，允许更新解冻层的仿射参数。只优化八位置交叉熵，含空位。AdamW，余弦退火，梯度范数上限 2，批量 32，共 15 轮。

## 数据和选模

- **划分**　[按号码、裁图和原图摘要分组](../../../../training/sampling/cohort.py)，排除留出冲突。每组用最小号码和种子 3912 做稳定散列，约 5% 作为开发集。主训练池每轮抽 262,144 次，单省上限 30%，15 轮覆盖全部训练图。
- **分层**　各来源按训练样本第 20 百分位划分暗光、低细节、弱垂直边缘和小牌。指标依次为灰度均值、拉普拉斯方差、水平与垂直梯度绝对均值之比、原图车牌上下边平均长度。无角点时跳过尺寸分组。各组可重叠。
- **选模**　原验证集整牌全对率占 50%，开发集来源宏平均占 25%，开发集四个成像分组各分皖与非皖后的宏平均占 25%。空组跳过，同分取较早轮次。另记长度、首字、余串、重复字符、纠正及新增误读。

## 运行与恢复

示例依赖上一阶段新运行的完成日志、六组评测、颜色权重及原版报告。归档的 `spatial-02` 仅保留清单、完成日志和独立的颜色权重。历史对比见 `training/output/spatial-03/comparison.md`。`--after` 指向实际前置运行名。保留 `queue.log`，供[首字实验](../province/README.md)判断完成状态。

```bash
module=experiments.ocr.spatial_attention.vision
run=spatial-03-next
uv run --offline --locked --no-sync python -Bu -m "$module" plan --run "$run" --after spatial-02-next
uv run --offline --locked --no-sync python -Bu -m "$module" queue --run "$run" --after spatial-02-next \
  >> "training/output/$run/queue.log" 2>&1
```

`plan` 核对划分和每轮抽样，`queue` 在前置实验完成后依次训练三组。`--run` 是本轮新名称，`--after` 是上一步的名称。

中断后重跑原 `queue` 命令。`training/output/<run>/` 内，`split.json`、`orders.json`、`cache.json` 记录划分、采样和质量分组。`rgb.npy` 约 10.65 GB，`index.npz` 含号码，仅供本地研究。

`comparison.md` 按来源汇总，`comparison.json` 另列字表内指标和[达标缺口](../../../../docs/research.md#判断是否达标)。各组在同级 `<run>-<组名>/` 下保存 `recognition/` 断点、验证记录和 `models/` 导出文件。
