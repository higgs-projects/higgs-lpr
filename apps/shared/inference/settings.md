# 三端识别设置

手机点顶部模型名 →「识别设置」。Mac 点模型右侧的调节图标或按 ⌘,，批处理结束后可修改。每台设备的所有模型共用一份本地设置。

「保存」从下一张图或下一次扫描生效，已显示的结果和人工修正保留。退出设置后重新计帧。「恢复默认值」只改草稿，需保存才生效。

| 设置 | 控制内容 |
| --- | --- |
| 读号与筛选 | 检测分、字符均分和第二位 0 转 O。定位成功但读号失败时保留裁图和原因 |
| 稳定读数 | 自动确认、强光补读与高分读数保护的门槛 |
| 强光与暗光 | 强光补扫用于重新定位，暗牌提亮和强光 CTC 补读作用于读号 |
| 自适应扩框 | 暗牌、亮边、高清复检和警牌快扫的取图边距 |
| 原版 CNN + CTC | 分别启停格式异常、疑似双行牌和警牌补读，配置验收及替换阈值 |
| 实时扫描 | 2 至 5 帧确认，默认 3 帧。警牌确认可关闭，中心高清补扫仅手机可调 |

阈值按整数百分比输入，亮度范围为 0–255，边距按原牌宽度计算。降低门槛可能增加误读。功耗保护和重试上限始终有效。

[默认流程与触发条件](../../../docs/architecture.md) · [推理策略消融](../../../experiments/inference/README.md) · [历史回放结果](../../../experiments/inference/results.md)

## 维护参数

[规则表](generate_rules.py)统一定义字段、单位、范围、默认值和联动约束。修改后从根目录生成并校验 [Java](../../android/app/src/main/java/dev/higgs/lpr/engine/Rules.java) 和 [C++](Rules.hpp) 定义。

```bash
python3 apps/shared/inference/generate_rules.py
python3 apps/shared/inference/generate_rules.py --check
```
