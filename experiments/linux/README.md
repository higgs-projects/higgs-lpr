# Linux 双 GPU 训练

每张 GPU 运行一个独立的识别实验。两个进程读取同一份数据，各自更新模型和优化器。训练使用 FP32。单个实验的有效批量保持不变。

## 服务器环境

项目在 `/work/higgs/higgs-lpr`，数据在 `/work/datasets/lpr`。启动器直接使用项目的 uv 虚拟环境。手工运行 uv 时先加载路径。

```bash
cd /work/higgs/higgs-lpr
source experiments/linux/env.sh
uv sync --locked --python 3.12
uv run --locked -m training paths
nvidia-smi
```

## 两卡并行

先在项目根目录运行以下自检。两组分别读取封存训练池前两轮的各 1,024 条采样和独立的 128 条验证样本，检查梯度、断点重载及 ONNX 导出。所有自检权重写到临时目录。

```bash
experiments/linux/run 0 smoke slow & p0=$!
experiments/linux/run 1 smoke isolated & p1=$!
wait "$p0"
wait "$p1"
```

下面的命令会启动全量训练。每行提交一个用户级 systemd 服务，SSH 断开后仍会运行。每张卡按参数顺序串行执行，不同卡并行。请先核对其他机器的任务，避免重复训练。

```bash
experiments/linux/run start 0 context slow gated
experiments/linux/run start 1 context isolated
```

[上下文消融](../ocr/spatial_attention/context/README.md)依赖 `training/output/` 下的 `baselines/spatial-02-color`、`ocr-05-spatial-attention-d/run.json` 和 `ocr-05/module-swap/*.csv`。共享 `context-06/pool` 的原始数据与每轮采样顺序，缺少时先串行构建。每个分组独立保存到 `context-06-<arm>`，每轮更新 `recognition/last.pt`。用相同命令重新提交即可按整轮恢复。汇总表只纳入完成全部评测的组。跨机器只同步固定输入，分别保留 CUDA 与 MPS 的计划、断点和成绩。

普通识别训练也可以分别指定 GPU。选择一个未占用的卡号和新的运行名，其他参数与 [training train](../../training/README.md) 一致。

```bash
experiments/linux/run start 0 train ctc-p40-01 --recognizer cnn_ctc --recipe mixed --recognition-batch 32 --color
experiments/linux/run start 1 train svtr-p40-01 --recognizer svtr --recipe mixed --recognition-batch 32 --color
```

启动器按显卡 UUID 加锁，进程内目标卡显示为 cuda:0。再用分组锁或运行名锁防止两卡写同一输出。锁只约束本项目启动器，其他 GPU 程序仍需通过 `nvidia-smi` 确认。普通训练的断点能力由各模型训练器决定。

## context-06 开机续训

在服务器首次生成 CUDA 计划和训练池后执行一次。以下配置对应 GPU 0 依次跑 Slow、Gated，GPU 1 跑 Isolated。先用 `loginctl show-user "$USER" -p Linger` 确认 `Linger=yes`，这样开机后无需 SSH 登录。

```bash
set -e
root=training/output/context-06
test -s "$root/pool/seal.json"
test -s "$root/plan.json"
digest=$(sha256sum "$root/plan.json" | cut -d' ' -f1)
printf 'PLAN_SHA256=%s\nARMS="slow gated"\n' "$digest" > "$root/gpu-0.env"
printf 'PLAN_SHA256=%s\nARMS="isolated"\n' "$digest" > "$root/gpu-1.env"
install -Dm644 experiments/linux/higgs-lpr-context@.service ~/.config/systemd/user/higgs-lpr-context@.service
systemctl --user daemon-reload
systemctl --user enable --now higgs-lpr-context@{0,1}.service
```

首次启用时，若同卡已有 `higgs-lpr-gpu-*` 临时队列，恢复服务会退出，保留原进程。下次启动服务器时，恢复服务校验计划摘要，跳过 `completed/` 中已汇总的组，再按顺序执行剩余任务。全部完成后自动退出。普通 `train` 和 `smoke` 命令仍是临时任务。

- 识别训练按 `recognition/last.pt` 恢复模型、优化器和学习率。中断的轮次从头跑，首轮未完成时从首轮开始。已有验证记录却缺少断点时停止并报错。
- 颜色训练或导出中断时，从已选出的识别权重重新执行未发布阶段。评测按数据集恢复，校验已保存的预测与模型摘要，重跑中断的数据集，再汇总各组结果。
- 开机服务失败后隔 45 秒重试，10 分钟内最多启动 5 次。排除故障后用 `systemctl --user reset-failed higgs-lpr-context@0` 和 `systemctl --user start higgs-lpr-context@0` 恢复对应卡。归档或清理实验前先执行 `systemctl --user disable higgs-lpr-context@{0,1}.service` 取消下次开机续训。

## 日志与监控

```bash
systemctl --user list-units 'higgs-lpr-*'
journalctl --user -u higgs-lpr-gpu-0 -u higgs-lpr-context@0 -f
tail -f training/output/context-06-slow.log
```

监控服务用 `systemctl --user status higgs-lpr-monitor` 查看，只监听服务器回环地址。

将 `gpu-host` 换成服务器的 SSH 地址。在 Mac 上运行 `ssh -N -L 127.0.0.1:18765:127.0.0.1:18765 gpu-host`，浏览器访问 [训练面板](http://127.0.0.1:18765)。关闭隧道只影响查看页面。
