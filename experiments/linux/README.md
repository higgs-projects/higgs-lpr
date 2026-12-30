# Linux 双 GPU 训练

除[远端看板连接](#在-mac-查看远端看板)外，本页命令都在 **Linux 服务器的 Bash 终端**执行。每张 GPU 运行一个独立的 FP32 识别实验。两卡共用数据，各自更新模型和优化器。

## 服务器环境

项目在 `/work/higgs/higgs-lpr`，数据在 `/work/datasets/lpr`。以下示例使用已安装的 NVIDIA 驱动、uv 和用户级 systemd。新终端先执行前两行。首次部署时同步依赖并确认 PyTorch 能看到目标显卡。

```bash
cd /work/higgs/higgs-lpr
source experiments/linux/env.sh
uv sync --locked --python 3.12
uv run --locked -m training paths
nvidia-smi
.venv/bin/python -c 'import torch; print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'
```

若提示找不到 `uv`，先加载 `experiments/linux/env.sh`，它会把 `/work/higgs/.tools/bin` 加入本终端的 PATH。双卡自动队列见 [SpatialAttention 困难场景实验](../ocr/spatial_attention/robust/README.md)。

## 单模型训练

首次训练只需[公开主库](../../training/data/README.md#从原包建库)。若数据放在其他目录，每次加载 `env.sh` 后重新导出 `PLATE_ROOT`，用 `training paths` 核对。准备好 CBLPRD 裁图后，可将 `--recipe baseline` 换成 `--recipe synthetic`。

以 SpatialAttention 为例。先看 `systemctl --user list-units 'higgs-lpr-*'` 和 `nvidia-smi`，确认卡 0 空闲，选择新的运行名。加 `start` 后由 systemd 在后台运行，去掉 `start` 就在前台执行。后台运行需确认 `loginctl show-user "$USER" -p Linger` 显示 `Linger=yes`，以便退出登录后继续训练。

```bash
experiments/linux/run start 0 train spatial01 --recognizer spatial_attention \
  --recipe baseline --recognition-epochs 15 --recognition-batch 32
tail -F training/output/spatial01.log
```

`start` 表示交给 systemd 后台运行，`0` 是物理显卡编号，`train` 指单模型训练，`spatial01` 是新运行名。`--recognizer` 选识别网络，`--recipe` 选训练数据和采样方法，`--recognition-epochs` 是轮数，`--recognition-batch` 是每批车牌数。

Ctrl+C 退出日志查看。训练完成后在同一台机器上[评测该模型](../../training/README.md#单模型评测)，结果保存在 `training/output/spatial01/`。单模型任务不依赖历史消融结果。

## 双卡实验队列

先准备 [context-06 的历史输入](../ocr/spatial_attention/context/README.md#启动前)。只克隆了仓库、没有历史结果时，先用上面的单模型训练。

可选自检需要已有训练池，两张卡各使用前两轮的 1,024 条采样和独立的 128 条验证样本。若还没有训练池，先执行 `.venv/bin/python -m experiments.ocr.spatial_attention.context.prepare`。所有自检权重写到临时目录。

```bash
experiments/linux/run 0 smoke slow & p0=$!
experiments/linux/run 1 smoke isolated & p1=$!
wait "$p0"
wait "$p1"
```

下面以 Frozen 已完成并导入服务器为例。卡 0 先训练和评测 Slow，再自动执行 Gated。卡 1 同时执行 Isolated。**首次从零跑四组**时，将第二行改为 `experiments/linux/run start 1 context isolated frozen`，并在开机配置里同样写入 `ARMS="isolated frozen"`。已有运行中的队列只需查看日志。

```bash
experiments/linux/run start 0 context slow gated
experiments/linux/run start 1 context isolated
```

两卡共享 `training/output/context-06/pool`，缺少时先串行构建。每组独立保存到 `training/output/context-06-<arm>/`，每轮更新 `recognition/last.pt`。完整评测结果汇总到 `training/output/context-06/comparison.md`。计划和断点会校验设备、配置及数据摘要，直接复制 Mac 的运行目录不能自动转换成 CUDA 断点。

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

如需在评测后自动生成[模型诊断](../../training/README.md#产物与监控)，可选安装以下用户级定时器。每两分钟检查一次，每次最多用 CPU 处理一个已完成的模型。看板可独立运行。

```bash
install -Dm644 experiments/linux/higgs-lpr-diagnostics.{service,timer} -t ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now higgs-lpr-diagnostics.timer
```

在 Linux 上查看任务和日志。监控服务只监听服务器回环地址。首次部署时安装一次，已启用的服务器可直接查看状态。

```bash
install -Dm644 experiments/linux/higgs-lpr-monitor.service ~/.config/systemd/user/higgs-lpr-monitor.service
systemctl --user daemon-reload
systemctl --user enable --now higgs-lpr-monitor
```

```bash
systemctl --user list-units 'higgs-lpr-*'
journalctl --user -u higgs-lpr-gpu-0 -u higgs-lpr-context@0 -f
```

按 Ctrl+C 退出日志查看。每组的详细进度可用 `tail -f training/output/context-06-slow.log` 查看，换成对应组名即可。

## 在 Mac 查看远端看板

在 **Mac 终端**执行。将 `gpu-host` 换成 SSH 别名或 `用户名@服务器地址`。若 Motty 已转发相同端口，直接打开网页即可。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18765:127.0.0.1:18765 gpu-host
```

保持该终端打开，访问[服务器训练看板](http://127.0.0.1:18765/)。按 Ctrl+C 关闭隧道，服务器训练和评测继续。Mac 自己的 `8765` 看板只读取本机结果。
