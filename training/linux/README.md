# Linux 双 GPU 训练

除[远端看板连接](#在-mac-查看远端看板)外，本页命令都在 **Linux 服务器的 Bash 终端**执行。每张 GPU 运行一个独立的 FP32 识别任务。两卡共用数据，各自更新模型和优化器。

## 服务器环境

项目在 `/work/higgs/higgs-lpr`，数据在 `/work/datasets/lpr`。以下示例使用已安装的 NVIDIA 驱动、uv 和用户级 systemd。新终端先执行前两行。首次部署时同步依赖并确认 PyTorch 能看到目标显卡。

```bash
cd /work/higgs/higgs-lpr
source training/linux/env.sh
uv sync --locked --python 3.12
uv run --locked -m training paths
nvidia-smi
.venv/bin/python -c 'import torch; print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'
```

若提示找不到 `uv`，先加载 `training/linux/env.sh`，它会把 `/work/higgs/.tools/bin` 加入本终端的 PATH。

## 单模型训练

首次训练只需[公开主库](../../training/data/README.md#从原包建库)。若数据放在其他目录，每次加载 `env.sh` 后重新导出 `PLATE_ROOT`，用 `training paths` 核对。准备好 CBLPRD 裁图后，可将 `--recipe baseline` 换成 `--recipe synthetic`。

以 ClearLPR 为例。先看 `systemctl --user list-units 'higgs-lpr-*'` 和 `nvidia-smi`，确认卡 0 空闲，选择新的运行名。加 `start` 后由 systemd 在后台运行，去掉 `start` 就在前台执行。后台运行需确认 `loginctl show-user "$USER" -p Linger` 显示 `Linger=yes`，以便退出登录后继续训练。

```bash
training/linux/run start 0 train clearlpr01 --recognizer clearlpr \
  --recipe baseline --recognition-epochs 15 --recognition-batch 32
tail -F training/output/clearlpr01.log
```

`start` 表示交给 systemd 后台运行，`0` 是物理显卡编号，`train` 指单模型训练，`clearlpr01` 是新运行名。`--recognizer` 选识别网络，`--recipe` 选训练数据和采样方法，`--recognition-epochs` 是轮数，`--recognition-batch` 是每批车牌数。

Ctrl+C 退出日志查看。训练完成后在同一台机器上[评测该模型](../../training/README.md#单模型评测)，结果保存在 `training/output/clearlpr01/`。

两张卡可分别执行上面的命令。第二条改用 `start 1 train cnn01 --recognizer cnn_ctc`，其余参数按需调整。每张卡和运行名各有一把互斥锁。

使用[正式训练配置](../configs/README.md)时加 `--device cuda`，用 `--plan` 先核对设备、权重与配方。

## 日志与监控

如需在评测后自动生成[模型诊断](../../training/README.md#产物与监控)，可选安装以下用户级定时器。每两分钟检查一次，每次最多用 CPU 处理一个已完成的模型。看板可独立运行。

```bash
install -Dm644 training/linux/higgs-lpr-diagnostics.{service,timer} -t ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now higgs-lpr-diagnostics.timer
```

在 Linux 上查看任务和日志。监控服务只监听服务器回环地址。首次部署时安装一次，已启用的服务器可直接查看状态。

```bash
install -Dm644 training/linux/higgs-lpr-monitor.service ~/.config/systemd/user/higgs-lpr-monitor.service
systemctl --user daemon-reload
systemctl --user enable --now higgs-lpr-monitor
```

```bash
systemctl --user list-units 'higgs-lpr-*'
journalctl --user -u higgs-lpr-gpu-0 -u higgs-lpr-gpu-1 -f
```

按 Ctrl+C 退出日志查看。每组的详细进度可用 `tail -f training/output/clearlpr01.log` 查看，换成对应组名即可。

## 在 Mac 查看远端看板

在 **Mac 终端**执行。将 `gpu-host` 换成 SSH 别名或 `用户名@服务器地址`。若 Motty 已转发相同端口，直接打开网页即可。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18765:127.0.0.1:18765 gpu-host
```

保持该终端打开，访问[服务器训练看板](http://127.0.0.1:18765/)。按 Ctrl+C 关闭隧道，服务器训练和评测继续。Mac 自己的 `8765` 看板只读取本机结果。
