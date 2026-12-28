# 树莓派车载采集

树莓派负责取帧和识别，Mac 负责核对号码、底色和四角，再导入 `custom`。C++ 采集器和导出器可独立部署。原生推理复用 [ONNX Runtime 引擎](../shared/inference/Runtime.hpp)。

## 硬件清单

| 部件 | 车载原型采购建议 |
|---|---|
| 主机和系统 | Pi 5 4 GB × 1，64 位 Raspberry Pi OS，64 GB microSD × 1 |
| 白天高速相机 | 官方 IMX296 彩色全局快门模组 × 1，Pi 5 用的 15 针转 22 针 Standard–Mini 相机排线 × 1 |
| 镜头 | 前向同车道先试 16 mm C 口 × 1；主要拍近处邻道，可改用 6 mm。购买时核对模组的 C/CS 转接环 |
| 夜间相机 | IMX462 CSI 模组与适配排线。先核对具体板卡的 Pi 5 驱动、V4L2 输出和双路并发能力 |
| 环境光 | 支持 3.3 V 的 BH1750 模组 × 1，I²C 连接线 |
| 车载供电与散热 | 对应车辆电压、明确支持 Pi 5 的 5 V/5 A 电源，主动散热器和通风外壳各 1 套 |
| 存储与安装 | 建议 500 GB SSD、刚性支架、遮光罩和线夹。原片占用按实际 MJPEG 码率测算 |

[官方相机规格与推荐镜头](https://www.raspberrypi.com/documentation/accessories/global-shutter-camera.html) · [排线](https://www.raspberrypi.com/products/camera-cable/) · [Pi 5 规格](https://www.raspberrypi.com/products/raspberry-pi-5/)

## 原生构建与相机采集

在仓库根目录执行。安装 ARM64 版 ONNX Runtime 1.22.0 C/C++ SDK，示例 `ORT_ROOT` 指向解压后包含 `include/` 和 `lib/` 的目录。

```bash
sudo apt install build-essential cmake pkg-config rpicam-apps libturbojpeg0-dev \
  libavdevice-dev libswscale-dev libavformat-dev libavcodec-dev libavutil-dev v4l-utils libssl-dev libjson-c-dev zip unzip
cmake -S apps/raspberrypi -B apps/raspberrypi/build -DCMAKE_BUILD_TYPE=Release \
  -DORT_ROOT="$HOME/onnxruntime-linux-aarch64-1.22.0"
cmake --build apps/raspberrypi/build -j2
rpicam-hello --list-cameras
STORE=/mnt/ssd/higgs FPS=30 RECORD=1 apps/raspberrypi/camera.sh
apps/raspberrypi/build/higgs-export /mnt/ssd/higgs /mnt/ssd/exports
```

### 选择相机

旧配置默认沿用 libcamera。在 Web「相机设置 → 相机来源」选择采集方案。首次启用双摄、切换来源或更改录像和漏检采集开关时会重启运行中的采集，建议停车后配置。已停止时只保存配置。

| 来源 | Web 参数 | 接入条件 |
|---|---|---|
| 昼夜双摄 | 自动、固定白天、固定夜间，两路独立参数，照度阈值和持续时间 | IMX296 经 libcamera，IMX462 经 V4L2。两路需要能短时同时取流 |
| libcamera | 相机编号、分辨率、帧率、曝光（μs，0 自动） | 用 `rpicam-hello --list-cameras` 确认模式。默认请求 1456×1088、30 fps |
| V4L2 | 设备节点、输入格式、分辨率、帧率 | 用 `v4l2-ctl -d /dev/video0 --list-formats-ext` 核对可采集模式。支持 MJPEG、YUYV、UYVY、NV12、H.264。设备列表也可能包含非采集节点 |
| RTSP | 地址、TCP 或 UDP、取帧上限 | 地址形如 `rtsp://主机:554/路径`。优先 TCP。帧率和分辨率由相机提供，上限同时作用于录像和识别。断线后关闭当前分段，按 1～30 秒退避重连 |

第三方 CSI 模组（如 IMX462）仍需先安装对应驱动，按厂商要求配置媒体链路，并确认选中的节点能输出上述格式。仅有裸 Bayer 或专有 SDK 的模组无法直接接入。

手动验证时任选一条命令，按 Ctrl+C 停止。请先确保同一节点未被采集服务占用。

```bash
CAMERA_SOURCE=libcamera CAMERA=0 SHUTTER_US=0 apps/raspberrypi/camera.sh
CAMERA_SOURCE=v4l2 VIDEO_DEVICE=/dev/video0 VIDEO_FORMAT=mjpeg WIDTH=1280 HEIGHT=720 FPS=30 apps/raspberrypi/camera.sh
CAMERA_SOURCE=rtsp RTSP_FILE="$HOME/rtsp.url" RTSP_TRANSPORT=tcp FPS=15 apps/raspberrypi/camera.sh
```

命令行的 V4L2 格式分别为 `mjpeg`、`yuyv422`、`uyvy422`、`nv12`、`h264`。RTSP 文件只写一行完整地址，限制为本人可读写。Web 管理端将地址单独保存在 `/var/lib/higgs-manager/rtsp.url`（权限 0600），留空沿用，不回显账号、密码或令牌。密码中的特殊字符需做 URL 编码。管理页使用 HTTP，请仅在可信局域网内配置。

### 昼夜双摄与 BH1750

1. 断电后将两台相机接入 Pi 5 的两个 MIPI 接口。先分别确认 IMX296 的相机编号和 IMX462 的 V4L2 节点，再验证两路可同时取流。接口号与软件编号不一定相同。第三方驱动需要的媒体链路配置应在每次启动采集前完成。
2. 按[接线示例](https://learn.adafruit.com/adafruit-bh1750-ambient-light-sensor/python-circuitpython)接入 BH1750。VCC 接 3.3 V，GND 接地，SDA 接 GPIO2，SCL 接 GPIO3。传感器朝向环境光，避开车内屏幕和车灯直射。使用 `sudo raspi-config` 开启 I²C。检查 `/dev/i2c-1` 存在、`higgs-lpr` 有读写权限。使用用户态驱动时不要给同一地址重复加载内核 BH1750 驱动。
3. 在「相机设置」选择「昼夜双摄」。白天配置编号、宽高、帧率和曝光，夜间配置节点、输入格式、宽高和帧率。默认夜间请求 UYVY 1920×1080、30 fps，按实际模组修改。夜间曝光由驱动或厂商工具控制。BH1750 默认地址 `0x23`，ADDR 拉高时选 `0x5C`。
4. 先分别固定白天、夜间检查取景与对焦，再选自动。每秒采样一次。低于 30 lx 连续 10 秒切到夜间，高于 100 lx 连续 15 秒切回白天。阈值之间保持当前镜头，短时车灯或无效读数会重置计时。两组阈值和持续时间可调，手动模式不随照度切换。

已处于双摄时，模式和阈值保存后约 1 秒生效，无需重启。正在使用的镜头参数下次启用该镜头时生效。「采集监控」和「相机设置」显示照度、实际工作镜头及启动异常。传感器不可用时保持当前相机，自动模式冷启动先用白天相机。

[调度程序](manager/dual.go)由采集服务启动，手机和 Web 服务离线时仍可切换。常态只取一路。目标镜头连续通过 3 帧格式和尺寸检查、最后一帧能解码后才接管，启动超过 8 秒或失败则保留原画面。工作镜头断流时尝试备用镜头，失败的镜头等待 30 秒再试。固定模式也保留故障回退。

[采集程序](capture.cpp)全程复用一套识别引擎和去重记录。交接后首帧新开录像分段，避免同段混合分辨率，分段仍按同一条循环规则清理。样本的 `camera` 字段按昼夜配置标记为 IMX296 或 IMX462。实车验收应检查两路短暂重叠时的实际帧率、CPU 温度、供电和录像连续性。

### 取流与性能

`camera.sh` 通过 `rpicam-vid` 接入 libcamera，V4L2 和 RTSP 由 [Source.cpp](camera/Source.cpp) 直接取流。MJPEG 直接复用压缩帧。原始像素和 H.264/H.265 视频经 [Jpeg.cpp](camera/Jpeg.cpp) 转成原分辨率 JPEG，供预览、识别和录像共用。非 MJPEG 来源的分段是转码后的 MJPEG，无法保留源视频的原始编码。RTSP 限帧能减少 JPEG 编码和写盘开销，帧间压缩视频仍需解码。若 CPU 温度或负载偏高，优先降低相机端码流分辨率或帧率。

采集线程约每 60 秒切换录像分段。识别线程繁忙时只保留最新待处理帧，不按识别速度丢弃录像帧。检测器在缩放图上定位，从原始分辨率图像透视裁牌。发现新号码时保存一张 JPEG 和全部候选，按号码去重 30 秒。`--keep-misses` 可限频采集漏检。手动运行 `--record` 需自行管理空间，下面的 systemd 服务支持循环录像。

## 手机管理与开机采集

首次在树莓派上完成上节的原生构建，再安装管理页。服务约定 SSD 固定挂载在 `/mnt/ssd`。先用 `lsblk -f` 确认 SSD 的 UUID，配置开机挂载。下面是 ext4 的 `/etc/fstab` 示例，请替换 UUID，已有挂载项时沿用同一项：

```fstab
UUID=<SSD的UUID> /mnt/ssd ext4 defaults,nofail,x-systemd.device-timeout=10s 0 2
```

```bash
sudo mkdir -p /mnt/ssd
sudo systemctl daemon-reload
sudo mount /mnt/ssd        # 仅在尚未挂载时执行
findmnt --mountpoint /mnt/ssd
sudo apt install golang-go polkitd openssl
(cd apps/raspberrypi/manager && go build -o ../build/higgs-manager .)
sudo apps/raspberrypi/systemd/install.sh
sudo cat /etc/higgs-lpr/manager.key
```

安装脚本复制程序和默认模型到 `/opt/higgs-lpr`，注册两个服务并立即启动。安装时须已挂载 SSD。后续启动时，SSD 挂载成功会拉起 `higgs-capture.service`，卸载会停止采集。未接 SSD 也能访问 `higgs-manager.service`。安装脚本可重复执行，会重启正在运行的采集；设备密码和已保存的相机配置会保留。

手机与 Pi 接入同一可信局域网，浏览器访问 **http://树莓派局域网IP:8787**（IP 用 `hostname -I` 查看）。支持 mDNS 的网络也可以用安装脚本打印的主机名。用户名为 **higgs**，密码是上一步读取的设备随机密钥。页面使用 HTTP Basic 登录，请限于可信 Wi-Fi 使用，避免向公网转发端口。

- **采集监控** 每约 3 秒刷新，显示接收状态、最近一张车牌裁图、待导出样本数和 SSD 剩余容量。未定位帧保留上一次有效裁图。「导出全部新样本」打包所有待导出记录。
- **相机取景** 采集运行时点「开启预览」，可以直接看摄像头的完整画面。点「放大取景」后横放手机，用九宫格和中心标记校准安装角度。切换页面或浏览器转入后台会关闭预览，回来后按需重新开启。
- **采集记录** 按时间倒序，每页 20 帧。可搜任一候选号码或原始读数，按手机本地日期、导出状态和识别结果筛选。同帧任一车牌需要核对时，整条记录标为「待核对」。点刷新查看新采集的记录。
- **大图与裁图** 点开记录看原图和全部车牌框。左右滑动切图，双指缩放，放大后单指拖动。点下方任一裁图可定位放大，点「还原」后可继续滑动切图。
- **勾选导出** 可在列表和详情中跨页勾选，每次最多 5,000 条。「全选已加载」只选当前已加载的记录，更改筛选会清除选择。点「导出所选」按整帧保存原图和全部候选，已导出记录也能重新打包。未选中的待导出记录留待下次处理。
- **下载** 导出期间可继续采集。每包最多 250 帧。单包直接下载 ZIP，多包下载 TAR。在 Mac 上双击 TAR 解包，再在「样本复核」中打开全部 ZIP。若浏览器拦截自动下载，可从「采集监控 → 采集包」逐包下载。
- **释放空间** ZIP 生成并通过校验后，样本即标记为已导出。确认已在手机或 Mac 上保存好采集包后，点「采集监控 → 采集包 → 清理已导出记录和采集包」。核对记录数、ZIP 数和文件大小后确认，永久删除 SSD 上全部已导出记录的原图、标注及采集包。待导出记录和分段录像保留。导出或下载期间需等待完成，清理范围有变化时需重新确认。
- **相机设置** 可切换相机来源、调整取流参数、原片留存和漏检采样。非敏感参数保存在 `/var/lib/higgs-manager/camera.env`。
- **循环录像** 开启「保存分段原片」后，默认预留 **20 GB**（1 GB = 10⁹ 字节）。在「相机设置 → 循环录像」输入小于 SSD 容量的正整数，点「保存阈值」立即生效，不重启相机。设置保存在 `/var/lib/higgs-manager/reserve-gb`。调高阈值可能立即删除旧录像。
- **存储** 管理服务每 5 秒检查可用空间，手机离线也运行。低于阈值时，仅清理 `/mnt/ssd/higgs/drives` 下采集器生成且已关闭的分段，从最早的开始，每删一段复查空间，每轮最多 16 段。不会清理 `/mnt/ssd/higgs/{pending,exported}` 下的车牌样本或 `/mnt/ssd/higgs-exports` 下的采集包。
- **诊断** 用 `systemctl status higgs-capture higgs-manager` 查两个服务；用 `journalctl -u higgs-capture -u higgs-manager -b -n 80` 看本次启动的日志。若相机多次启动失败，先修正参数，再运行 `sudo systemctl reset-failed higgs-capture` 并从网页启动。

没有旧分段可删且空间仍不足时，采集器关闭当前分段并暂停原片录像，车牌采集和识别继续。已关闭的分段可在下一轮清理，空间恢复后自动续录。若「采集监控」持续提示暂停，请检查 SSD 并及时导出和清理已备份的样本。其他文件仍可能填满 SSD。

取景复用采集层提供的 JPEG，每秒最多 4 帧。采集线程只在预览线程请求时复制压缩帧，忙时跳过。管理端从 `/run/higgs-capture/live.jpg` 读取最近一帧，多个手机共用。最后一次请求约 2 秒后预览线程停止更新并移除画面。预览独立于分段录像开关和车牌检测结果。

### 已安装设备升级

双摄需要一起升级 `camera.sh`、`higgs-capture` 和 `higgs-manager`。在已配置 CMake 的树莓派项目根目录执行，等当前导出和下载完成后再替换管理服务。下面用原子替换保留运行中的采集进程，新功能在下次启动采集时生效。旧采集器没有当前分段标记，管理服务会跳过自动清理。

```bash
sudo apt install libavdevice-dev libswscale-dev v4l-utils
# 双摄设备先启用 I²C，再为采集用户补充权限，下次启动采集时生效
if getent group i2c >/dev/null; then sudo usermod -aG i2c higgs-lpr; fi
cmake --build apps/raspberrypi/build --target higgs-capture higgs-export -j1
(cd apps/raspberrypi/manager && go build -o ../build/higgs-manager .)
sudo install -m755 apps/raspberrypi/build/higgs-capture /opt/higgs-lpr/build/higgs-capture.new
sudo mv /opt/higgs-lpr/build/higgs-capture.new /opt/higgs-lpr/build/higgs-capture
sudo install -m755 apps/raspberrypi/camera.sh /opt/higgs-lpr/camera.sh.new
sudo mv /opt/higgs-lpr/camera.sh.new /opt/higgs-lpr/camera.sh
sudo install -m755 apps/raspberrypi/build/higgs-export /opt/higgs-lpr/build/higgs-export.new
sudo mv /opt/higgs-lpr/build/higgs-export.new /opt/higgs-lpr/build/higgs-export
sudo install -m755 apps/raspberrypi/build/higgs-manager /opt/higgs-lpr/build/higgs-manager.new
sudo mv /opt/higgs-lpr/build/higgs-manager.new /opt/higgs-lpr/build/higgs-manager
sudo install -m644 apps/raspberrypi/systemd/*.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl restart higgs-manager.service
```

首次浏览时管理端从 SSD 建立内存索引，记录越多首次等待越久。后续按目录变化更新，复用已读元数据。缩略图按需串行解码，内存保留最近生成的 96 张。详情在手机上按四角外接矩形裁图，同一帧内的多块车牌共用一张原图。

## 录像复跑与导入

```bash
apps/raspberrypi/build/higgs-capture models/detector/pose26.onnx \
  models/recognition/spatial_attention/recog_spatial_attention.onnx \
  /mnt/ssd/replay /mnt/ssd/drives/片段.mjpeg 30 --keep-misses
apps/raspberrypi/build/higgs-export /mnt/ssd/replay /mnt/ssd/exports
```

文件模式逐帧处理。末尾的帧率用于回放去重时钟，填写采集帧率；元数据时间为处理该帧时的系统时间。原生样本先原子写入 `pending/<UUID>/`，导出每包最多 250 张，通过 ZIP 校验后移至 `exported/`。Mac 在「样本复核 → 打开采集包」接收 ZIP，人工确认后发布到 `custom/batches/<批次>/raspberrypi/test/`。原生模式与下方 Python 对照版各自使用独立的本机存储，两者的 ZIP 可以一起复核。

## 装车验收清单

- 核对实际模组型号、相机枚举、曝光控制、画面方向、对焦和牌宽。
- 分别录制白天及夜间短片，比较接收帧数、原片回放帧数、实时跳帧数、温度和每分钟磁盘占用。
- 按经过的车辆统计至少留下一张完整可读车牌的比例，同车多帧只计一次。用同段原片对比原生及 Python 推理，单列检测和字符错误。
- 将实拍样本导入 Mac，抽查颜色、单双层及角点；验证断开重启后的增量导出。

## Python 对照版（USB 摄像头或普通视频）


从项目根目录执行。使用项目锁定的 Python 3.12 和端侧 ONNX 权重，无需安装训练依赖。若使用裁剪后的项目副本，请一并复制 `training/`、`models/`、`pyproject.toml` 和 `uv.lock`。

```sh
uv sync --locked --no-default-groups
uv run --locked --no-default-groups -m apps.raspberrypi.collect capture --camera 0
```

相机默认请求 1280×720、30 FPS。支持更高帧率的设备可试 `--fps 60`，启动时检查协商结果。取帧线程持续读取，识别线程每次取最新一帧，默认不设采样间隔。每约 5 秒输出实际取帧率、处理率及跳过帧数；可用 `--interval 1` 主动降频。

**高速采集优先保留原始录像。** 实时模式会跳过推理来不及处理的帧。已有行车记录仪时，把原始录像送入 `capture --video drive.mp4`，默认逐帧检测，允许处理时间超过行程时长。实时模式本身只保存采集样本。帧率与曝光时间需要分别检查：用高速实拍片段逐帧查看，若单帧字符沿运动方向拖影，先调整相机曝光和补光条件；若字符仅占很少像素，优先调整镜头视角和取景范围。

- 按 Ctrl+C 停止。每个样本独立写入 `~/higgs-capture/samples.sqlite`。长时间采集建议将 `--store /挂载目录/samples.sqlite` 放在子命令前，并为导出的 ZIP 预留空间。
- 默认使用项目选定的识别模型。可用 `--recognizer cnn_ctc_ref` 切换到原版 CNN + CTC。保存整车 JPEG、当前目标的四角、模型名称、识别权重摘要和原始预测。每张原图收录全部候选，近期未采的号码优先作为主候选。
- 每次启动后，同号默认 30 秒内只收一次，可用 `--cooldown` 调整。已定位但读号为空的画面也会限频保存。加 `--keep-misses` 可限频保留未定位画面，用于后续人工补框。
- 视频回放用 `capture --video drive.mp4`。采样间隔和去重按视频帧时间计算，元数据的采集时间记录本次处理时间。CSI 排线相机需要能向 OpenCV 提供可读的视频设备，本版没有单独接入 Picamera2。

## 导出和复核

```sh
uv run --locked --no-default-groups -m apps.raspberrypi.collect export ~/higgs-exports
```

每包最多 250 张，ZIP 写完并校验后记录导出状态。再次运行只处理新样本。本地数据库保留原图，磁盘占用会随采集增长。采集器不自动上传。

将 ZIP 拷到 Mac，使用支持树莓派来源的 Higgs LPR，进入「样本复核」→「打开采集包」。逐张检查号码、底色、单双层和四角，确认后点「导入测试集」。来源保留为 `raspberrypi`，落盘到 `custom/batches/<批次>/raspberrypi/test/`。完整流程见[采集与复核](../../docs/collection.md)。
