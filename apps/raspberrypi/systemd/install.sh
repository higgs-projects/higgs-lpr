#!/usr/bin/env bash
# Run on the Pi after configuring and mounting the intended SSD.
set -euo pipefail
pi=$(cd "$(dirname "$0")/.." && pwd)
repo=$(cd "$pi/../.." && pwd)
target=/opt/higgs-lpr
[[ $(id -u) == 0 ]] || { echo '请使用 sudo 运行安装脚本'; exit 1; }
mountpoint -q /mnt/ssd || { echo '请先将目标 SSD 挂载到 /mnt/ssd'; exit 1; }
for cmd in systemctl openssl zip unzip ldd; do command -v "$cmd" >/dev/null; done
if ! command -v rpicam-vid >/dev/null; then
  echo "未安装 rpicam-apps，libcamera 不可用。请在相机设置中选择 V4L2 或 RTSP。"
fi
for bin in higgs-manager higgs-capture higgs-export; do test -x "$pi/build/$bin"; done
test -d /etc/polkit-1/rules.d
id higgs-lpr >/dev/null 2>&1 || useradd --system --user-group --no-create-home --shell /usr/sbin/nologin higgs-lpr
for group in video render i2c; do if getent group "$group" >/dev/null; then usermod -aG "$group" higgs-lpr; fi; done
install -d "$target"/{build,lib,models/detector,models/recognition/clearlpr}
# The installer makes the service independent of the checkout and SDK location.
ort=$(ldd "$pi/build/higgs-capture" | awk '/libonnxruntime.so/ && $2=="=>" {print $3}')
test -f "$ort" || { echo '未找到可运行的 ARM64 ONNX Runtime 动态库'; exit 1; }
soname=$(ldd "$pi/build/higgs-capture" | awk '/libonnxruntime.so/ && $2=="=>" {print $1}')
install -m644 "$ort" "$target/lib/$soname"
install -m755 "$pi"/build/{higgs-capture,higgs-export,higgs-manager} "$target/build/"
install -m755 "$pi/camera.sh" "$target/"
detector_dir="$repo/models/detector"
if [[ ! -e "$detector_dir" ]]; then detector_dir="$repo/models/reference/we0091234/pose26"; fi
install -m644 "$detector_dir/pose26.onnx" "$target/models/detector/"
install -m644 "$repo/models/recognition/clearlpr/recog_clearlpr.onnx" "$target/models/recognition/clearlpr/"
install -d -o higgs-lpr -g higgs-lpr /mnt/ssd/{higgs,higgs/pending,higgs-exports}
install -d -m750 -g higgs-lpr /etc/higgs-lpr
if [[ ! -e /etc/higgs-lpr/manager.key ]]; then
  (umask 077; openssl rand -hex 16 > /etc/higgs-lpr/manager.key)
fi
chown root:higgs-lpr /etc/higgs-lpr/manager.key
chmod 640 /etc/higgs-lpr/manager.key
install -m644 "$pi"/systemd/*.service /etc/systemd/system/
install -m644 "$pi/systemd/50-higgs-lpr.rules" /etc/polkit-1/rules.d/
systemctl daemon-reload
systemctl enable higgs-capture.service higgs-manager.service
systemctl restart higgs-manager.service higgs-capture.service
echo "手机访问 http://$(hostname).local:8787 或 http://<树莓派局域网IP>:8787"
echo '用户名 higgs，密码使用 sudo cat /etc/higgs-lpr/manager.key 查看'
