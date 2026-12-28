#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
store=${STORE:-"$HOME/higgs-capture/native"}
fps=${FPS:-30}
capture=("$here/build/higgs-capture" "${DETECTOR:-$root/models/detector/pose26.onnx}"
         "${OCR:-$root/models/recognition/spatial_attention/recog_spatial_attention.onnx}" "$store")
extra=()
if [[ ${RECORD:-0} == 1 ]]; then extra+=(--record "${store}/drives"); fi
if [[ ${KEEP_MISSES:-0} == 1 ]]; then extra+=(--keep-misses); fi
case "${CAMERA_SOURCE:-libcamera}" in
  libcamera)
    camera=(rpicam-vid --nopreview --timeout 0 --codec mjpeg --camera "${CAMERA:-0}"
            --width "${WIDTH:-1456}" --height "${HEIGHT:-1088}" --framerate "$fps" --output -)
    if [[ ${SHUTTER_US:-0} != 0 ]]; then camera+=(--shutter "$SHUTTER_US"); fi
    "${camera[@]}" | "${capture[@]}" - "$fps" "${extra[@]}" "$@"
    ;;
  dual)
    "$here/build/higgs-manager" dual | "${capture[@]}" --dual "$fps" "${extra[@]}" "$@"
    ;;
  v4l2|rtsp)
    # Direct FFmpeg input. Keep the RTSP address out of command-line arguments.
    exec "${capture[@]}" "--$CAMERA_SOURCE" "$fps" "${extra[@]}" "$@"
    ;;
  *) echo "Unsupported camera source" >&2; exit 2 ;;
esac
