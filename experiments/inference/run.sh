#!/bin/bash
# Keep CPU replay binaries, staged models and reports separate from training runs.
set -euo pipefail
cd "$(dirname "$0")/../.."
experiment=experiments/inference
build="$experiment/build"
dest="$build/run"
if [[ $# -gt 0 && $1 != -* ]]; then
    dest=$1
    shift
fi

python3 -B apps/shared/inference/generate_rules.py --check
if [[ ! -f apps/ios/build/libonnxruntime.1.22.0.dylib ]]; then
    echo "Run python3 apps/ios/prepare.py to stage ONNX Runtime first." >&2
    exit 1
fi
mkdir -p "$build"
clang++ -std=c++17 -O2 -ffp-contract=off -Wno-deprecated-declarations \
    -Iapps/shared/inference -isystem apps/ios/build/include "$experiment/Replay.cpp" \
    apps/ios/build/libonnxruntime.1.22.0.dylib -Wl,-rpath,"$PWD/apps/ios/build" -o "$build/replay_cpu"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B -m training.bundle --mobile --output "$build/models"
for mode in photo multi static; do
    python3 -B -m experiments.inference.ablation --models "$build/models" --out "$dest/$mode" --mode "$mode" "$@"
    python3 -B -m experiments.inference.report "$dest/$mode" | tee "$dest/$mode/summary.md"
done
