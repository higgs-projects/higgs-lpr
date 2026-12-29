#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
build=experiments/inference/build/traffic
mkdir -p "$build"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
clang++ -std=c++17 -O2 -ffp-contract=off -Wno-deprecated-declarations -Iapps/shared/inference \
    -isystem apps/ios/build/include experiments/inference/traffic/replay.cpp apps/ios/build/libonnxruntime.1.22.0.dylib \
    -Wl,-rpath,"$PWD/apps/ios/build" -o "$build/replay"
python3 -B -m training.bundle --mobile --output "$build/models"
exec nice -n 15 python3 -B -m experiments.inference.traffic.events score --worker "$build/replay" --models "$build/models" "$@"
