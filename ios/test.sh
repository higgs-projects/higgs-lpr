#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f ios/build/libonnxruntime.1.22.0.dylib ]]; then python3 ios/prepare.py; fi
clang++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Iios/HiggsLPR -isystem ios/build/include \
  ios/Tests/EngineTests.cpp ios/build/libonnxruntime.1.22.0.dylib \
  -Wl,-rpath,@executable_path -o ios/build/EngineTests
models=ios/build/test-models
python3 -B -m training.bundle --output "$models" "$@"
ios/build/EngineTests "$models"
