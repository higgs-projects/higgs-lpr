#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -B inference/rules.py --check
if [[ ! -f ios/build/libonnxruntime.1.22.0.dylib ]]; then python3 ios/prepare.py; fi
swiftc ios/HiggsLPR/CameraZoom.swift ios/Tests/CameraZoomTests.swift -o ios/build/CameraZoomTests
ios/build/CameraZoomTests
clang++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Iios/HiggsLPR -isystem ios/build/include \
  ios/Tests/EngineTests.cpp ios/build/libonnxruntime.1.22.0.dylib \
  -Wl,-rpath,@executable_path -o ios/build/EngineTests
models=ios/build/test-models
python3 -B -m training.bundle --output "$models" "$@"
recognizer=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["recognizer"])' "$models/interface.json")
ios/build/EngineTests "$models" "$recognizer"
swiftc ios/HiggsLPR/CapturePackage.swift ios/HiggsLPR/SampleExports.swift ios/Tests/ExportTests.swift \
  -o ios/build/ExportTests
ios/build/ExportTests
