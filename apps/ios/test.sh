#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 -B apps/shared/inference/generate_rules.py --check
if [[ ! -f apps/ios/build/libonnxruntime.1.22.0.dylib ]]; then python3 apps/ios/prepare.py; fi
swiftc apps/ios/HiggsLPR/CameraZoom.swift apps/ios/Tests/CameraZoomTests.swift -o apps/ios/build/CameraZoomTests
apps/ios/build/CameraZoomTests
clang++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Iapps/shared/inference -isystem apps/ios/build/include \
  apps/ios/Tests/EngineTests.cpp apps/ios/build/libonnxruntime.1.22.0.dylib \
  -Wl,-rpath,@executable_path -o apps/ios/build/EngineTests
models=apps/ios/build/test-models
python3 -B -m training.bundle --output "$models" "$@"
recognizer=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["recognizer"])' "$models/interface.json")
apps/ios/build/EngineTests "$models" "$recognizer"
swiftc apps/ios/HiggsLPR/CapturePackage.swift apps/ios/HiggsLPR/SampleExports.swift apps/ios/Tests/ExportTests.swift \
  -o apps/ios/build/ExportTests
apps/ios/build/ExportTests
