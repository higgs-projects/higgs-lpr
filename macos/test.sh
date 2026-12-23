#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
/usr/bin/python3 ios/prepare.py --macos
xcodebuild -project macos/HiggsLPR.xcodeproj -scheme HiggsLPR -configuration Debug \
  -destination "platform=macOS,arch=$(uname -m)" -derivedDataPath macos/build/DerivedData build
"macos/build/DerivedData/Build/Products/Debug/Higgs LPR.app/Contents/MacOS/Higgs LPR" --smoke-test
