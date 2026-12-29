#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
/usr/bin/python3 apps/ios/prepare.py --macos
xcodebuild -project apps/macos/HiggsLPR.xcodeproj -scheme HiggsLPR -configuration Debug \
  -destination "platform=macOS,arch=$(uname -m)" -derivedDataPath apps/macos/build/DerivedData build
"apps/macos/build/DerivedData/Build/Products/Debug/Higgs LPR.app/Contents/MacOS/Higgs LPR" --smoke-test
