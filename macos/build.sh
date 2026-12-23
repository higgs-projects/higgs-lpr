#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
/usr/bin/python3 ios/prepare.py --macos
xcodebuild -project macos/HiggsLPR.xcodeproj -scheme HiggsLPR -configuration Release \
  -destination 'generic/platform=macOS' -derivedDataPath macos/build/DerivedData \
  "LPR_RECOGNIZER=${LPR_RECOGNIZER:-}" build
product="macos/build/DerivedData/Build/Products/Release/Higgs LPR.app"
codesign --verify --strict --deep "$product"
ditto -c -k --keepParent "$product" "macos/build/Higgs-LPR-macOS.zip"
echo "$product"
