#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
/usr/bin/python3 apps/ios/prepare.py --macos
xcodebuild -project apps/macos/HiggsLPR.xcodeproj -scheme HiggsLPR -configuration Release \
  -destination 'generic/platform=macOS' -derivedDataPath apps/macos/build/DerivedData \
  "LPR_RECOGNIZER=${LPR_RECOGNIZER:-}" build
product="apps/macos/build/DerivedData/Build/Products/Release/Higgs LPR.app"
codesign --verify --strict --deep "$product"
ditto -c -k --keepParent "$product" "apps/macos/build/Higgs-LPR-macOS.zip"
echo "$product"
