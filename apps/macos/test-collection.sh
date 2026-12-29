#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
fixture=$(mktemp -d "${TMPDIR:-/tmp}/higgs-collection.XXXXXXXX")
trap 'rm -rf "$fixture"' EXIT
javac -encoding UTF-8 -d "$fixture" apps/android/app/src/main/java/dev/higgs/lpr/CaptureArchive.java apps/macos/Tests/CaptureFixture.java
java -cp "$fixture" dev.higgs.lpr.CaptureFixture "$fixture"
swiftc -module-cache-path "$fixture/cache" apps/ios/HiggsLPR/CapturePackage.swift apps/macos/HiggsLPR/ReviewStore.swift \
    apps/macos/Tests/Collection.swift -o "$fixture/check"
"$fixture/check" "$fixture" "$@"
PLATE_ROOT="$fixture" uv run --locked --no-sync python -B - "$fixture" <<'PY'
from pathlib import Path
from zipfile import ZipFile
import sys

from training.data import custom
from training.data.manifest import records, samples

root = Path(sys.argv[1]).resolve()
for platform in ("ios", "android"):
    with ZipFile(root / (platform + ".zip")) as archive:
        assert archive.testzip() is None and len(archive.namelist()) == 2
for case, count in (("both", 2), ("one", 1)):
    protocol, [scene] = custom.test_catalog(root / case / "custom")
    assert protocol["images"] == 1 and protocol["plates"] == count
    assert scene["plates"][-1]["number"] == "粤B88888"
folder = root / "custom"
[batch] = (folder / "batches").iterdir()
[(path, row)] = records(batch / "mobile", "test")
assert row["capture"]["predicted"] == "" and row["plates"][0]["number"] == "皖AD45889"
[(path, row)] = records(batch / "macos", "test")
assert row["origin_source"] == row["capture"]["platform"] == "macos"
assert row["capture"]["predicted"] == "皖AD45880" and row["plates"][0]["number"] == "桂AD45880"
reserved = (set(), set())
folders, colors, files = custom.sources(folder, reserved, [])
pool, report = custom.collect(folder, reserved, folders, colors, files, "scene")
assert not pool and not report["images"]
assert reserved[0] == {"皖AD45889", "桂AD45880"}
protocol, rows = custom.test_catalog(folder)
assert protocol["images"] == 2 and protocol["groups"] == {"mobile": 1, "macos": 1}
assert {r["plates"][0]["color"] for r in rows} == {"绿"}
for origin in ("mobile", "macos"):
    [item] = samples(batch / origin, "test")
    for size in [(160, 64), (168, 48), (224, 224)]:
        assert item.read(size).shape == (size[1], size[0], 3)
print("PASS · plate/v1, Mac + mobile test isolation, color and model-specific rectification")
PY
