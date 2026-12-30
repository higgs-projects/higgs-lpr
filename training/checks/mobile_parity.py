"""Desktop replay of identical BGRA pixels through Android JNI and the direct C++ API."""

import argparse
import json
import struct
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from apps.shared.inference import native_photo
from tests import SAMPLE
from training import MODELS
from training import ROOT as TRAINING
from training.bundle import CATALOG, stage
from training.recognition import ONNX_RECOGNIZERS

ROOT = TRAINING.parent
IOS = ROOT / "apps" / "ios"
LIB = IOS / "build/libonnxruntime.1.22.0.dylib"
SHARED = ROOT / "apps/shared/inference"


def compile_tools(work):
    engine = ROOT / "apps/android/app/src/main/java/dev/higgs/lpr/engine"
    subprocess.run(
        [
            "javac",
            "--release",
            "17",
            "-encoding",
            "UTF-8",
            "-d",
            work,
            *sorted(engine.glob("*.java")),
            ROOT / "apps/android/tools/Parity.java",
            ROOT / "apps/android/tools/ScanFolder.java",
        ],
        check=True,
    )
    java_home = Path(subprocess.check_output(["/usr/libexec/java_home"], text=True).strip())
    subprocess.run([
        "clang++", "-std=c++17", "-O2", "-ffp-contract=off", "-dynamiclib",
        "-I", SHARED, "-I", java_home / "include", "-I", java_home / "include/darwin",
        "-isystem", IOS / "build/include", ROOT / "apps/android/app/src/main/cpp/bridge.cpp",
        LIB, "-Wl,-rpath," + str(LIB.parent), "-o", work / "libhiggs_lpr.dylib",
    ], check=True)


def read_prediction(process, frame):
    process.stdin.write(frame)
    process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("Inference worker exited without a result")
    values = list(map(int, line.split()))
    if values == [0]:
        return "", None, None, 0
    count, color, double, *chars = values
    if count < 1 or not chars or double not in (0, 1):
        raise ValueError("Malformed inference result")
    return "".join(map(chr, chars)), chr(color) if color else None, double, count


def compare(work, image_path, models=MODELS, *, recognizer=None, switch_to=None, candidate=None):
    assets = work / "models"
    selected = stage(assets, models=models, recognizer=recognizer, mobile=True, candidate=candidate)
    catalog = json.loads((assets / CATALOG).read_bytes())
    published = {r["recognizer"]: r["file"] for r in catalog["recognizers"]}
    recognizers = [selected]
    files = [published[selected]]
    if switch_to:
        if switch_to == selected or switch_to not in published:
            raise ValueError("Choose another published recognizer with --switch-to")
        recognizers.extend([switch_to, selected])
        files.append(published[switch_to])
    print("pose26 + " + " → ".join(recognizers))
    compile_tools(work)
    binary = work / "Parity"
    subprocess.run(
        [
            "clang++",
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-I",
            ROOT / "apps/shared/inference",
            "-isystem",
            IOS / "build/include",
            IOS / "Tests/Parity.cpp",
            LIB,
            "-Wl,-rpath," + str(LIB.parent),
            "-o",
            binary,
        ],
        check=True,
    )
    commands = [
        ["java", "-Xcheck:jni", "-Djava.library.path="+str(work), "-cp", str(work), "Parity", assets, *files],
        [binary, assets, *files],
    ]
    if image_path:
        frames = [("photo", cv2.imread(str(image_path)))]
    else:
        frames = [
            ("blank", np.full((384, 640, 3), 128, np.uint8)),
            ("ccpd-green", cv2.imread(str(SAMPLE))),
            ("synthetic", cv2.imread(str(ROOT / "docs/demo.png"))),
        ]
    with ExitStack() as stack:
        children = [
            stack.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE))
            for cmd in commands
        ]
        for step, recognizer in enumerate(recognizers):
            if step:
                # A zero-width record selects a recognizer by 1-based command line index.
                for child in children:
                    child.stdin.write(struct.pack("<ii", 0, files.index(published[recognizer]) + 1))
            demo = stack.enter_context(subprocess.Popen(
                [native_photo.executable(), assets / "pose26.onnx", assets / published[recognizer]],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            ))
            stack.callback(demo.stdin.close)
            for group, image in frames:
                if image is None or not all(2 <= v <= 4096 for v in image.shape[:2]):
                    raise ValueError("Unreadable or oversized input")
                h, w = image.shape[:2]
                frame = struct.pack("<ii", w, h) + cv2.cvtColor(image, cv2.COLOR_BGR2BGRA).tobytes()
                android, ios = [read_prediction(child, frame) for child in children]
                print(recognizer, group, "Android JNI", android, "Apple C++", ios)
                results = list(native_photo.scan(demo, image))
                photo = (*results[0][:3], len(results)) if results else ("", None, None, 0)
                if android != ios or photo != ios:
                    raise AssertionError(f"Photo parity mismatch for {group}: demo={photo}, Android={android}, Apple={ios}")
                if not image_path:
                    expected = {
                        "blank": ("", None, None, 0),
                        "ccpd-green": ("皖AD45889", None if recognizer == "clearlpr_ref" else "绿", 0, 1),
                        "synthetic": ("粤B88888", None if recognizer == "clearlpr_ref" else "蓝", 0, 1),
                    }[group]
                    if android != expected or ios != expected:
                        raise AssertionError(f"Unexpected result for {group}")
            demo.stdin.close()
            if demo.wait(timeout=20):
                raise RuntimeError("Demo engine failed")
        for child in children:
            child.stdin.write(bytes(8))
            child.stdin.flush()
            if child.wait(timeout=20):
                raise RuntimeError("Inference worker failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, nargs="?")
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--candidate", type=Path, help="use the candidate run without updating models/")
    parser.add_argument("--recognizer", choices=ONNX_RECOGNIZERS, help="override the shared model selection")
    parser.add_argument(
        "--switch-to", choices=ONNX_RECOGNIZERS, help="replay with another recognizer and switch back"
    )
    args = parser.parse_args(argv)
    if not LIB.is_file():
        raise SystemExit("Run uv run --no-group train apps/ios/prepare.py first.")
    with tempfile.TemporaryDirectory() as folder:
        compare(
            Path(folder),
            args.photo,
            args.models.resolve(),
            recognizer=args.recognizer,
            switch_to=args.switch_to,
            candidate=args.candidate,
        )


if __name__ == "__main__":
    main()
