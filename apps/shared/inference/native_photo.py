"""Send decoded photos to one shared C++ engine per demo invocation."""

import hashlib
import os
import platform
import struct
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from training import MODELS
from training.bundle import POSE, detector_path, recognition_path
from training.recognition import ONNX_FILES

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "apps/shared/inference"


def executable():
    apple_sdk = ROOT / "apps/macos/build"
    if not (apple_sdk / "libonnxruntime.1.22.0.dylib").is_file():
        apple_sdk = ROOT / "apps/ios/build"
    sdk = Path(os.environ.get("ORT_ROOT", apple_sdk)).resolve()
    include = sdk / "include"
    lib = sdk / "lib"
    if sys.platform == "darwin":
        library = lib / "libonnxruntime.dylib" if lib.is_dir() else sdk / "libonnxruntime.1.22.0.dylib"
    else:
        library = lib / "libonnxruntime.so"
    if not (include / "onnxruntime_cxx_api.h").is_file() or not library.is_file():
        raise RuntimeError(
            "需要 ONNX Runtime C++ SDK。macOS 可运行 python3 apps/ios/prepare.py --macos 并设置 "
            "ORT_ROOT=apps/macos/build，Linux 请设置 ORT_ROOT 指向 SDK。"
        )
    compiler = os.environ.get("CXX", "c++")
    identity = hashlib.sha256(
        str((library, library.stat().st_mtime_ns, compiler, platform.machine())).encode()
    )
    for source in [ENGINE / "Photo.cpp", *sorted(ENGINE.glob("*.hpp")), *sorted(include.glob("*.h"))]:
        identity.update(source.read_bytes())
    build = ROOT / "tests/build"
    build.mkdir(exist_ok=True)
    binary = build / ("photo-" + identity.hexdigest()[:16])
    if not binary.is_file():
        with TemporaryDirectory(dir=build) as tmp:
            output = Path(tmp) / "photo"
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O2",
                    "-ffp-contract=off",
                    "-isystem",
                    include,
                    ENGINE / "Photo.cpp",
                    library,
                    f"-Wl,-rpath,{library.parent}",
                    "-o",
                    output,
                ],
                check=True,
            )
            output.replace(binary)
    return binary


@contextmanager
def photo_engine(models, detector_models, recognizer):
    preview = models / "experimental" / (recognizer or "")
    source = (
        preview
        if recognizer
        and (preview / "interface.json").is_file()
        and not (models / "recognition" / recognizer).is_dir()
        else models
    )
    name, recognition = recognition_path(source, recognizer)
    detector = detector_path(detector_models or models)
    binary = executable()
    with TemporaryDirectory() as tmp:
        # Engine discovers the two optional rescue readers next to the detector, as in an app bundle.
        folder = Path(tmp)
        (folder / POSE).symlink_to(detector.resolve(strict=True))
        for key in ("cnn_ctc", "cnn_ctc_ref"):
            filename = ONNX_FILES[key]
            path = detector.parent / filename
            if key == name:
                path = recognition
            elif not path.is_file():
                catalog = models if (models / "selection.json").is_file() else MODELS
                _, path = recognition_path(catalog, key)
            (folder / filename).symlink_to(path.resolve(strict=True))
        with subprocess.Popen(
            [binary, folder / POSE, recognition], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as worker:
            try:
                yield name, worker
            finally:
                worker.stdin.close()
            if worker.wait():
                raise RuntimeError("共享推理引擎退出异常")


def write_frame(worker, image):
    h, w = image.shape[:2]
    if min(w, h) < 2 or w * h > (2**31 - 1) // 4:
        raise ValueError(f"Unsupported image size: {w} × {h}")
    pixels = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    if sys.byteorder != "little":
        pixels = pixels[:, :, ::-1].copy()
    worker.stdin.write(struct.pack("=ii", w, h))
    worker.stdin.write(memoryview(pixels))


def scan(worker, image):
    write_frame(worker, image)
    worker.stdin.flush()
    count = worker.stdout.readline()
    if not count:
        raise RuntimeError("共享推理引擎未返回结果")
    for _ in range(int(count)):
        number, color, double, score, mean, valid, corrected = (
            worker.stdout.readline().decode().rstrip("\n").split("\t")
        )
        number = "".join(chr(int(code)) for code in number.split())
        yield (
            number,
            chr(int(color)) if int(color) else None,
            bool(int(double)),
            float(score),
            float(mean),
            bool(int(valid)),
            bool(int(corrected)),
        )


@contextmanager
def single_model(detector, recognition, *, ocr_only=False):
    """Paired evaluation uses only the two specified graphs and the raw engine entry points."""
    with subprocess.Popen(
        [executable(), detector, recognition, "--ocr-only" if ocr_only else "--single-model"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as worker:
        try:
            yield worker
        finally:
            worker.stdin.close()
        if worker.wait():
            raise RuntimeError("Native single-model evaluation failed")


def evaluate_frame(worker, image, targets, size):
    import numpy as np

    write_frame(worker, image)
    worker.stdin.write(struct.pack("=i", len(targets)))
    for quad, double in targets:
        worker.stdin.write(struct.pack("=8fB", *np.asarray(quad).ravel(), bool(double)))
    worker.stdin.flush()
    boxes = []
    for _ in range(int(worker.stdout.readline())):
        *quad, score, double = worker.stdout.readline().split()
        boxes.append((np.asarray(quad, dtype=np.float32).reshape(4, 2), float(score), bool(int(double))))
    reads = []
    for _ in targets:
        codes, length = worker.stdout.readline().split(b"\t")
        if int(length) != 3 * size[0] * size[1]:
            raise ValueError("Unexpected native tensor dimensions")
        tensor = np.frombuffer(worker.stdout.read(int(length) * 4), np.float32).reshape(3, size[1], size[0])
        reads.append(("".join(chr(int(code)) for code in codes.split()), tensor))
    return boxes, reads
