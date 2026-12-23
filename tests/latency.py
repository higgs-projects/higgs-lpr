"""Time the two ONNX models on a local CPU, without PyTorch or a labelled dataset."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import onnxruntime as ort

from tests import SAMPLE
from training import MODELS, file_sha256
from training.inference import Detector, RecognitionModel, rectify
from training.recognition import ONNX_RECOGNIZERS


def measure(models, image, threads, repeats, warmup=5, *, recognizer=None):
    cv2.setNumThreads(1)
    detector = Detector(models, threads=threads)
    recognition = RecognitionModel(models, threads=threads, recognizer=recognizer)
    timings = []
    for i in range(repeats + warmup):
        start = perf_counter_ns()
        boxes = detector.detect(image)
        if not boxes:
            raise ValueError("No detection. Use a vehicle photo with a visible plate.")
        quad, _, double = max(boxes, key=lambda box: box[1])
        located = perf_counter_ns()
        plate = rectify(image, quad, recognition.size)
        cropped = perf_counter_ns()
        recognition.read(plate, double_row=double)
        end = perf_counter_ns()
        if i >= warmup:
            timings.append((located - start, cropped - located, end - cropped, end - start))
    latencies = np.percentile(np.asarray(timings) * 1e-6, [50, 95], axis=0)
    stages = ("detect", "rectify", "read", "total")
    weights = {}
    for path in (detector.path, recognition.path):
        weights[path.name] = dict(bytes=path.stat().st_size, sha256=file_sha256(path))
    return dict(
        platform=platform.system(),
        machine=platform.machine(),
        runtime=ort.__version__,
        provider="CPUExecutionProvider",
        threads=threads,
        repeats=repeats,
        warmup=warmup,
        image=list(image.shape),
        recognizer=recognition.recognizer,
        models=weights,
        ms={
            stage: dict(p50=round(p50, 3), p95=round(p95, 3))
            for stage, (p50, p95) in zip(stages, latencies.T, strict=True)
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=SAMPLE)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--recognizer", choices=ONNX_RECOGNIZERS, help="override the shared model selection")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1:
        parser.error("Expected positive threads and repeats")
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Cannot open image: {args.image}")
    print(
        json.dumps(
            measure(args.models, image, args.threads, args.repeats, recognizer=args.recognizer), indent=2
        )
    )


if __name__ == "__main__":
    main()
