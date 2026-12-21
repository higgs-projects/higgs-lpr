"""Read a photo, directory of photos or rectified plate crops with ONNX Runtime."""

import argparse
from pathlib import Path

import cv2

from tests import SAMPLE, SAMPLE_CORNERS
from training import MODELS
from training.data.manifest import SUFFIXES
from training.geometry.crop import Cropper, add_options
from training.inference import Detector, Reader, rectify
from training.recognition import INPUTS


def plate_label(number, color):
    return f"{number or '空白'}  {color}牌"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", help="photo or folder, defaults to CCPD-Green")
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--recognizer", choices=INPUTS, help="override the shared model selection")
    parser.add_argument("--crop", action="store_true", help="the supplied photo is already a rectified plate")
    parser.add_argument("--retry", action="store_true", help="retry at 384 and 960 if no plate is detected")
    parser.add_argument(
        "--detector-models", type=Path, help="directory with pose26.onnx for a separate detector"
    )
    add_options(parser)
    args = parser.parse_args(argv)
    if args.crop and (args.ptn or args.box):
        parser.error("--ptn and --box require a scene with detected corners")
    path = args.image or SAMPLE
    folder = path.is_dir()
    if folder:
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
        if not files:
            parser.error(f"No images in {path}")
    else:
        files = [path]
    reader = Reader(args.models, recognizer=args.recognizer)
    detector = None if args.crop else Detector(args.detector_models or args.models)
    cropper = Cropper(box=args.box, ptn=args.ptn)
    print(f"识别模型 {reader.recognizer}")
    for photo in files:
        if folder:
            print(photo.name)
        frame = cv2.imread(str(photo))
        if frame is None:
            if folder:
                print("无法读取，已跳过")
                continue
            parser.error(f"Cannot open image: {photo}")
        if args.crop:
            if args.image is None:
                frame = rectify(frame, SAMPLE_CORNERS, reader.size)
            number, color, score = reader.read(frame)
            print(f"{plate_label(number, color)}  字符均分 {score:.3f}")
        else:
            scan(frame, detector, reader, cropper, args.retry)


def scan(frame, detector, reader, cropper, retry):
    detections = detector.detect(frame)
    if retry and not detections:
        detections = detector.retry(frame)
    if not detections:
        print("未检测到车牌")
    for i, (corners, detection_score, double) in enumerate(detections, 1):
        number, color, reader_score = reader.read(cropper(frame, corners, reader.size))
        layout = "双层" if double else "单层"
        print(
            f"{i}. {plate_label(number, color)}  {layout}  检测分 {detection_score:.3f}  字符均分 {reader_score:.3f}"
        )


if __name__ == "__main__":
    main()
