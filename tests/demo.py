"""Read a photo, directory of photos or rectified plate crops with ONNX Runtime."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import cv2

from apps.shared.inference import generate_rules as rules
from apps.shared.inference import native_photo
from tests import SAMPLE, SAMPLE_CORNERS
from training import MODELS
from training.data.manifest import SUFFIXES
from training.geometry.crop import Cropper, add_options
from training.inference import Detector, RecognitionModel, rectify
from training.recognition import ONNX_RECOGNIZERS


def plate_label(number, color, *, reference=False):
    tone = f"{color}牌" if color else "未提供底色"
    displayed = rules.display_number(number, reference)
    if displayed != number:
        return f"{displayed}  {tone}  （原始读数 {number}，第二位按字母 O 显示，请核对）"
    return f"{number or '空白'}  {tone}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", help="photo or folder, defaults to CCPD-Green")
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--recognizer", choices=ONNX_RECOGNIZERS, help="override the shared model selection")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--native", action="store_true", help="compare the complete device photo pipeline")
    backend.add_argument("--python", action="store_true", help="use the offline Python evaluation pipeline")
    parser.add_argument("--crop", action="store_true", help="the supplied photo is already a rectified plate")
    parser.add_argument("--retry", action="store_true", help="retry at 384 and 960 if no plate is detected")
    parser.add_argument(
        "--detector-models", type=Path, help="directory with pose26.onnx for a separate detector"
    )
    add_options(parser)
    args = parser.parse_args(argv)
    if args.native and (args.crop or args.box or args.ptn or args.retry):
        parser.error("--crop, --box, --ptn and --retry use the Python backend")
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
    with ExitStack() as stack:
        worker = None
        if not args.native:
            preview = args.models / "experimental" / (args.recognizer or "")
            source = args.models
            if args.recognizer and (preview / "interface.json").is_file() and not (source / "recognition" / args.recognizer).is_dir():
                source = preview
            recognition = RecognitionModel(source, recognizer=args.recognizer)
            detector = None if args.crop else Detector(args.detector_models or args.models)
            cropper = Cropper(box=args.box, ptn=args.ptn)
            print(f"识别模型 {recognition.recognizer}（Python 单模型）")
        else:
            name, worker = stack.enter_context(native_photo.photo_engine(args.models, args.detector_models, args.recognizer))
            print(f"识别模型 {name}（端侧共享引擎）")
        for photo in files:
            if folder:
                print(photo.name)
            frame = cv2.imread(str(photo))
            if frame is None:
                if folder:
                    print("无法读取，已跳过")
                    continue
                parser.error(f"Cannot open image: {photo}")
            if worker is not None:
                results = list(native_photo.scan(worker, frame))
                if not results:
                    print("未检测到车牌")
                for i, (number, color, double, score, mean, valid, corrected) in enumerate(results, 1):
                    tone = f"{color}牌" if color else "未提供底色"
                    layout = "双层" if double else "单层"
                    status = "正常" if valid else "待核对"
                    if corrected:
                        status += "，第二位 0 转 O"
                    print(f"{i}. {number or '空白'}  {tone}  {layout}  检测分 {score:.3f}  字符均分 {mean:.3f}  {status}")
            elif args.crop:
                if args.image is None:
                    frame = rectify(frame, SAMPLE_CORNERS, recognition.size)
                number, color, score = recognition.read(frame)
                print(f"{plate_label(number, color, reference=recognition.recognizer == 'cnn_ctc_ref')}  字符均分 {score:.3f}")
            else:
                scan(frame, detector, recognition, cropper, args.retry)


def scan(frame, detector, recognition, cropper, retry):
    detections = detector.detect(frame)
    if retry and not detections:
        detections = detector.retry(frame)
    if not detections:
        print("未检测到车牌")
    for i, (corners, detection_score, double) in enumerate(detections, 1):
        number, color, recognition_score = recognition.read(
            cropper(frame, corners, recognition.size), double_row=double
        )
        reference = recognition.recognizer == "cnn_ctc_ref"
        displayed = rules.display_number(number, reference)
        status = "正常" if rules.plausible(displayed, double, detection_score, recognition_score) else "待核对"
        layout = "双层" if double else "单层"
        print(
            f"{i}. {plate_label(number, color, reference=reference)}  {layout}  检测分 {detection_score:.3f}  字符均分 {recognition_score:.3f}  {status}"
        )


if __name__ == "__main__":
    main()
