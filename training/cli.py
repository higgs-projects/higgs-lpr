"""Train and evaluate a plate detector and a number/colour recognition model."""

import argparse
import re
from pathlib import Path

from .data.paths import add_options, configure
from .recognition import WEIGHTS


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def add_train_options(parser):
    parser.add_argument("--parallel", action="store_true", help="run the two models in separate processes")
    parser.add_argument("--seed", type=int, default=3912)

    detector = parser.add_argument_group("detector")
    detector.add_argument("--detector-epochs", type=positive_int, default=30)
    detector.add_argument("--detector-batch", "--batch", type=positive_int, default=8)
    detector.add_argument(
        "--detector-size", "--size", type=positive_int, default=640, help="input resolution"
    )
    detector.add_argument("--detector-device", default=None, help="YOLO device, e.g. cpu, mps or 0")

    parser.add_argument("--device", help="device for all selected tasks, e.g. cpu or mps")
    recognition = parser.add_argument_group("number and colour recognition")
    recognition.add_argument("--recognition-device", choices=("cpu", "mps", "cuda"))
    recognition.add_argument("--ctc-scratch", action="store_true", help="initialize CNNCTC randomly")
    recognition.add_argument("--recognition-epochs", type=positive_int, default=15)
    recognition.add_argument("--recognition-batch", type=positive_int)
    recognition.add_argument(
        "--recognition-width",
        type=int,
        choices=(128, 512, 1024, 4096),
        default=128,
        help="hidden channels in the recognition model's slot context module",
    )
    recognition.add_argument(
        "--recognition-prefix-cap",
        type=positive_int,
        help="maximum training plates per first character in the main OCR set, before supplements",
    )
    recognition.add_argument("--cblprd", type=Path, nargs="?", const=True, help="add CBLPRD training crops")
    recognition.add_argument(
        "--cblprd-per-type", type=positive_int, default=200, help="crop limit per plate type"
    )
    recognition.add_argument(
        "--color", type=Path, nargs="?", const=True, help="fit colour head on extra crops"
    )
    recognition.add_argument(
        "--color-only", action="store_true", help="freeze OCR and train only the colour head"
    )
    recognition.add_argument("--color-epochs", type=positive_int, default=15)


def validate_train_options(args, parser):
    if args.device:
        if args.target == "both":
            args.detector_device = args.detector_device or args.device
            if args.device in ("cpu", "mps", "cuda"):
                args.recognition_device = args.recognition_device or args.device
        elif getattr(args, f"{args.target}_device"):
            parser.error("--device conflicts with the explicit task device")
        else:
            setattr(args, f"{args.target}_device", args.device)
    del args.device
    args.detector_device = args.detector_device or "cpu"
    args.recognition_device = args.recognition_device or "cpu"
    if args.recognition_device not in ("cpu", "mps", "cuda"):
        parser.error("Use cpu, mps or cuda for recognition")
    defaults = {"spatial_attention": 192, "cnn_ctc": 64, "svtr": 32, "translprnet": 32}
    args.recognition_batch = args.recognition_batch or defaults[args.recognizer]
    if args.ctc_scratch and (args.recognizer != "cnn_ctc" or args.color_only):
        parser.error("--ctc-scratch requires --recognizer cnn_ctc with OCR training")
    if args.recognizer != "spatial_attention" and args.recognition_width != 128:
        parser.error("--recognition-width is only available for SpatialAttention")
    if args.parallel and args.target != "both":
        parser.error("--parallel requires both targets")
    if args.detector_size < 96 or args.detector_size % 32:
        parser.error("--detector-size must be a multiple of 32 and at least 96")
    if args.recognition_prefix_cap and (args.target == "detector" or args.color_only):
        parser.error("--recognition-prefix-cap requires OCR training")
    if args.color_only and (args.target != "recognition" or args.cblprd or args.recognition_width != 128):
        parser.error("--color-only requires --target recognition with the original width and no --cblprd")
    if args.target == "detector" and (args.color or args.cblprd):
        parser.error("--color and --cblprd require recognition training")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="uv run -m training", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for command, description in (
        ("paths", "show dataset paths"),
        ("check", "validate annotations and split isolation"),
        ("train", "fine-tune and export one or both models"),
        ("evaluate", "score a run on its held-out test set"),
        ("export", "export initial checkpoints without training"),
        ("publish", "publish verified ONNX files to the shared models directory"),
    ):
        sub = commands.add_parser(command, help=description)
        if command not in ("export", "publish"):
            add_options(sub.add_argument_group("dataset"), command)
        if command == "publish":
            sub.add_argument("--target", choices=("both", "detector", "recognition"))
        if command in ("train", "export", "evaluate", "publish"):
            sub.add_argument("--run", required=True, help="experiment name in training/output")
        if command in ("train", "export"):
            sub.add_argument(
                "--recognizer",
                choices=tuple(WEIGHTS),
                default="spatial_attention",
                help="Number and colour model (default: %(default)s).",
            )
            sub.add_argument("--recognition-weights", type=Path, help="initial or exported reader checkpoint")
            sub.add_argument("--target", choices=("both", "detector", "recognition"), default="both")
        if command == "train":
            add_train_options(sub)

    args = parser.parse_args(argv)
    if hasattr(args, "run") and not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", args.run):
        parser.error("use a simple run name")
    if args.action in ("train", "export"):
        if args.target == "detector":
            if args.recognizer != "spatial_attention" or args.recognition_weights:
                parser.error("Recognizer arguments require a recognition task")
        else:
            scratch = getattr(args, "ctc_scratch", False)
            if args.recognition_weights and scratch:
                parser.error("--ctc-scratch conflicts with --recognition-weights")
            if args.recognition_weights:
                args.recognition_weights = args.recognition_weights.expanduser().resolve()
            elif not scratch and (
                args.recognizer in ("cnn_ctc", "spatial_attention") or WEIGHTS[args.recognizer].is_file()
            ):
                args.recognition_weights = WEIGHTS[args.recognizer]
            if args.recognition_weights and not args.recognition_weights.is_file():
                parser.error("Recognition checkpoint does not exist")
            if not args.recognition_weights and (args.action == "export" or args.color_only):
                parser.error("Export and colour-only training require --recognition-weights")
    if args.action == "train":
        validate_train_options(args, parser)
    if args.action not in ("export", "publish"):
        configure(args, parser)
    return args
