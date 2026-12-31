"""Train and evaluate a plate detector and a number/colour recognition model."""

import argparse
import re
from pathlib import Path

from .data.paths import add_options, configure
from .recognition import INITIAL_WEIGHTS, INPUTS
from .sampling.recipe import configure as configure_recipe
from .sampling.recipe import preset_names


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def add_recipe_options(parser, *, preview=False):
    parser.add_argument(
        "--ctc-upstream", action="store_true",
        help="CNN+CTC: shuffle the real manifest once per epoch, train OCR and colour separately",
    )
    parser.add_argument(
        "--recipe", required=preview, help=f"OCR sampling preset ({', '.join(preset_names())}) or .toml file"
    )
    parser.add_argument("--seed", type=int, help="override recipe seed (otherwise 3912)")
    parser.add_argument(
        "--rectification",
        choices=("scene", "crop"),
        default="scene",
        help="project original scenes to model size (default) or reproduce the 160 x 64 crop before resizing",
    )
    parser.add_argument("--cblprd", type=Path, nargs="?", const=True, help="add CBLPRD training crops")


def add_train_options(parser):
    parser.add_argument("--parallel", action="store_true", help="run the two models in separate processes")
    add_recipe_options(parser)

    detector = parser.add_argument_group("detector")
    detector.add_argument("--detector-epochs", type=positive_int, default=30)
    detector.add_argument("--detector-batch", "--batch", type=positive_int, default=8)
    detector.add_argument(
        "--detector-size", "--size", type=positive_int, default=640, help="input resolution"
    )
    detector.add_argument("--detector-device", default=None, help="YOLO device, e.g. cpu, mps or 0")

    parser.add_argument("--device", help="device for all selected tasks, e.g. cpu or mps")
    recognition = parser.add_argument_group("number and colour recognition")
    recognition.add_argument("--resume-from", metavar="RUN", help="continue an SVTR recipe in a new run")
    recognition.add_argument(
        "--resume-best", action="store_true", help="restart after the selected SVTR epoch without AdamW state"
    )
    recognition.add_argument("--recognition-device", choices=("cpu", "mps", "cuda"))
    recognition.add_argument("--full-network", action="store_true", help="unfreeze the ClearLPR backbone")
    recognition.add_argument(
        "--learning-rate", type=float, help="initial OCR rate for full CNN+CTC or ClearLPR"
    )
    recognition.add_argument(
        "--prefer-earlier", action="store_true", help="break exact-match ties by earliest epoch"
    )
    recognition.add_argument(
        "--clearlpr-aux-ctc", action="store_true", help="use the author's training-only CTC branch"
    )
    recognition.add_argument(
        "--svtr-upstream", action="store_true", help="use the PaddleOCR SVTR-Tiny optimizer and CTC objective"
    )
    recognition.add_argument("--ctc-scratch", action="store_true", help="initialize CNNCTC randomly")
    recognition.add_argument(
        "--svtr-constant-lr",
        action="store_true",
        help="fine-tune SVTR-T with a constant 0.0005 learning rate and no warmup",
    )
    recognition.add_argument(
        "--svtr-guidance",
        action="store_true",
        help="train SVTR-T with a removable bidirectional context head",
    )
    recognition.add_argument("--recognition-epochs", type=positive_int)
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
    recognition.add_argument(
        "--cblprd-per-type",
        type=positive_int,
        help="crop limit per plate type without a recipe (default 200)",
    )
    recognition.add_argument(
        "--color", type=Path, nargs="?", const=True, help="after OCR selection freeze OCR and fit colour on a separate crop dataset"
    )
    recognition.add_argument(
        "--color-only", action="store_true", help="freeze OCR and train only the colour head"
    )
    recognition.add_argument("--color-epochs", type=positive_int)


def validate_train_options(args, parser):
    if args.ctc_upstream:
        if args.recognizer != "cnn_ctc" or args.target != "recognition" or args.recognition_prefix_cap:
            parser.error("--ctc-upstream requires CNN+CTC recognition without a prefix cap")
        args.recognition_batch = args.recognition_batch or 256
        args.prefer_earlier = not args.color_only
    args.recognition_epochs = args.recognition_epochs or (100 if args.ctc_upstream else 15)
    args.color_epochs = args.color_epochs or (120 if args.ctc_upstream else 15)
    if args.resume_best and not args.resume_from:
        parser.error("--resume-best requires --resume-from RUN")
    if args.resume_from is not None:
        if (
            not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", args.resume_from)
            or args.resume_from == args.run
        ):
            parser.error("--resume-from requires a different existing run name")
        if (
            args.recognizer != "svtr"
            or args.target != "recognition"
            or not args.recipe
            or args.color_only
            or args.recognition_weights
        ):
            parser.error("--resume-from requires SVTR recipe training without initial weights")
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
    defaults = {"clearlpr": 192, "cnn_ctc": 64, "svtr": 32}
    args.recognition_batch = args.recognition_batch or defaults[args.recognizer]
    if args.full_network and (
        args.recognizer != "clearlpr"
        or args.recognition_width != 128
        or args.target == "detector"
        or args.color_only
    ):
        parser.error("--full-network requires ClearLPR OCR training at the original width")
    if args.learning_rate is not None or args.prefer_earlier:
        if (
            not (args.full_network or args.recognizer == "cnn_ctc")
            or args.color_only
            or args.target == "detector"
        ):
            parser.error("Learning rate and tie-break overrides require full CNN+CTC or ClearLPR training")
        if args.learning_rate is not None and not 0 < args.learning_rate < float("inf"):
            parser.error("--learning-rate must be finite and positive")
    if args.clearlpr_aux_ctc and not args.full_network:
        parser.error("--clearlpr-aux-ctc requires --full-network and original ClearLPR weights")
    if args.svtr_upstream and (
        args.recognizer != "svtr" or args.color_only or args.svtr_guidance or args.svtr_constant_lr
        or not (args.recognition_weights or args.resume_from)
    ):
        parser.error("--svtr-upstream requires SVTR transfer weights or resume, without guidance or constant LR")
    if args.svtr_guidance and (args.recognizer != "svtr" or args.color_only or args.target == "detector"):
        parser.error("--svtr-guidance requires --recognizer svtr with OCR training")
    if args.svtr_constant_lr and (
        args.recognizer != "svtr"
        or args.color_only
        or args.svtr_guidance
        or not (args.recognition_weights or args.resume_from)
    ):
        parser.error("--svtr-constant-lr requires SVTR fine-tuning or resume without --svtr-guidance")
    if args.ctc_scratch and (args.recognizer != "cnn_ctc" or args.color_only):
        parser.error("--ctc-scratch requires --recognizer cnn_ctc with OCR training")
    if args.recognizer != "clearlpr" and args.recognition_width != 128:
        parser.error("--recognition-width is only available for ClearLPR")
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


def parse_args(argv=None, *, output=None):
    parser = argparse.ArgumentParser(prog="uv run -m training", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for command, description in (
        ("paths", "show dataset paths"),
        ("check", "validate annotations and split isolation"),
        ("sample", "preview an OCR sampling recipe without starting training"),
        ("train", "fine-tune and export one or both models"),
        ("formal", "train one configured recognizer, evaluate and stop for review"),
        ("accept", "verify a completed run against the release criteria"),
        ("evaluate", "score a run on its held-out test set"),
        ("export", "export initial checkpoints without training"),
        ("publish", "publish verified ONNX files to the shared models directory"),
    ):
        sub = commands.add_parser(command, help=description)
        if command in ("formal", "accept"):
            sub.add_argument(
                "--score-set",
                choices=("official", "reviewed"),
                default="official",
                help="release denominator. reviewed only excludes items in the frozen annotation audit",
            )
            sub.add_argument("--config", type=Path, help="dataset paths TOML")
            sub.add_argument("--root", type=Path, help="shared library root")
        elif command not in ("export", "publish"):
            add_options(sub.add_argument_group("dataset"), command)
        if command == "formal":
            sub.add_argument("--device", choices=("mps", "cuda", "cpu"), help="override profile device")
            sub.add_argument("--profile", required=True, help="training/configs name or TOML path")
            sub.add_argument(
                "--plan", action="store_true", help="show resolved settings without writing files"
            )
        if command == "accept":
            sub.add_argument("--measure", action="store_true", help="compute missing full CPU evaluations")
        if command in ("accept", "publish"):
            sub.add_argument("--target", choices=("both", "detector", "recognition"))
        if command == "publish":
            sub.add_argument("--confirm", required=True, help="SHA-256 of the reviewed acceptance.json")
        if command in ("train", "export", "evaluate", "formal", "accept", "publish"):
            sub.add_argument("--run", required=True, help="run name in training/output")
        if command in ("train", "export"):
            sub.add_argument(
                "--recognizer",
                choices=tuple(INPUTS),
                default="clearlpr",
                help="Number and colour model (default: %(default)s).",
            )
            sub.add_argument(
                "--recognition-weights", type=Path, help="initial or exported recognition checkpoint"
            )
            sub.add_argument(
                "--target",
                choices=("both", "detector", "recognition"),
                help="default: recognition with --recipe, both otherwise",
            )
        if command == "train":
            add_train_options(sub)
        if command == "sample":
            add_recipe_options(sub, preview=True)
            sub.add_argument("--epoch", type=positive_int, default=1)
            sub.add_argument(
                "--recognition-epochs",
                type=positive_int,
                default=15,
                help="total OCR epochs for the sampling schedule (default: 15)",
            )

    args = parser.parse_args(argv)
    if hasattr(args, "run") and not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", args.run):
        parser.error("use a simple run name")
    if args.action in ("train", "export"):
        if args.target is None:
            ocr = getattr(args, "recipe", None) is not None or getattr(args, "ctc_upstream", False)
            args.target = "recognition" if ocr else "both"
        if args.target == "detector":
            if args.recognizer != "clearlpr" or args.recognition_weights:
                parser.error("Recognizer arguments require a recognition task")
        else:
            scratch = getattr(args, "ctc_scratch", False)
            if args.recognition_weights and scratch:
                parser.error("--ctc-scratch conflicts with --recognition-weights")
            if args.recognition_weights:
                args.recognition_weights = args.recognition_weights.expanduser().resolve()
            elif not scratch and not getattr(args, "resume_from", None):
                args.recognition_weights = INITIAL_WEIGHTS.get(args.recognizer)
            if args.recognition_weights and not args.recognition_weights.is_file():
                parser.error("Recognition checkpoint does not exist")
            if not args.recognition_weights and (args.action == "export" or args.color_only):
                parser.error("Export and colour-only training require --recognition-weights")
    if args.action in ("train", "sample"):
        configure_recipe(args, parser)
    if args.action == "train":
        validate_train_options(args, parser)
    if args.action not in ("export", "publish", "formal", "accept"):
        configure(args, parser, output=output)
    return args
