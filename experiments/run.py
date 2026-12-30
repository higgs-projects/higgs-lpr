"""按步骤运行识别对照实验。配方、训练和计分仍由 training 实现。"""

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

from training import MODELS, OUTPUT, ROOT
from training.cli import positive_int
from training.data.library import ARCHIVES
from training.recognition import INPUTS, ONNX_RECOGNIZERS


def run_name(value):
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", value):
        raise argparse.ArgumentTypeError("运行名只能包含字母、数字、下划线、点和短横线，不能以点开头")
    return value


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    for step, title in (
        ("check", "显示数据路径，检查公开库的划分和测试集隔离"),
        ("reference", "评测仓库中已有的模型，无需训练"),
        ("sample", "预览第一轮训练样本"),
        ("train", "训练一个识别器并导出 ONNX"),
        ("evaluate", "对训练结果做内部测试"),
        ("benchmark", "按数据来源评测训练好的识别器"),
        ("compare", "汇总指定目录里的分来源报告"),
    ):
        p = steps.add_parser(step, help=title, description=title)
        if step == "compare":
            p.add_argument("folders", nargs="+", type=Path, help="本脚本生成的报告目录，可指定多个")
            continue
        p.add_argument("--dry-run", action="store_true", help="只显示将要执行的命令")
        if step in ("train", "evaluate", "benchmark"):
            p.add_argument("--run", required=True, type=run_name, help="training/output 下的训练名")
        if step in ("sample", "train"):
            p.add_argument("--recipe", required=True, help="基础配方名或 TOML 路径，控制训练样本")
        if step == "train":
            p.add_argument("--model", choices=INPUTS, required=True, help="要训练的识别器")
            p.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True, help="训练设备")
            p.add_argument("--epochs", type=positive_int, default=15, help="训练轮数，默认 15")
            p.add_argument("--batch", type=positive_int, default=32, help="每批车牌数，默认 32")
            p.add_argument("--ctc-scratch", action="store_true", help="CNN + CTC 不加载预训练权重")
            p.add_argument("--svtr-guidance", action="store_true", help="SVTR-T 加入邻字监督")
        if step == "reference":
            p.add_argument("--model", choices=(*ONNX_RECOGNIZERS, "all"), required=True, help="已有模型名")
        if step in ("reference", "benchmark"):
            p.add_argument(
                "--source",
                required=True,
                choices=(*ARCHIVES, "all", "custom"),
                help="评测来源，all 只含五个公开来源",
            )
            p.add_argument("--output", type=Path, required=True, help="新建的报告目录")
            p.add_argument("--limit", type=positive_int, help="每个来源只测前几张图，仅用于试跑")
            p.add_argument("--workers", type=positive_int, default=1, help="CPU 并行数，默认 1")
            p.add_argument("--diagnostic", action="store_true", help="仅测 custom 中已知重叠或历史待核实的样本")
    args = parser.parse_args()
    if args.step == "train":
        if args.ctc_scratch and args.model != "cnn_ctc":
            parser.error("--ctc-scratch 只用于 cnn_ctc")
        if args.svtr_guidance and args.model != "svtr":
            parser.error("--svtr-guidance 只用于 svtr")
    if getattr(args, "diagnostic", False) and args.source != "custom":
        parser.error("--diagnostic 只用于 custom")
    return args


def commands(args):
    if args.step == "check":
        yield "training", "paths"
        yield ("training.data.library.audit",)
    elif args.step == "sample":
        yield "training", "sample", "--recipe", args.recipe
    elif args.step == "train":
        cmd = [
            "training",
            "train",
            "--target",
            "recognition",
            "--recognizer",
            args.model,
            "--recipe",
            args.recipe,
            "--run",
            args.run,
            "--device",
            args.device,
            "--recognition-epochs",
            args.epochs,
            "--recognition-batch",
            args.batch,
        ]
        if args.ctc_scratch:
            cmd.append("--ctc-scratch")
        if args.svtr_guidance:
            cmd.append("--svtr-guidance")
        yield cmd
    elif args.step == "evaluate":
        yield "training", "evaluate", "--run", args.run
    else:
        base = ["training.benchmark", args.source, "--by-province", "--workers", args.workers]
        if args.limit:
            base.extend(["--limit", args.limit])
        if args.diagnostic:
            base.append("--diagnostic")
        if args.step == "benchmark":
            yield *base, "--models", OUTPUT / args.run / "models", "--output", args.output / args.run
        else:
            for model in ONNX_RECOGNIZERS if args.model == "all" else [args.model]:
                # Mac 的实验快照与正式模型分开存放。
                folder = MODELS
                if model in ("svtr", "translprnet") and not (MODELS / "recognition" / model).is_dir():
                    folder = MODELS / "experimental" / model
                    if args.model == "all" and not folder.is_dir():
                        continue
                yield *base, "--models", folder, "--recognizer", model, "--output", args.output / model


def percent(value):
    return "未测" if value is None else f"{value:.3%}"


def compare(folders):
    protocols = {}
    results = []
    for folder in folders:
        files = sorted(folder.glob("*/*.province*.json"))
        if not files:
            raise SystemExit(f"没有分来源报告，请检查目录 {folder}")
        for path in files:
            row = json.loads(path.read_text())
            total, lighting = row["total"], row["time_of_day"]
            source = row["source"]
            # 同一来源只比较相同划分和裁图方式，试跑不与完整集混排。
            diagnostic = row.get("split") == "diagnostic" or ".diagnostic." in path.name
            key = (
                row["index_sha256"],
                row["evaluation"],
                row["geometry"],
                row["limited"],
                diagnostic,
                total["images"],
                total["plates"],
            )
            if protocols.setdefault(source, key) != key:
                raise SystemExit(f"{path} 的数据或评测方式不同，请分开查看")
            if row["limited"]:
                source += "（试跑）"
            if diagnostic:
                source += "（诊断）"
            results.append(
                (
                    source,
                    path.parent.name,
                    f"{total['exact']}/{total['plates']}",
                    percent(total["exact_per_plate"]),
                    percent(row["prefix_macro_accuracy"]),
                    percent(lighting["day"]["accuracy"]),
                    percent(lighting["night"]["accuracy"]),
                    lighting["unknown"]["plates"],
                )
            )
    print("来源\t模型或运行名\t正确/总数\t整牌\t各省首字平均\t白天\t夜晚\t时段未知")
    for values in sorted(results, key=lambda r: r[0]):
        print(*values, sep="\t")


def main():
    args = arguments()
    if args.step == "compare":
        compare(args.folders)
        return
    if args.step in ("reference", "benchmark"):
        args.output = args.output.resolve()
        if not args.dry_run:
            if args.output.exists():
                raise SystemExit(f"为保留原报告，请换一个新的 --output 目录：{args.output}")
            args.output.mkdir(parents=True)
    for cmd in commands(args):
        argv = ["-m", *map(str, cmd)]
        print(shlex.join(["uv", "run", "--locked", *argv]), flush=True)
        if not args.dry_run:
            result = subprocess.run([sys.executable, *argv], cwd=ROOT.parent)
            if result.returncode:
                raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
