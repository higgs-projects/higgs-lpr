"""Command entry point. Data checks and ONNX evaluation do not import PyTorch."""

import json

from . import OUTPUT
from .cli import parse_args
from .data.commands import check_data, dataset_paths


def main(argv=None):
    args = parse_args(argv, output=OUTPUT)
    if args.action in ("formal", "accept"):
        from .formal import run

        run(args, OUTPUT)
        return
    if args.action == "sample":
        from .recipes.sampling import preview

        print(json.dumps(preview(args), ensure_ascii=False, indent=2))
        return
    if args.action == "publish":
        from .publish import publish

        publish(OUTPUT / args.run, target=args.target, confirm=args.confirm)
        return
    summary = None
    if args.action != "export":
        if args.action == "paths":
            summary = dataset_paths(args)
        else:
            summary = check_data(args)
        print(json.dumps(summary, indent=2, default=str, ensure_ascii=False), flush=True)

    if args.action == "evaluate":
        from .evaluate import evaluate

        evaluate(OUTPUT / args.run, args.data, summary, tasks=args.tasks, scenes=args.scenes)
    elif args.action in ("train", "export"):
        from .pipeline import run_pipeline

        run_pipeline(args, summary)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        raise SystemExit(str(error)) from error
