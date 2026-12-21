"""Inspect the configured library or a standalone set of manifests."""

import json

from .manifest import audit
from .tasks import check_tasks


def dataset_paths(args):
    if not args.tasks:
        return {"dataset": args.paths.dataset, "splits": args.data}
    paths = {"root": args.paths.root, **args.tasks}
    if "recognition" in args.tasks and "cblprd" in args.paths.tasks:
        paths["cblprd"] = args.paths.tasks["cblprd"]
    return paths


def check_data(args):
    if not args.tasks:
        summary = audit(args.data)
        if args.action == "check":
            meta = args.paths.dataset / "metadata/dataset.json"
            if meta.is_file() and all(path == args.paths.dataset / split for split, path in args.data.items()):
                if json.loads(meta.read_bytes())["splits"] != summary:
                    raise ValueError("Dataset changed since publication")
        return summary
    if "cblprd" not in args.tasks:
        return check_tasks(args.tasks)
    root = args.tasks["cblprd"]
    summary = audit(root, splits=("train", "val"), workers=5)
    meta = root / "metadata/dataset.json"
    if meta.is_file() and json.loads(meta.read_bytes())["splits"] != summary:
        raise ValueError("CBLPRD changed since publication")
    return summary
