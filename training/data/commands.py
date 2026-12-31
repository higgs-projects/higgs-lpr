"""Inspect the configured library or a standalone set of manifests."""

import json

from .manifest import audit
from .tasks import check_tasks


def dataset_paths(args):
    if not args.tasks:
        return {"dataset": args.paths.dataset, "splits": args.data}
    paths = {"root": args.paths.root, **args.tasks}
    if "recognition" in args.tasks:
        if (args.paths.root / "datasets/openits").is_dir():
            paths["openits"] = args.paths.root / "datasets/openits"
        for key in ("cblprd", "custom"):
            if key in args.paths.tasks:
                paths[key] = args.paths.tasks[key]
    return paths


def check_data(args):
    scenes = getattr(args, "scenes", None)
    if not args.tasks:
        summary = audit(args.data, scenes=scenes, verify_scenes=args.action == "check")
        if args.action == "check":
            meta = args.paths.dataset / "metadata/dataset.json"
            if meta.is_file() and all(
                path == args.paths.dataset / split for split, path in args.data.items()
            ):
                if json.loads(meta.read_bytes())["splits"] != summary:
                    raise ValueError("Dataset changed since publication")
        return summary
    if "openits" in args.tasks:
        from training import file_sha256

        folder = args.tasks["openits"]
        meta = json.loads((folder / "dataset.json").read_bytes())
        if file_sha256(folder / "index.jsonl") != meta["index_sha256"]:
            raise ValueError("Changed OpenITS index")
        summary = audit(folder, splits=("train",), workers=4)
        if summary != meta["splits"]:
            raise ValueError("OpenITS changed since publication")
        return {**summary, "performance": meta["performance"], "excluded": meta["excluded"]}
    if "custom" in args.tasks:
        from .custom import test_catalog

        return test_catalog(args.tasks["custom"])[0]
    if "cblprd" not in args.tasks:
        return check_tasks(args.tasks, scenes=scenes, verify_scenes=args.action == "check")
    root = args.tasks["cblprd"]
    summary = audit(root, splits=("train", "val"), workers=5)
    meta = root / "metadata/dataset.json"
    if meta.is_file() and json.loads(meta.read_bytes())["splits"] != summary:
        raise ValueError("CBLPRD changed since publication")
    return summary
