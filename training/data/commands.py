"""Inspect the configured library or a standalone set of manifests."""

import json

from .manifest import audit
from .tasks import check_tasks


def dataset_paths(args):
    if not args.tasks:
        return {"dataset": args.paths.dataset, "splits": args.data}
    paths = {"root": args.paths.root, **args.tasks}
    if "recognition" in args.tasks:
        for key in ("cblprd", "clpr", "glpd", "custom"):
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
    if "custom" in args.tasks:
        from .custom import test_catalog

        return test_catalog(args.tasks["custom"])[0]
    if "clpr" in args.tasks or "glpd" in args.tasks:
        from . import clpr, glpd

        key = args.source
        checker = clpr.check if key == "clpr" else glpd.check
        return checker(args.tasks[key], args.paths.root / "originals", full=True)
    if "cblprd" not in args.tasks:
        return check_tasks(args.tasks, scenes=scenes, verify_scenes=args.action == "check")
    root = args.tasks["cblprd"]
    summary = audit(root, splits=("train", "val"), workers=5)
    meta = root / "metadata/dataset.json"
    if meta.is_file() and json.loads(meta.read_bytes())["splits"] != summary:
        raise ValueError("CBLPRD changed since publication")
    return summary
