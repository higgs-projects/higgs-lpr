"""Compose portable training profiles and dispatch one queue step at a time."""

import argparse
import json
import os
import tomllib
from functools import partial
from pathlib import Path

from training import OUTPUT
from training.data.commands import check_data
from training.data.paths import settings
from training.formal import load_profile
from training.pipeline import run_pipeline
from training.sampling.recipe import load_recipe, validate_recipe

from .compare import report

STUDY = tomllib.loads(Path(__file__).with_name("study.toml").read_text())
OUT = Path(os.environ.get("STUDY_OUTPUT", OUTPUT / "augment-02")).resolve()


def fields(values):
    """Recipe sections and profiles have scalar or array fields."""
    return "".join(f"{k} = {json.dumps(v, ensure_ascii=False)}\n" for k, v in values.items())


def recipe(arm):
    variant = STUDY["arms"][arm]
    template = STUDY["templates"][variant["template"]]
    base = load_recipe(template["preset"])
    sections = {k: v for k, v in base.items() if k not in ("path", "sha256")}
    for key in template.get("remove", []):
        del sections[key]
    for key in variant["add"]:
        sections[key] = STUDY["options"][key]
    sections["dataset"]["seed"] = STUDY["seed"]
    validate_recipe(sections)
    return "\n".join(f"[{k}]\n{fields(v)}" for k, v in sections.items())


def export(model, arm, directory):
    profile = {k: STUDY[k] for k in ("device", "epochs", "batch", "prefer_earlier")}
    profile.update(recognizer=model, recipe="recipe.toml", **STUDY["models"][model])
    files = {"recipe.toml": recipe(arm), "profile.toml": fields(profile)}
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        path = directory / name
        if path.exists() and path.read_text() != text:
            raise ValueError(f"Refusing to change saved configuration: {path}")
    for name, text in files.items():
        path = directory / name
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_text(text)
            tmp.replace(path)
    return directory / "profile.toml"


def dispatch(action, model, arm, output, directory=None):
    name = f"{model}-{arm}"
    path = export(model, arm, directory or output / "configs" / name)
    args, _ = load_profile(path, name, output)
    if action == "export":
        print(path)
        return
    run = output / name
    if action == "train":
        if not (run / "models").is_dir():
            run_pipeline(args, check_data(args), output=output, restart=run.exists())
        (run / "trained").touch()
    else:
        from training.evaluation.paired import evaluate

        evaluate(
            run,
            settings(),
            args.recognition_device,
            partitions=STUDY["partitions"],
            on_scored=partial(report, output, STUDY["arms"]),
        )
        (run / "evaluated").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list")
    commands.add_parser("report")
    for action in ("export", "train", "evaluate"):
        command = commands.add_parser(action)
        command.add_argument("model", choices=STUDY["models"])
        command.add_argument("arm", choices=STUDY["arms"])
        if action == "export":
            command.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "list":
        for arm in STUDY["arms"]:
            for model in STUDY["models"]:
                print(model, arm)
    elif args.action == "report":
        report(OUT, STUDY["arms"])
    else:
        dispatch(args.action, args.model, args.arm, OUT, getattr(args, "dest", None))


if __name__ == "__main__":
    main()
