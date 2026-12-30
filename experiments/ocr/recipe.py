"""Compose OCR experiment arms and export standalone training recipes."""

import argparse
import json
import tomllib
from pathlib import Path

from training.sampling.recipe import compose, load_recipe, resolve_delta, standalone

FOLDER = Path(__file__).resolve().parent / "recipes"


def resolve(name, folder=FOLDER):
    return resolve_delta(name, folder)


def paired_recipes(base, arms):
    """All arms use the baseline pool and budget. Only the order and training pixels may differ."""
    if base["sampling"]["strategy"] != "province_balanced" or "synthetic" in base or "hard_examples" in base:
        raise ValueError("Paired studies require a real, province-balanced base recipe")
    if "max_province_share" not in base["sampling"]:
        raise ValueError("Paired studies require a base recipe with a province cap")
    if {"scene", "special", "deformation", "jitter", "blur", "lighting"} & base.keys():
        raise ValueError("Paired studies require an unmodified base recipe")
    recipes = {}
    for arm, name in arms.items():
        recipe = resolve(name)
        if "jitter" in recipe:
            raise ValueError("Crop jitter belongs to the SpatialAttention province study")
        recipes[arm] = compose(base, recipe)
    return recipes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm", choices=list("ABCDEF"), help="choose a study arm")
    group.add_argument("--delta", help="apply a named change such as crop_jitter")
    parser.add_argument("--plan", type=Path, help="export the exact resolved arm from a saved plan.json")
    parser.add_argument("--output", type=Path, help="write a new TOML file instead of printing")
    opts = parser.parse_args()
    if opts.plan and not opts.arm:
        parser.error("--plan requires --arm")
    try:
        if opts.plan:
            plan = json.loads(opts.plan.read_bytes())
            recipes = plan.get("recipes") if isinstance(plan, dict) else None
            if not isinstance(recipes, dict) or not isinstance(recipes.get(opts.arm), dict):
                parser.error(f"No resolved recipes.{opts.arm} in {opts.plan}")
            policy = recipes[opts.arm]
        else:
            study = tomllib.loads(FOLDER.with_name("study.toml").read_text())
            base = load_recipe(study["training"]["recipe"])
            if opts.delta:
                policy = compose(base, resolve(opts.delta))
            else:
                if opts.arm not in study["arms"]:
                    parser.error("A has no training recipe in the default study. Use --plan for a trained A.")
                policy = paired_recipes(base, {opts.arm: study["arms"][opts.arm]})[opts.arm]
        content = standalone(policy)
        if opts.output:
            if opts.output.suffix != ".toml":
                parser.error("--output requires a .toml file")
            with opts.output.open("x", encoding="utf-8") as stream:
                stream.write(content)
        else:
            print(content, end="")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"Cannot export recipe: {error}")


if __name__ == "__main__":
    main()
