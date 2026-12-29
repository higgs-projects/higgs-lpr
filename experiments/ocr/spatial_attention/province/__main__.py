"""Run a matched province study only after the image-level queue has finished."""

import argparse
import fcntl
import time
from pathlib import Path

from training import OUTPUT

from .queue import execute, ready, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "queue", "report"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--reference", default="baselines/reference-comparison-mixed-01/clearlpr")
    opts = parser.parse_args()
    root, previous = OUTPUT / opts.run, OUTPUT / opts.after
    if (
        any(Path(n).name != n or n in ("", "..") for n in (opts.run, opts.after))
        or root == previous
        or not (previous / "run.json").is_file()
    ):
        parser.error("Provide a separate study name and an existing image-level study")
    root.mkdir(exist_ok=True)
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if opts.stage == "report":
            from training.artifacts import read

            from .report import render

            render(root, read(root / "run.json")["study"]["control"])
            return
        try:
            if opts.stage == "queue":
                status(root, "waiting", after=previous.name)
                while not ready(previous):
                    time.sleep(60)
            execute(root, previous, OUTPUT / opts.reference, opts.stage, status)
        except Exception as exc:
            status(root, "failed", reason=str(exc))
            raise


if __name__ == "__main__":
    main()
