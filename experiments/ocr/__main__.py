"""Wait without importing torch, then run one resumable MPS study."""

import argparse
import fcntl
import time
from pathlib import Path

from training import OUTPUT

from .queue import execute, ready, status


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("plan", "queue", "report"))
    cli.add_argument("--run", default="ocr-05")
    cli.add_argument("--after", default="spatial-04")
    opt = cli.parse_args()
    if any(Path(n).name != n or n in ("", "..") for n in (opt.run, opt.after)) or opt.run == opt.after:
        cli.error("Provide two distinct experiment names")
    root, previous = OUTPUT / opt.run, OUTPUT / opt.after
    if not (previous / "plan.json").is_file():
        cli.error("Missing SpatialAttention plan")
    root.mkdir(exist_ok=True)
    with (root / "queue.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if opt.stage == "report":
            from .report import render

            render(root)
            return
        try:
            if opt.stage == "queue":
                status(root, "waiting", after=previous.name)
                while not ready(previous):
                    time.sleep(60)
            execute(root, previous, opt.stage, status)
        except Exception as exc:
            status(root, "failed", reason=str(exc))
            raise


if __name__ == "__main__":
    main()
