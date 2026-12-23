"""One MPS trainer and at most one CPU evaluator, restartable after an interruption."""

import fcntl
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from .ablation import ARMS
from .report import render


def execute(run, module, *args):
    with (run.parent / f"{run.name}.log").open("a") as log:
        command = [sys.executable, "-Bu", "-m", module, *args]
        print(datetime.now().isoformat(), *command, file=log, flush=True)
        try:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError:
            print("stopped on error", file=log)
            raise


def evaluate(run, root, reference, svtr):
    for source in ("clpd", "crpd", "ccpd2020", "cblprd", "ccpd2019"):
        if not (run / "benchmarks" / f"{source}.province.json").exists():
            execute(
                run,
                "training.benchmark",
                source,
                "--models",
                str(run / "models"),
                "--by-province",
                "--workers",
                "2",
                "--output",
                str(run / "benchmarks"),
            )
        render(root, reference, svtr)
    if not (run / "test.json").exists():
        execute(run, "training", "evaluate", "--run", run.name)
    render(root, reference, svtr)
    with (run.parent / f"{run.name}.log").open("a") as log:
        print(datetime.now().isoformat(), "finished", file=log)


def run_queue(root, reference, svtr):
    with (root / "queue.lock").open("a") as lock, ThreadPoolExecutor(max_workers=1) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        render(root, reference, svtr)
        pending = []
        for arm in ARMS:
            run = root.with_name(f"{root.name}-{arm}")
            print(datetime.now().isoformat(), run.name, flush=True)
            execute(run, __package__, arm, "--run", root.name)
            pending.append(pool.submit(evaluate, run, root, reference, svtr))
        for job in pending:
            job.result()
        print("All SpatialAttention runs finished", flush=True)
