"""Keep torch and the selected study code out of the queue until dispatch."""

import fcntl
import json
from datetime import datetime

from ...snapshots import run_saved

FINISHED = "All image-level experiments finished"


def ready(previous):
    """The predecessor holds its lock through the final evaluation and report."""
    lock, log = previous / "queue.lock", previous / "queue.log"
    if not lock.is_file() or not log.is_file():
        return False
    with lock.open() as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        lines = log.read_text().strip().splitlines()
        if lines and lines[-1].startswith("exit=0 "):
            lines.pop()
        return bool(lines) and lines[-1] == FINISHED


def status(root, state, **details):
    row = dict(state=state, time=datetime.now().astimezone().isoformat(), **details)
    text = json.dumps(row, ensure_ascii=False)
    tmp = root / "status.tmp"
    tmp.write_text(text + "\n")
    tmp.replace(root / "status.json")
    print(text, flush=True)


def execute(root, cache, reference, stage, status):
    if run_saved(root, cache, stage, reference=reference):
        return
    from . import study

    study.execute(root, cache, reference, stage, status)
