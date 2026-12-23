"""Keep torch and the selected study code out of the queue until dispatch."""

import fcntl
import json
from datetime import datetime

from .snapshots import run_saved


def ready(previous):
    lock = previous / "queue.lock"
    state = previous / "status.json"
    if not lock.is_file() or not state.is_file():
        return False
    with lock.open() as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return json.loads(state.read_bytes()).get("state") == "complete"


def status(root, state, **fields):
    payload = dict(time=datetime.now().astimezone().isoformat(), state=state, **fields)
    text = json.dumps(payload, ensure_ascii=False)
    tmp = root / "status.tmp"
    tmp.write_text(text + "\n")
    tmp.replace(root / "status.json")
    print(text, flush=True)


def execute(root, previous, stage, status):
    if run_saved(root, previous, stage):
        return
    from . import study

    study.execute(root, previous, stage, status)
