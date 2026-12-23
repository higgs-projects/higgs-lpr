"""Manage independent macOS launchd jobs for local training queues and the dashboard."""

import argparse
import fcntl
import json
import os
import plistlib
import re
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "training/output"
STATE = OUTPUT / ".services"
AGENTS = Path.home() / "Library/LaunchAgents"
DOMAIN = f"gui/{os.getuid()}"
PREFIX = "dev.higgs.lpr."
PYTHON = PROJECT / ".venv/bin/python"


def name(value):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value):
        raise argparse.ArgumentTypeError("Expected a queue name or monitor")
    return value


def definition(key):
    log = str(STATE / f"{key}.log")
    return {
        "Label": PREFIX + key,
        "ProgramArguments": [str(PYTHON), "-Bu", "-m", "experiments.launch", "run", key],
        "WorkingDirectory": str(PROJECT),
        "EnvironmentVariables": {"PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"},
        "StandardOutPath": log,
        "StandardErrorPath": log,
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 90,
        "ProcessType": "Standard",
    }


def completed(folder):
    status = folder / "status.json"
    if status.is_file():
        return json.loads(status.read_bytes()).get("state") == "complete"
    log = folder / "queue.log"
    if not log.is_file():
        return False
    lines = log.read_text().strip().splitlines()
    if lines and lines[-1].startswith("exit=0 "):
        lines.pop()
    return bool(lines) and lines[-1] == "All image-level experiments finished"


def locked(folder):
    with (folder / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def listening():
    with socket.socket() as sock:
        sock.settimeout(2)
        return sock.connect_ex(("127.0.0.1", 8765)) == 0


def standby(busy):
    if busy():
        print("Existing process detected. Standing by.")
        while busy():
            time.sleep(30)


def run(key):
    print(datetime.now().astimezone().isoformat(), key, "starting", os.getpid(), flush=True)
    (STATE / f"{key}.pid").write_text(str(os.getpid()))
    if key == "monitor":
        threading.Thread(target=watch_cleanup, daemon=True).start()
        standby(listening)
        command = [str(PYTHON), "-Bu", "-m", "training.monitor", "--port", "8765"]
    else:
        folder = OUTPUT / key
        standby(lambda: locked(folder))
        if completed(folder):
            print(key, "already complete")
            return 0
        command = ["/bin/bash", str(folder / "start.sh")]
    # Stop a crash loop after three starts in 15 minutes. A normal finish never restarts.
    now = time.time()
    path = STATE / f"{key}.starts"
    starts = json.loads(path.read_bytes()) if path.exists() else []
    recent = [t for t in starts if now - 900 < t <= now]
    if len(recent) >= 3:
        print(key, "retry limit reached. Check the logs before starting again.")
        return 0
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([*recent, now]))
    tmp.replace(path)
    result = subprocess.run(command)
    print(datetime.now().astimezone().isoformat(), key, "exit", result.returncode)
    if result.returncode == 0:
        path.unlink(missing_ok=True)
    return int(result.returncode != 0)


def service_status(key, info):
    if info.returncode:
        return "not loaded"
    pid = re.search(r"^\tpid = (\d+)", info.stdout, re.MULTILINE)
    if pid:
        marker = STATE / f"{key}.pid"
        if not marker.exists() or marker.read_text().strip() != pid[1]:
            return f"initializing (pid {pid[1]}), check macOS Documents access if this persists"
        return f"supervisor ready (pid {pid[1]})"
    return " ".join(
        line.strip()
        for line in info.stdout.splitlines()
        if line.startswith(("\tstate =", "\tlast exit code =", "\truns ="))
    )


def agent_path(key):
    return AGENTS / f"{PREFIX}{key}.plist"


def installed(key):
    """Never replace or remove a login job from another checkout."""
    path = agent_path(key)
    if path.is_symlink() or (path.exists() and plistlib.loads(path.read_bytes()) != definition(key)):
        raise ValueError(f"Different LaunchAgent already exists: {path}")
    return path.is_file()


def cleanup_jobs(keys):
    if not isinstance(keys, list) or not keys or "monitor" in keys or len(set(keys)) != len(keys):
        raise ValueError("Specify only distinct training queues")
    return [name(key) for key in keys]


def schedule_cleanup(keys):
    keys = cleanup_jobs(keys)
    for key in ["monitor", *keys]:
        if not installed(key):
            raise ValueError(f"Missing login agent: {key}")
    plan = STATE / "cleanup.json"
    if plan.exists() and json.loads(plan.read_bytes()) != keys:
        raise ValueError(f"Another cleanup is pending: {plan}")
    tmp = plan.with_suffix(".tmp")
    tmp.write_text(json.dumps(keys) + "\n")
    tmp.replace(plan)
    print("Cleanup after all queues finish:", *keys)


def queue_exited(key):
    folder = OUTPUT / key
    if not completed(folder) or locked(folder):
        return False
    if not installed(key):
        return True  # A previous attempt may have removed only part of the group.
    info = job_info(key)
    if info.returncode:
        if "Could not find service" not in info.stderr:
            raise RuntimeError(info.stderr.strip())
        return True
    lines = info.stdout.splitlines()
    return (
        f"\tpath = {agent_path(key)}" in lines
        and not any(line.startswith("\tpid = ") for line in lines)
        and "\tlast exit code = 0" in lines
    )


def cleanup_finished(plan, pending=None):
    keys = cleanup_jobs(json.loads(plan.read_bytes()))
    if keys != pending:
        print("Cleanup pending:", *keys, flush=True)
    # Check the entire group first. A queue can still be writing its report or exiting.
    if not all(queue_exited(key) for key in keys):
        return keys
    for key in keys:
        if installed(key):
            manage("uninstall", key)
    plan.unlink()
    print(datetime.now().astimezone().isoformat(), "Removed completed queue agents:", *keys, flush=True)


def watch_cleanup():
    # Runs in the launchd supervisor, independent of browser requests.
    plan = STATE / "cleanup.json"
    pending = None
    while True:
        try:
            pending = cleanup_finished(plan, pending) if plan.is_file() else None
        except (
            OSError,
            ValueError,
            TypeError,
            argparse.ArgumentTypeError,
            RuntimeError,
            subprocess.SubprocessError,
            plistlib.InvalidFileException,
        ) as exc:
            print("Cleanup deferred:", exc, flush=True)
        time.sleep(60)


def job_info(key):
    return subprocess.run(["launchctl", "print", f"{DOMAIN}/{PREFIX}{key}"], capture_output=True, text=True)


def manage(action, key):
    label = f"{DOMAIN}/{PREFIX}{key}"
    info = job_info(key)
    active = info.returncode == 0
    agent = agent_path(key)
    if action == "status":
        if key == "monitor":
            worker = "port open" if listening() else "port closed"
        else:
            folder = OUTPUT / key
            if folder.is_dir() and locked(folder):
                worker = "queue locked"
            else:
                worker = "complete" if completed(folder) else "inactive"
        registration = "login agent" if agent.is_file() else "no login agent"
        print(key, worker, "|", service_status(key, info), "|", registration)
        return
    persistent = installed(key)
    if action in ("stop", "uninstall"):
        if active:
            subprocess.run(["launchctl", "bootout", label], check=True)
        if action == "uninstall" and persistent:
            agent.unlink()
        return
    if key != "monitor":
        folder = OUTPUT / key
        if not (folder / "start.sh").is_file() or folder.resolve() != folder:
            raise ValueError(f"Missing local queue script for {key}")
        if completed(folder):
            print(key, "already complete")
            return
    STATE.mkdir(parents=True, exist_ok=True)
    if action == "install" and not persistent:
        AGENTS.mkdir(parents=True, exist_ok=True)
        with agent.open("xb") as out:
            plistlib.dump(definition(key), out)
        persistent = True
    if active and re.search(r"^\s*pid = [0-9]+", info.stdout, re.MULTILINE):
        print(key, "already running")
        return
    (STATE / f"{key}.starts").unlink(missing_ok=True)
    if active:
        subprocess.run(["launchctl", "kickstart", label], check=True)
    else:
        if persistent:
            plist = agent
        else:
            plist = STATE / f"{PREFIX}{key}.plist"
            plist.write_bytes(plistlib.dumps(definition(key)))
        subprocess.run(["launchctl", "bootstrap", DOMAIN, str(plist)], check=True)
    print(key, "submitted")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action", choices=("install", "uninstall", "start", "stop", "status", "run", "cleanup-after")
    )
    cli.add_argument("jobs", type=name, nargs="+")
    args = cli.parse_args()
    if sys.platform != "darwin":
        cli.error("This command requires macOS")
    if args.action == "cleanup-after":
        schedule_cleanup(args.jobs)
        return
    if args.action == "run":
        if len(args.jobs) != 1:
            cli.error("launchd runs one job at a time")
        return run(args.jobs[0])
    for job in args.jobs:
        manage(args.action, job)


if __name__ == "__main__":
    sys.exit(main())
