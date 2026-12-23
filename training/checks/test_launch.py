"""Local launchd queue supervision, without starting real services or training."""

import argparse
import contextlib
import fcntl
import io
import json
import plistlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments import launch


class LaunchTests(unittest.TestCase):
    def setUp(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.folder = out / "experiment"
        self.folder.mkdir()
        self.state = out / ".services"
        self.state.mkdir()
        self.enterContext(patch.multiple(launch, OUTPUT=out, STATE=self.state, AGENTS=out / "LaunchAgents"))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_jobs_are_independent_and_exit_success_stops_relaunch(self):
        monitor = launch.definition("monitor")
        job = launch.definition("experiment")
        self.assertNotEqual(job["Label"], monitor["Label"])
        self.assertEqual(plistlib.loads(plistlib.dumps(job)), job)
        self.assertEqual(job["KeepAlive"], {"SuccessfulExit": False})
        self.assertEqual(job["ProgramArguments"][-1], "experiment")
        with self.assertRaises(argparse.ArgumentTypeError):
            launch.name("../other")

    def test_running_launchd_job_is_not_ready_until_it_has_project_access(self):
        info = SimpleNamespace(returncode=0, stdout="\tstate = running\n\tpid = 1337\n")
        marker = self.state / "monitor.pid"
        marker.write_text("9876")
        self.assertIn("initializing", launch.service_status("monitor", info))
        marker.write_text("1337")
        self.assertIn("supervisor ready", launch.service_status("monitor", info))

    def test_login_agent_installs_once_and_can_be_removed_while_unloaded(self):
        agent = launch.agent_path("monitor")
        with patch.object(launch.subprocess, "run") as command:
            command.return_value = SimpleNamespace(returncode=1, stdout="")
            launch.manage("install", "monitor")
            command.assert_called_with(["launchctl", "bootstrap", launch.DOMAIN, str(agent)], check=True)
            self.assertEqual(plistlib.loads(agent.read_bytes()), launch.definition("monitor"))
            command.return_value = SimpleNamespace(returncode=0, stdout="\tpid = 42\n")
            command.reset_mock()
            launch.manage("install", "monitor")
            self.assertEqual(command.call_count, 1)
            launch.manage("stop", "monitor")
            self.assertTrue(agent.is_file())
            command.return_value = SimpleNamespace(returncode=1, stdout="")
            launch.manage("start", "monitor")
            command.assert_called_with(["launchctl", "bootstrap", launch.DOMAIN, str(agent)], check=True)
            launch.manage("uninstall", "monitor")
            self.assertFalse(agent.exists())

    def test_login_agent_from_another_project_is_preserved(self):
        launch.AGENTS.mkdir()
        agent = launch.agent_path("monitor")
        data = plistlib.dumps({"Label": "other"})
        agent.write_bytes(data)
        with patch.object(launch.subprocess, "run") as command:
            command.return_value = SimpleNamespace(returncode=1, stdout="")
            for action in ("install", "start", "uninstall"):
                with self.assertRaisesRegex(ValueError, "Different LaunchAgent"):
                    launch.manage(action, "monitor")
                self.assertEqual(agent.read_bytes(), data)

    def test_lock_and_completion_prevent_retraining(self):
        with (self.folder / "queue.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self.assertTrue(launch.locked(self.folder))
        self.assertFalse(launch.locked(self.folder))
        log = self.folder / "queue.log"
        log.write_text("All image-level experiments finished\nexit=0 Wed\n")
        with patch.object(launch.subprocess, "run") as child:
            self.assertEqual(launch.run("experiment"), 0)
            child.assert_not_called()
        log.write_text("Training\nexit=1 Wed\n")
        self.assertFalse(launch.completed(self.folder))
        (self.folder / "status.json").write_text('{"state": "complete"}')
        self.assertTrue(launch.completed(self.folder))

    def test_crash_loop_is_bounded_and_success_resets_counter(self):
        with patch.object(launch.subprocess, "run") as child:
            child.return_value.returncode = 1
            for _ in range(3):
                self.assertEqual(launch.run("experiment"), 1)
            self.assertEqual(launch.run("experiment"), 0)
            self.assertEqual(child.call_count, 3)
            counter = self.state / "experiment.starts"
            counter.write_text(json.dumps([0, 1, 2]))
            child.return_value.returncode = 0
            self.assertEqual(launch.run("experiment"), 0)
            self.assertEqual(child.call_count, 4)
            self.assertFalse(counter.exists())

    def prepare_cleanup(self):
        launch.AGENTS.mkdir()
        for key in ("monitor", "experiment", "next"):
            launch.agent_path(key).write_bytes(plistlib.dumps(launch.definition(key)))
        (self.folder / "queue.log").write_text("All image-level experiments finished\nexit=0 Wed\n")
        (launch.OUTPUT / "next").mkdir()
        launch.schedule_cleanup(["experiment", "next"])
        return self.state / "cleanup.json"

    def test_cleanup_waits_for_every_evaluation_and_process_exit(self):
        plan = self.prepare_cleanup()
        status = launch.OUTPUT / "next/status.json"
        status.write_text('{"state":"complete"}')
        with patch.object(launch, "job_info") as info, patch.object(launch.subprocess, "run") as call:
            info.return_value = SimpleNamespace(returncode=1, stderr="Could not find service")
            for state in ("waiting", "evaluating", "failed"):
                status.write_text(json.dumps({"state": state}))
                launch.cleanup_finished(plan)
            status.write_text('{"state":"complete"}')
            with (launch.OUTPUT / "next/queue.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                launch.cleanup_finished(plan)
            path = launch.agent_path("experiment")
            for detail in ("\tpid = 42\n\tlast exit code = 0", "\tlast exit code = 1"):
                info.return_value = SimpleNamespace(returncode=0, stdout=f"\tpath = {path}\n{detail}\n")
                launch.cleanup_finished(plan)
            call.assert_not_called()
            self.assertTrue(path.exists())
            self.assertTrue(plan.exists())

    def test_cleanup_boots_out_only_the_completed_group_and_keeps_monitor(self):
        plan = self.prepare_cleanup()
        (launch.OUTPUT / "next/status.json").write_text('{"state":"complete"}')

        def exited(key):
            return SimpleNamespace(
                returncode=0, stdout=f"\tpath = {launch.agent_path(key)}\n\tlast exit code = 0\n"
            )

        with (
            patch.object(launch, "job_info", side_effect=exited),
            patch.object(launch.subprocess, "run") as call,
        ):
            launch.cleanup_finished(plan)
            self.assertEqual(
                [c.args[0] for c in call.call_args_list],
                [
                    ["launchctl", "bootout", f"{launch.DOMAIN}/{launch.PREFIX}{key}"]
                    for key in ("experiment", "next")
                ],
            )
        self.assertFalse(plan.exists())
        self.assertEqual(list(launch.AGENTS.iterdir()), [launch.agent_path("monitor")])
        self.assertTrue((self.folder / "queue.log").is_file())

    def test_cleanup_rejects_monitor_and_retries_partial_removal(self):
        plan = self.prepare_cleanup()
        with self.assertRaises(ValueError):
            launch.schedule_cleanup(["monitor"])
        (launch.OUTPUT / "next/status.json").write_text('{"state":"complete"}')
        launch.agent_path("experiment").unlink()
        with patch.object(
            launch, "job_info", return_value=SimpleNamespace(returncode=1, stderr="Could not find service")
        ):
            launch.cleanup_finished(plan)
        self.assertFalse(plan.exists())
        self.assertTrue(launch.installed("monitor"))
        self.assertFalse(launch.installed("next"))

    def test_standby_only_takes_over_when_the_dashboard_is_gone(self):
        with (
            patch.object(launch.threading, "Thread") as watcher,
            patch.object(launch, "listening", side_effect=[True, True, False]),
            patch.object(launch.time, "sleep") as delay,
            patch.object(launch.subprocess, "run") as child,
        ):
            child.return_value.returncode = 0
            self.assertEqual(launch.run("monitor"), 0)
            watcher.return_value.start.assert_called_once()
            delay.assert_called_once()
            child.assert_called_once()
            self.assertIn("training.monitor", child.call_args.args[0])
