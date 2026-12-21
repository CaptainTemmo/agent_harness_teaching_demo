"""Recovery tests use isolated directories, real worker processes and local HTTP doubles."""

import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import URLError

import jobs
import models
import team


KEY = "local-test-credential.only-for-recovery-tests"

CRASHING_WORKER = """
import os
from pathlib import Path
import sys
import threading
from unittest.mock import patch

import jobs
import team

folder, point = sys.argv[1:]
original_emit = jobs.Job.emit
original_stage = team.run_stage

def interrupt_emit(job, event):
    if event.get("file") == team.HYPOTHESIS:
        if point == "after_publish":
            os._exit(77)
        original_emit(job, event)
        os._exit(77)
    original_emit(job, event)

def interrupt_stage(root, index, ask, emit):
    if point == "before_publish" and index == 1:
        os._exit(77)
    return original_stage(root, index, ask, emit)

with patch.object(jobs.Job, "emit", interrupt_emit), patch.object(team, "run_stage", interrupt_stage):
    jobs.JobStore(Path(folder), pace=0).create({"log": team.SAMPLE_LOG})
    threading.Event().wait(10)
    sys.exit(1)
"""


def response(action):
    payload = json.dumps({"action": action, "note": "验证脱敏 " + KEY})
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": payload}}]}).encode())


class JobRecoveryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def wait_for(self, store, ident, status):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            state = store.command({"id": ident, "action": "status"})
            if state["status"] == status:
                return state
            if state["status"] in {"failed", "completed"}:
                break
            time.sleep(0.015)
        self.fail(f"Expected {status}, got {state['status']}: {state['events'][-3:]}")

    def assert_complete(self, result):
        self.assertEqual(result["stage"], len(team.STAGES))
        self.assertEqual(list(result["files"]), jobs.ARTIFACTS)
        self.assertIn("连接池耗尽", result["files"][team.REPORT])
        handoffs = [event["file"] for event in result["events"] if "file" in event]
        self.assertEqual(handoffs, jobs.ARTIFACTS)

    def assert_key_absent(self):
        for path in self.root.rglob("*"):
            if path.is_file():
                self.assertNotIn(KEY.encode(), path.read_bytes(), path.name)

    def test_atomic_publish_survives_transient_windows_file_lock(self):
        path = self.root / "state.json"
        jobs.durable_write(path, "old")
        replace = jobs.os.replace
        calls = []

        def busy_once(pending, destination):
            calls.append(destination)
            self.assertEqual(destination.read_bytes(), b"old")
            if len(calls) == 1:
                busy = PermissionError("in use")
                busy.winerror = 5
                raise busy
            replace(pending, destination)

        with patch("jobs.os.replace", side_effect=busy_once):
            jobs.durable_write(path, "new")
        self.assertEqual(calls, [path, path])
        self.assertEqual(path.read_bytes(), b"new")

    def test_atomic_publish_propagates_persistent_and_unrelated_errors(self):
        path = self.root / "state.json"
        jobs.durable_write(path, "old")
        for code, attempts in ((32, 6), (123, 1)):
            error = PermissionError("denied")
            error.winerror = code
            with patch("jobs.os.replace", side_effect=error) as replace, patch("file_ops.time.sleep"):
                with self.assertRaises(PermissionError):
                    jobs.durable_write(path, "new")
                self.assertEqual(replace.call_count, attempts)
                self.assertEqual(path.read_bytes(), b"old")

    def test_unexpected_exit_and_restart(self):
        for point in ("before_publish", "after_publish", "after_event"):
            with self.subTest(point=point):
                folder = self.root / point
                child = subprocess.run(
                    [sys.executable, "-X", "utf8", "-c", CRASHING_WORKER, str(folder), point],
                    cwd=Path(__file__).parent, capture_output=True, timeout=20,
                )
                self.assertEqual(child.returncode, 77, child.stderr.decode(errors="replace"))
                state_file, = folder.glob("*/state.json")
                saved = json.loads(state_file.read_text(encoding="utf-8"))
                self.assertEqual(saved["stage"], 1)
                self.assertEqual(saved["status"], "running")
                committed = jobs.committed(state_file.parent)
                expected = [team.EVIDENCE] if point == "before_publish" else [team.EVIDENCE, team.HYPOTHESIS]
                self.assertEqual(committed, expected)
                with patch("team.run_stage", wraps=team.run_stage) as stage:
                    restarted = jobs.JobStore(folder, pace=0)
                    result = self.wait_for(restarted, saved["id"], "completed")
                    self.assertEqual([call.args[1] for call in stage.call_args_list],
                                     list(range(len(expected), len(team.STAGES))))
                self.assert_complete(result)
                self.assertFalse((state_file.parent / team.SOURCE).exists())

    def test_restart_quarantines_corrupt_handoff_and_derived_files(self):
        for scenario in ("truncated", "bad_schema", "edited", "missing"):
            with self.subTest(scenario=scenario):
                root = self.root / scenario
                store = jobs.JobStore(root, pace=0)
                ident = store.create({"log": team.SAMPLE_LOG})["id"]
                self.wait_for(store, ident, "completed")
                folder = root / ident
                jobs.durable_write(folder / team.SOURCE, team.SAMPLE_LOG)
                state = store.jobs[ident].state
                state.update(status="paused", stage=2)
                evidence = folder / team.EVIDENCE
                if scenario == "truncated":
                    evidence.write_bytes(b'{"samples":')
                elif scenario == "bad_schema":
                    state.pop("digests")  # Legacy checkpoint with no checksum.
                    evidence.write_bytes(b'{"broken":true}')
                elif scenario == "edited":
                    data = json.loads(evidence.read_text(encoding="utf-8"))
                    data["note"] = "changed"
                    jobs.durable_write(evidence, json.dumps(data))
                else:
                    evidence.unlink()
                store.jobs[ident].save()
                restarted = jobs.JobStore(root, pace=0)
                paused = self.wait_for(restarted, ident, "paused")
                self.assertEqual(paused["stage"], 0)
                self.assertFalse(paused["files"])
                self.assertTrue(list(folder.glob(".quarantine-*/hypothesis.json")))
                restarted.command({"id": ident, "action": "resume"})
                self.assert_complete(self.wait_for(restarted, ident, "completed"))

    def test_corrupt_completed_report_without_input_stays_visible(self):
        store = jobs.JobStore(self.root, pace=0)
        ident = store.create({"log": team.SAMPLE_LOG})["id"]
        self.wait_for(store, ident, "completed")
        (self.root / ident / team.REPORT).write_bytes(b"")
        restarted = jobs.JobStore(self.root, pace=0)
        self.assertEqual(restarted.list()[0]["status"], "unrecoverable")
        result = self.wait_for(restarted, ident, "unrecoverable")
        self.assertEqual(list(result["files"]), jobs.ARTIFACTS[:2])
        with self.assertRaises(ValueError):
            restarted.command({"id": ident, "action": "resume"})
        self.assertTrue(restarted.command({"id": ident, "action": "delete"})["deleted"])

    def test_resume_rejects_changed_input(self):
        store = jobs.JobStore(self.root, pace=1)
        ident = store.create({"log": team.SAMPLE_LOG})["id"]
        store.command({"id": ident, "action": "pause"})
        self.wait_for(store, ident, "paused")
        jobs.durable_write(self.root / ident / team.SOURCE, "ERROR unrelated request")
        result = store.command({"id": ident, "action": "resume"})
        self.assertEqual(result["status"], "unrecoverable")

    def test_pause_in_flight_and_concurrent_resumes(self):
        started = threading.Event()
        release = threading.Event()
        original_stage = team.run_stage

        def hold_first_stage(root, index, ask, emit):
            if index == 0:
                started.set()
                if not release.wait(10):
                    raise TimeoutError()
            return original_stage(root, index, ask, emit)

        with patch("team.run_stage", side_effect=hold_first_stage) as stage:
            store = jobs.JobStore(self.root, pace=0)
            ident = store.create({"log": team.SAMPLE_LOG})["id"]
            try:
                self.assertTrue(started.wait(5))
                for _ in range(2):
                    state = store.command({"id": ident, "action": "pause"})
                    self.assertEqual(state["status"], "pausing")
            finally:
                release.set()
            paused = self.wait_for(store, ident, "paused")
            self.assertEqual(paused["stage"], 1)
            self.assertEqual(list(paused["files"]), [team.EVIDENCE])
            restarted = jobs.JobStore(self.root, pace=0)
            self.assertEqual(restarted.list()[0]["status"], "paused")
            command = {"id": ident, "action": "resume"}
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(restarted.command, [command] * 8))
            result = self.wait_for(restarted, ident, "completed")
            self.assert_complete(result)
            self.assertEqual(restarted.command(command)["status"], "completed")
            self.assertEqual([call.args[1] for call in stage.call_args_list], [0, 1, 2])

    @patch("models.urllib.request.build_opener")
    def test_all_models_disconnected_then_automatic_retry(self, opener):
        transport = opener.return_value.open
        transport.side_effect = [
            response("关联请求"),
            *(URLError(KEY) for _ in models.MODELS),
            response("连接池耗尽"), response("核对链路"),
        ]
        store = jobs.JobStore(self.root, pace=0)
        ident = store.create({"log": team.SAMPLE_LOG, "key": KEY})["id"]
        waiting = self.wait_for(store, ident, "waiting_network")
        self.assertEqual(waiting["stage"], 1)
        self.assertEqual(list(waiting["files"]), [team.EVIDENCE])
        self.assertIsNotNone(waiting["retry_at"])
        self.assertFalse((self.root / ident / team.HYPOTHESIS).exists())
        self.assert_key_absent()
        result = self.wait_for(store, ident, "completed")
        self.assert_complete(result)
        self.assertEqual(result["mode"], "online")
        self.assertIsNone(result["retry_at"])
        requests = [call.args[0] for call in transport.call_args_list]
        self.assertEqual([json.loads(request.data)["model"] for request in requests],
                         [models.MODELS[0], *models.MODELS, models.MODELS[0], models.MODELS[0]])
        for request in requests:
            self.assertEqual(request.get_header("Authorization"), "Bearer " + KEY)
            self.assertNotIn(KEY.encode(), request.data)
        self.assertNotIn(KEY, str(result))
        self.assert_key_absent()

    @patch("models.urllib.request.build_opener")
    def test_restart_requires_new_key_before_retry(self, opener):
        transport = opener.return_value.open
        transport.side_effect = URLError(KEY)
        store = jobs.JobStore(self.root, pace=0)
        ident = store.create({"log": team.SAMPLE_LOG, "key": KEY})["id"]
        self.wait_for(store, ident, "waiting_network")
        state_path = self.root / ident / "state.json"
        waiting = state_path.read_bytes()
        store.command({"id": ident, "action": "pause"})
        self.wait_for(store, ident, "paused")
        state_path.write_bytes(waiting)
        restarted = jobs.JobStore(self.root, pace=0)
        self.assertEqual(restarted.list()[0]["status"], "needs_key")
        with self.assertRaises(ValueError):
            restarted.command({"id": ident, "action": "resume"})
        self.assertEqual(transport.call_count, len(models.MODELS))
        self.assert_key_absent()
        transport.side_effect = [response("关联请求"), response("连接池耗尽"), response("核对链路")]
        restarted.command({"id": ident, "action": "resume", "key": KEY})
        self.assert_complete(self.wait_for(restarted, ident, "completed"))
        self.assert_key_absent()
