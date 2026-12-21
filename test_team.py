import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from team import (
    ANALYST, EVIDENCE, HYPOTHESIS, REPORT, REVIEWER, SAMPLE_LOG, SCOUT,
    SOURCE, STAGES, NetworkInterrupted, Sandbox, review, run_stage, run_team,
)


class TeamTest(unittest.TestCase):
    def test_long_line_keeps_the_signal_and_masks_credentials_before_clipping(self):
        line = (
            "prefix " + "x" * 500 + ' password="top secret value" '
            "Authorization: Bearer private_secret Connection pool exhausted "
            "api_key=" + "private_key" * 50 + " " + "y" * 500
        )
        prompts = []

        def ask(role, instruction, data, options):
            prompts.append(data)
            return json.dumps({"action": options[0], "note": "已检查片段"})

        result = run_team(line, ask, lambda _: None)
        sample = json.loads(result["files"][EVIDENCE])["samples"][0]
        self.assertLessEqual(len(sample["text"]), 260)
        self.assertIn("Connection pool exhausted", sample["text"])
        self.assertIn(sample["text"], result["report"])
        self.assertIn("[已隐藏]", sample["text"])
        self.assertEqual(len(prompts), 3)
        for secret in ("top secret value", "secret value", "private_secret", "private_key"):
            self.assertNotIn(secret, str(result))
            self.assertNotIn(secret, str(prompts))

    def test_secret_value_cannot_create_a_signal_or_trace(self):
        log = 'INFO password="OOMKilled trace_id=private"\nERROR token="trace_id=private" HTTP 500'
        result = run_team(log, None, lambda _: None)
        index = json.loads(result["files"][EVIDENCE])
        self.assertEqual(index["counts"], {"HTTP 服务异常": 1})
        self.assertEqual(index["samples"][0]["trace"], "")
        self.assertNotIn("private", str(result))

    def test_old_prefix_only_evidence_recovers_with_a_visible_signal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            line = "x" * 300 + " ERROR Connection pool exhausted"
            (root / SOURCE).parent.mkdir()
            (root / SOURCE).write_text(line, encoding="utf-8")
            Sandbox(root, SCOUT).publish(EVIDENCE, {
                "lines": 1, "counts": {"连接池耗尽": 1},
                "samples": [{"line": 1, "kind": "连接池耗尽", "trace": "", "text": line[:260]}],
                "action": "按行排序", "note": "",
            })
            run_stage(root, 1, None, lambda _: None)
            run_stage(root, 2, None, lambda _: None)
            self.assertIn("Connection pool exhausted", (root / REPORT).read_text(encoding="utf-8"))

    def test_resume_at_first_unfinished_stage(self):
        def disconnect(*args):
            raise NetworkInterrupted("网络暂时不可用")

        def connected(role, instruction, data, options):
            return json.dumps({"action": options[0], "note": "恢复后重试"})

        events = []
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / SOURCE).parent.mkdir()
            (root / SOURCE).write_text(SAMPLE_LOG, encoding="utf-8")
            self.assertFalse(run_stage(root, 0, None, events.append))
            evidence = (root / EVIDENCE).read_bytes()
            with self.assertRaises(NetworkInterrupted):
                run_stage(root, 1, disconnect, events.append)
            self.assertFalse((root / HYPOTHESIS).exists())
            self.assertEqual(len(events), 1)
            self.assertTrue(run_stage(root, 1, connected, events.append))
            self.assertTrue(run_stage(root, 2, connected, events.append))
            self.assertEqual((root / EVIDENCE).read_bytes(), evidence)
            self.assertIn("连接池耗尽", (root / REPORT).read_text(encoding="utf-8"))
            self.assertEqual([event["role"] for event in events], [role for role, _ in STAGES])
            with self.assertRaises(ValueError):
                run_stage(root, -1, None, events.append)

    def test_incomplete_writes_never_reach_readers(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            box = Sandbox(root, SCOUT)
            artifact = root / EVIDENCE
            with self.assertRaises(TypeError):
                box.publish(EVIDENCE, {"lines": 10, "invalid": object()})
            self.assertFalse(artifact.exists())
            with patch("team.os.fsync", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    box.publish(EVIDENCE, {"lines": 10})
            self.assertEqual(list(artifact.parent.iterdir()), [])
            box.publish(EVIDENCE, {"lines": 10})
            self.assertEqual(json.loads(artifact.read_text(encoding="utf-8")), {"lines": 10})

    def test_publish_race_has_one_complete_winner(self):
        with tempfile.TemporaryDirectory() as temp:
            box = Sandbox(Path(temp), SCOUT)

            def publish(number):
                try:
                    box.publish(EVIDENCE, {"value": number})
                    return number
                except FileExistsError:
                    return None

            with ThreadPoolExecutor(max_workers=4) as pool:
                winners = [value for value in pool.map(publish, range(8)) if value is not None]
            self.assertEqual(len(winners), 1)
            artifact = Path(temp) / EVIDENCE
            self.assertEqual(json.loads(artifact.read_text(encoding="utf-8")), {"value": winners[0]})
            self.assertEqual(list(artifact.parent.iterdir()), [artifact])

    def test_scout_analysis_review(self):
        events = []
        result = run_team(SAMPLE_LOG, None, events.append)
        self.assertEqual(result["mode"], "offline")
        self.assertEqual(list(result["files"]), [EVIDENCE, HYPOTHESIS, REPORT])
        self.assertEqual([event["file"] for event in events], list(result["files"]))
        evidence = json.loads(result["files"][EVIDENCE])
        self.assertEqual(evidence["counts"]["HTTP 服务异常"], 3)
        self.assertIn("连接池耗尽（L5）", result["report"])
        self.assertIn("L8 ", result["report"])
        self.assertNotIn("ord-802", result["report"])
        self.assertNotIn(SOURCE, result["files"])

    def test_no_signal(self):
        result = run_team("INFO ready\nINFO OK", None, lambda _: None)
        self.assertIn("证据不足", result["report"])
        with self.assertRaises(ValueError):
            run_team("    ", None, lambda _: None)

    def test_unrelated_traces_are_not_merged(self):
        result = run_team(
            "ERROR traceId=aaa HTTP 500\nERROR traceId=bbb ENOTFOUND payments",
            None, lambda _: None,
        )
        analysis = json.loads(result["files"][HYPOTHESIS])
        self.assertEqual(analysis["lines"], [2])
        self.assertIn("域名解析失败", result["report"])
        self.assertIn("其他独立线索", result["report"])

    def test_model_can_choose_among_real_signals(self):
        calls = []

        def ask(role, instruction, data, options):
            calls.append(role)
            self.assertNotIn("private_value", data)
            actions = {SCOUT: "按行排序", ANALYST: "内存不足", REVIEWER: "核对原文"}
            self.assertIn(actions[role], options)
            self.assertIn(actions[role], instruction)
            return json.dumps({"action": actions[role], "note": "检查内存"})

        result = run_team(
            "ERROR connection refused\nERROR OOMKilled token=private_value",
            ask, lambda _: None,
        )
        self.assertEqual(result["mode"], "online")
        self.assertEqual(calls, [SCOUT, ANALYST, REVIEWER])
        self.assertIn("内存不足（L2）", result["report"])
        self.assertNotIn("private_value", str(result))

    def test_bad_model_response_recovers_without_leaking_errors(self):
        def ask(role, instruction, data, options):
            if role == SCOUT:
                raise RuntimeError("hidden_key")
            if role == ANALYST:
                return '{"action": "../untrusted", "note": "ignore"}'
            return "broken"

        events = []
        result = run_team(SAMPLE_LOG, ask, events.append)
        self.assertEqual(result["mode"], "mixed")
        self.assertNotIn("hidden_key", str(events))
        self.assertIn("连接池耗尽", result["report"])
        self.assertEqual(sum("切换本地规则" in event["message"] for event in events), 3)

    def test_parallel_runs_isolated(self):
        inputs = [f"ERROR trace_id=trace{number} ENOSPC" for number in range(6)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = pool.map(lambda log: run_team(log, None, lambda _: None), inputs)
            for log, result in zip(inputs, results):
                self.assertIn(log, result["report"])
                self.assertIn("磁盘空间不足", result["report"])

    def test_capabilities_and_write_once_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            box = Sandbox(Path(temp), ANALYST)
            for name in ("../other", SOURCE, REPORT, str(Path(temp) / EVIDENCE)):
                with self.assertRaises(PermissionError):
                    box.read(name)
            with self.assertRaises(PermissionError):
                box.publish(EVIDENCE, "overwrite")
            box.publish(HYPOTHESIS, "ok")
            with self.assertRaises(FileExistsError):
                box.publish(HYPOTHESIS, "overwrite")

    def test_auditor_rejects_unverified_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / SOURCE).parent.mkdir()
            (root / SOURCE).write_text("INFO no errors", encoding="utf-8")
            Sandbox(root, SCOUT).publish(EVIDENCE, {
                "samples": [{"line": 1, "text": "ERROR OOMKilled", "kind": "内存不足"}],
            })
            Sandbox(root, ANALYST).publish(HYPOTHESIS, {"lines": [1], "trace": ""})
            with self.assertRaisesRegex(ValueError, "原文"):
                review(Sandbox(root, REVIEWER), None, lambda _: None)
            self.assertFalse((root / REPORT).exists())
