"""Human review invariants for both engines. All databases are temporary."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import workflow_lab as lab
import observability_lab
from team import SAMPLE_LOG


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.now = 1767225600
        self.store = lab.WorkflowStore(self.root, clock=lambda: self.now)

    def start(self, user="demo", trace="ord-801", **options):
        return self.store.command(dict(action="start", user=user, trace=trace, log=SAMPLE_LOG, **options))

    def approve(self, task, user="demo", approve=True):
        return self.store.command(dict(action="resume", id=task["id"], user=user, approve=approve))

    def test_supervisor_checks_evidence_before_history(self):
        self.assertEqual(lab.supervisor_demo("ord-801", 0, "none")["route"], "first")
        self.assertEqual(lab.supervisor_demo("ord-801", 2, "none")["route"], "repeat")
        for trace, fault, status in [("other", "none", "insufficient"), ("ord-801", "timeline", "degraded")]:
            task = self.start(trace=trace, fault=fault)
            self.assertEqual(task["status"], status)
            self.assertEqual(task["pending"], [])
            self.assertEqual(task["memories"], [])
            with self.assertRaises(ValueError):
                self.approve(task)

    def test_real_history_changes_route_but_does_not_bypass_approval(self):
        first = self.start()
        self.assertIn("首次信号核验", first["steps"])
        self.assertEqual(first["profile"]["total"], 0)
        self.assertEqual(first["pending"][0]["id"], first["id"])
        self.approve(first)
        second = self.start()
        self.assertIn("同类历史对照", second["steps"])
        self.assertEqual(second["status"], "pending")
        self.assertEqual(second["prior"], 1)
        self.assertEqual(second["profile"]["top"], "连接池耗尽")
        self.assertIn("首次信号核验", self.start(trace="ord-802")["steps"])
        self.assertIn("首次信号核验", self.start(user="乙")["steps"])

    def test_restart_resume_no_new_expert_call_or_duplicate(self):
        first = self.start()
        self.store = lab.WorkflowStore(self.root, clock=lambda: self.now)
        with patch.object(lab.a2a_lab, "parallel_investigation", side_effect=AssertionError):
            existing = self.store.command(dict(action="status", id=first["id"]))
            self.assertEqual(first, existing)
            result = self.approve(first)
            self.assertEqual(result["status"], "approved")
            self.assertEqual(result["evidence"], [])
            self.assertEqual(result["pending"], [])
            self.assertEqual(result["profile"]["total"], 1)
            self.assertEqual(result, self.approve(first))
            with self.assertRaisesRegex(ValueError, "相反"):
                self.approve(first, approve=False)

    def test_reject_clears_pending_content(self):
        first = self.store.command({"action": "start", "log": "ERROR trace_id=abc token=private-example",
                                    "trace": "abc"})
        self.assertNotIn("private-example", str(first))
        with closing(sqlite3.connect(self.store.path)) as db:
            state, checkpoint = db.execute("SELECT state, checkpoint FROM reviews").fetchone()
            self.assertNotIn("private-example", state)
            self.assertNotIn(b"private-example", checkpoint or b"")
        rejected = self.approve(first, approve=False)
        self.assertEqual(rejected["status"], "rejected")
        self.assertEqual(rejected["memories"], [])
        self.assertEqual(rejected["evidence"], [])
        with closing(sqlite3.connect(self.store.path)) as db:
            summary, state, checkpoint = db.execute("SELECT summary, state, checkpoint FROM reviews").fetchone()
            self.assertEqual(summary, "")
            self.assertNotIn("token=", state)
            self.assertIsNone(checkpoint)

    def test_user_partition_on_read_write_and_delete(self):
        first = self.start(user="甲")
        for action in ["status", "forget", "resume"]:
            with self.assertRaisesRegex(ValueError, "找不到"):
                self.store.command(dict(user="乙", id=first["id"], action=action, approve=True))
        self.approve(first, user="甲")
        second = self.start(user="乙", trace="ord-802")
        self.approve(second, user="乙")
        self.store.command(dict(action="clear", user="甲"))
        self.assertEqual(self.store.command(dict(action="memory", user="甲"))["memories"], [])
        other = self.store.command(dict(action="memory", user="乙"))
        self.assertEqual([row["trace"] for row in other["memories"]], ["ord-802"])

    def test_expiry_and_deletion_update_profile(self):
        first = self.start(ttl_days=1)
        self.approve(first)
        second = self.start(trace="ord-802", ttl_days=2)
        self.approve(second)
        third = self.start(ttl_days=1)
        self.now += 86400
        view = self.store.command(dict(action="memory"))
        self.assertEqual(view["profile"], {"total": 1, "top": "HTTP 服务异常"})
        self.assertEqual(view["pending"], [])
        with self.assertRaises(ValueError):
            self.approve(third)
        view = self.store.command(dict(action="forget", id=second["id"]))
        self.assertEqual(view["profile"], {"total": 0, "top": ""})
        with closing(sqlite3.connect(self.store.path)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM reviews").fetchone()[0], 0)

    def test_query_searches_literal_text_only(self):
        for trace in ["ord-801", "ord-802"]:
            self.approve(self.start(trace=trace))
        self.assertEqual(self.store.command(dict(action="memory", query="%"))["memories"], [])
        view = self.store.command(dict(action="memory", query="http"))
        self.assertEqual(view["profile"]["total"], 2)
        self.assertEqual([row["trace"] for row in view["memories"]], ["ord-802"])

    def test_concurrent_confirmations_are_idempotent(self):
        first = self.start()
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(self.approve, [first] * 3))
        self.assertTrue(all(view["profile"]["total"] == 1 for view in results))

    def test_spans_exclude_query_and_evidence(self):
        with lab.trace_step("workflow.test"):
            task = self.start(user="private_user")
        flow = next(row for row in observability_lab.recent()["traces"] if row["name"] == "workflow.test")
        names = {row["name"] for row in flow["spans"]}
        self.assertTrue({"workflow.a2a", "workflow.sqlite", "workflow." + task["engine"].lower()} <= names)
        for sensitive in ["private_user", "ord-801", task["id"], "Connection pool"]:
            self.assertNotIn(sensitive, str(flow))

    def test_python_fallback_explicit_even_if_dependencies_appear(self):
        with patch.object(lab, "langgraph_available", return_value=False):
            first = self.start()
            self.assertFalse(first["available"])
            self.assertEqual(first["engine"], "Python")
        self.assertEqual(self.approve(first)["engine"], "Python")

    @unittest.skipUnless(lab.langgraph_available(), "LangGraph 和 SQLite 扩展未安装")
    def test_graph_checkpoint_persists_and_releases(self):
        first = self.start()
        self.assertEqual(first["engine"], "LangGraph")
        with closing(sqlite3.connect(self.store.path)) as db:
            content = db.execute("SELECT checkpoint FROM reviews").fetchone()[0]
            self.assertTrue(content.startswith(b"SQLite format 3"))
            with closing(sqlite3.connect(":memory:")) as checkpoint:
                checkpoint.deserialize(content)
                threads = checkpoint.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
                self.assertEqual(threads, [(first["id"],)])
            with patch.object(lab, "langgraph_available", return_value=False):
                with self.assertRaisesRegex(ValueError, "恢复 LangGraph"):
                    self.approve(first)
            self.approve(first)
            self.assertIsNone(db.execute("SELECT checkpoint FROM reviews").fetchone()[0])

    def test_bad_inputs(self):
        for command in [
            dict(action="start", ttl_days=True), dict(action="start", ttl_days=0),
            dict(action="start", ttl_days=366), dict(action="memory", query="x" * 121),
            dict(action="clear", user="../evil"), dict(action="forget", id="../db"),
            dict(action="resume", id=None), dict(action="invalid"),
        ]:
            with self.assertRaises(ValueError):
                self.store.command(command)
        first = self.start()
        with self.assertRaises(ValueError):
            self.approve(first, approve="false")


if __name__ == "__main__":
    unittest.main()
