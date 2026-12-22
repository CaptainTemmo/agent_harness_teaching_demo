"""Exercise actual loopback peers, their state machine, and the evidence boundary."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from threading import Barrier
import unittest
from unittest.mock import patch

import a2a_lab as lab
import a2a_peer as peer
import team


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.port = self.enterContext(peer.serve_peer("timeline"))
        self.client = lab.Client(self.port)

    def post(self, payload, **headers):
        c = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            c.request("POST", peer.RPC, payload, {"Content-Type": "application/json",
                                                "A2A-Version": "1.0", **headers})
            response = c.getresponse()
            return response.status, json.loads(response.read())
        finally:
            c.close()

    def send(self, message):
        return self.client.call("SendMessage", message=message)["task"]

    def test_card_and_task_continuation(self):
        self.assertEqual(self.client.discover(), ["timeline"])
        first = lab.user_message({"log": team.SAMPLE_LOG})
        task = self.send(first)
        self.assertEqual(task["status"]["state"], peer.WAITING)
        self.assertEqual(task["status"]["message"]["role"], "ROLE_AGENT")
        self.assertEqual(self.send(first), task)
        with self.assertRaisesRegex(ValueError, "-32602"):
            self.send(lab.user_message({"trace": "ord-801"}, taskId=task["id"], contextId="wrong"))
        second = lab.user_message({"trace": "ord-802"}, taskId=task["id"])
        final = self.send(second)
        self.assertEqual(final["contextId"], task["contextId"])
        self.assertEqual(final["artifacts"][0]["parts"][0]["data"]["lines"], [9])
        self.assertEqual(self.send(first), final)
        self.assertEqual(self.send(second), final)
        self.assertEqual(self.client.call("GetTask", id=task["id"]), final)
        with self.assertRaisesRegex(ValueError, "-32004"):
            self.send(lab.user_message({"trace": "ord-801"}, taskId=task["id"]))
        with self.assertRaisesRegex(ValueError, "-32002"):
            self.client.call("CancelTask", id=task["id"])

    def test_cancel_and_not_found(self):
        result = lab.task_lifecycle("ord-801", True)
        self.assertEqual(result["states"], [peer.WAITING, peer.CANCELED])
        self.assertNotIn("artifacts", result["wire"][-1]["response"]["result"])
        with self.assertRaisesRegex(ValueError, "-32001"):
            self.client.call("GetTask", id="missing")

    def test_concurrent_retries_and_conflicting_reuse(self):
        message = lab.user_message({"log": team.SAMPLE_LOG})
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = list(pool.map(lambda _: lab.Client(self.port).call("SendMessage", message=message)["task"],
                                  range(8)))
        self.assertEqual(len({task["id"] for task in tasks}), 1)
        with self.assertRaisesRegex(ValueError, "-32602"):
            self.send(lab.user_message({"log": "another task"}, messageId=message["messageId"]))

    def test_storage_limit_evicts_pending_and_replay_state(self):
        book = peer.TaskBook("timeline")
        for i in range(65):
            book.dispatch("SendMessage", {"message": lab.user_message({"log": "x"}, messageId=str(i))})
        self.assertEqual(len(book.tasks), 64)
        self.assertEqual(book.tasks.keys(), book.pending.keys())
        self.assertNotIn("0", book.seen)

    def test_json_rpc_errors_and_host_guard(self):
        payload = json.dumps({"id": "abc", "jsonrpc": "2.0", "method": "unknown"})
        self.assertEqual(self.post(payload, Host="outside.invalid")[0], 403)
        self.assertEqual(self.post(payload, Origin="http://outside.invalid")[0], 403)
        self.assertEqual(self.post(payload, **{"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.post("x" * 32769)[0], 413)
        self.assertEqual(self.post("not json")[1]["error"]["code"], -32700)
        self.assertEqual(self.post("{}")[1]["error"]["code"], -32600)
        self.assertEqual(self.post(payload, **{"A2A-Version": "0.3"})[1]["error"]["code"], -32009)
        _, error = self.post(payload)
        self.assertEqual((error["id"], error["error"]["code"]), ("abc", -32601))
        msg = lab.user_message({})
        msg["parts"][0]["mediaType"] = "text/csv"
        with self.assertRaisesRegex(ValueError, "-32005"):
            self.send(msg)

    def test_card_cannot_redirect_log(self):
        card = peer.agent_card(self.port, "timeline")
        card["supportedInterfaces"][0]["url"] = "https://other.invalid/a2a"
        with patch.object(lab.Client, "exchange", return_value=card) as mock:
            with self.assertRaises(ValueError):
                self.client.discover()
            mock.assert_called_once_with(peer.CARD)


class CollaborationTest(unittest.TestCase):
    def test_fan_out_overlaps_and_verifies_trace(self):
        barrier = Barrier(2, timeout=5)
        original = peer.investigate

        def require_overlap(*args):
            barrier.wait()
            return original(*args)

        with patch.object(peer, "investigate", side_effect=require_overlap):
            result = lab.parallel_investigation(team.SAMPLE_LOG, "ord-802", "none")
        self.assertEqual(result["status"], "verified")
        self.assertEqual([row["line"] for row in result["evidence"]], [9])
        self.assertNotIn("连接池", result["verdict"])
        branches = result["branches"]
        tasks = [b["wire"][1]["response"]["result"]["task"] for b in branches]
        self.assertNotEqual(tasks[0]["id"], tasks[1]["id"])
        self.assertEqual({t["contextId"] for t in tasks}, {result["contextId"]})
        self.assertLess(max(b["startMs"] for b in branches), min(b["endMs"] for b in branches))

    def test_fault_does_not_become_evidence(self):
        for skill in peer.SKILLS:
            result = lab.parallel_investigation(team.SAMPLE_LOG, "ord-801", skill)
            self.assertEqual(result["status"], "degraded")
            self.assertEqual(result["evidence"], [])
            self.assertEqual(sum(bool(b["data"]) for b in result["branches"]), 1)
            fault = next(b for b in result["branches"] if b["skill"] == skill)
            self.assertEqual(fault["wire"][1]["response"]["error"]["code"], -32602)

    def test_log_sanitized_before_sending_and_returning(self):
        result = lab.parallel_investigation("ERROR trace_id=x token=example-private-value", "x", "none")
        self.assertEqual(result["status"], "verified")
        self.assertNotIn("example-private-value", json.dumps(result))
        self.assertIn("[已隐藏]", result["evidence"][0]["text"])

    def test_dont_confuse_fields_or_prefixes(self):
        for line in ["parent_trace_id=abc trace_id=xyz", "trace_id=abc/def",
                     "trace_id=abc trace_id=xyz", "trace_id=abcd"]:
            self.assertFalse(peer.trace_matches(line, "abc"))
        self.assertTrue(peer.trace_matches('{"requestId": "abc", "level": "ERROR"}', "abc"))
        self.assertFalse(peer.trace_matches("trace_id=" + "a" * 81, "a" * 80))

    def test_validate_artifacts_against_source(self):
        rows = ["ERROR trace_id=x HTTP 500", "ERROR trace_id=x HTTP 500"]
        for lines in ([1], [2, 1], [1, 1], [True, 2], [1, 3]):
            with self.assertRaises(ValueError):
                lab.validate_artifact("timeline", {"lines": lines, "trace": "x"}, "x", rows)
        with self.assertRaises(ValueError):
            lab.validate_artifact("signals", {"hits": [{"line": 1, "kind": "连接池耗尽"}]}, "x", rows)

    def test_bounds_and_unknown_skill(self):
        self.assertIsNone(lab.discover_agents("unknown")["selected"])
        for log in ["", "x" * 501, "x\n" * 81, ("字" * 500 + "\n") * 6, "token=x " * 60]:
            with self.assertRaises(ValueError):
                lab.parallel_investigation(log, "x", "none")
        for trace, fault in [("", "none"), ("x", "unknown"), ("a/b", "none")]:
            with self.assertRaises(ValueError):
                lab.parallel_investigation("x", trace, fault)

    def test_tool_and_review_are_conditional(self):
        with patch.object(lab.harness, "mcp_counter") as tool:
            missing = lab.triage(team.SAMPLE_LOG, "ord-999", 1)
            self.assertEqual(missing["route"], "insufficient")
            self.assertIsNone(missing["error_lines"])
            tool.assert_not_called()
        with patch.object(team, "run_team") as review:
            observed = lab.triage(team.SAMPLE_LOG, "ord-802", 2)
            self.assertEqual(observed["route"], "observe")
            self.assertEqual(observed["error_lines"], 1)
            review.assert_not_called()
        result = lab.triage(team.SAMPLE_LOG, "ord-802", 1)
        self.assertEqual(result["route"], "review")
        self.assertIn("L9", result["report"])
        self.assertNotIn("ord-801", json.dumps(result))
        self.assertEqual(len(result["events"]), 3)


class ExpertPoolTest(unittest.TestCase):
    def setUp(self):
        self.pool = lab.ExpertPool()
        self.addCleanup(self.pool.close)

    def test_real_http_and_identical_business_outcomes(self):
        self.assertIsNone(self.pool.resources)
        ports = None
        for trace, fault in [("ord-801", "none"), ("ord-802", "none"), ("absent", "none"),
                             ("ord-801", "signals"), ("ord-801", "timeline")]:
            baseline = lab.parallel_investigation(team.SAMPLE_LOG, trace, fault)
            with lab.use_pool(self.pool):
                pooled = lab.parallel_investigation(team.SAMPLE_LOG, trace, fault)
            self.assertEqual(lab.comparable(baseline), lab.comparable(pooled))
            self.assertNotEqual(baseline["contextId"], pooled["contextId"])
            self.assertEqual(self.pool.scopes, {})
            ports = ports or self.pool.ports.copy()
            self.assertEqual(self.pool.ports, ports)
            for b in pooled["branches"]:
                self.assertEqual([frame["method"] for frame in b["wire"]], ["GET", "POST"])
                self.assertEqual(b["wire"][1]["url"], f"http://127.0.0.1:{ports[b['skill']]}/a2a")
        self.assertIsNone(lab._current_pool.get())

    def test_scopes_isolate_replay_pending_data_and_lookup(self):
        with self.pool.lease() as key:
            port = self.pool.ports["timeline"]
            a = lab.Client(port, key)
            msg = lab.user_message({"log": "trace_id=one ERROR"})
            task = a.call("SendMessage", message=msg)["task"]
            self.assertEqual(task["status"]["state"], peer.WAITING)
            self.assertNotIn(key, json.dumps(a.wire))
            with self.pool.lease() as other_key:
                b = lab.Client(port, other_key)
                with self.assertRaisesRegex(ValueError, "-32001"):
                    b.call("GetTask", id=task["id"])
                msg["parts"][0]["data"] = {"log": "trace_id=two ERROR", "trace": "two"}
                self.assertNotEqual(b.call("SendMessage", message=msg)["task"]["id"], task["id"])
            self.assertEqual(a.call("GetTask", id=task["id"]), task)
        self.assertEqual(self.pool.scopes, {})
        for client in [a, b, lab.Client(port)]:
            with self.assertRaisesRegex(ValueError, "HTTP 403"):
                client.call("GetTask", id=task["id"])

    def test_concurrent_diagnostics_have_unique_tasks(self):
        ready = Barrier(4, timeout=5)

        def run(index):
            trace = f"user-{index}"
            with lab.use_pool(self.pool):
                ready.wait()
                output = lab.parallel_investigation(f"ERROR trace_id={trace} HTTP 500", trace, "none")
            self.assertEqual(output["status"], "verified")
            self.assertEqual(output["evidence"], [{"line": 1, "text": f"ERROR trace_id={trace} HTTP 500"}])
            return output["contextId"]

        with ThreadPoolExecutor(max_workers=4) as executor:
            contexts = list(executor.map(run, range(8)))
        self.assertEqual(len(set(contexts)), 8)
        self.assertEqual(self.pool.scopes, {})

    def test_close_drains_then_rejects_and_releases_ports(self):
        with ThreadPoolExecutor(max_workers=1) as executor:
            with self.pool.lease() as key:
                done = executor.submit(self.pool.close)
                with self.pool.guard:
                    self.assertTrue(self.pool.guard.wait_for(lambda: self.pool.closed, timeout=3))
                self.assertFalse(done.done())
                self.assertIsNotNone(self.pool.lookup("signals", key))
                with self.assertRaisesRegex(ValueError, "已关闭"):
                    with self.pool.lease():
                        self.fail("new lease during shutdown")
            done.result(timeout=3)
        self.assertIsNone(self.pool.resources)
        for port in self.pool.ports.values():
            with self.assertRaises(OSError):
                lab.Client(port).discover()

    def test_failure_drops_lease_and_restores_context(self):
        with patch.object(lab, "coordinate", side_effect=ValueError("failed")):
            with self.assertRaisesRegex(ValueError, "failed"), lab.use_pool(self.pool):
                lab.parallel_investigation(team.SAMPLE_LOG, "ord-801", "none")
        self.assertEqual(self.pool.scopes, {})
        self.assertIsNone(lab._current_pool.get())

    def test_benchmark_compares_outcomes_without_timing_assertions(self):
        with lab.use_pool(self.pool):
            result = lab.pool_benchmark(2, "ord-802", "none")
            self.assertIs(lab._current_pool.get(), self.pool)
        self.assertIsNone(self.pool.resources)
        self.assertEqual(result["lines"], [9])
        self.assertEqual(result["http_per_request"], 4)
        self.assertTrue(result["equivalent"])
        self.assertEqual(len(result["pooled"]["samples_ms"]), 2)
        self.assertEqual(lab.latency([3, 1, 2, 0])["p50_ms"], 1.5)
        for n in (True, 1, 41):
            with self.assertRaises(ValueError):
                lab.pool_benchmark(n, "ord-801", "none")
