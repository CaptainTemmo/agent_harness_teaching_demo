"""Run local HTTP, MCP and simulated provider checks without a real API key."""

import ast
import gzip
import http.client
import io
import json
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import harness
import models
import server
import team
import vision_lab


TEST_KEY = "unit-test-credential.ONLY-FOR-MOCKS"


def model_response(content):
    payload = {"choices": [{"message": {"content": content}}]}
    return io.BytesIO(json.dumps(payload).encode())


def valid_decision(action):
    return model_response(json.dumps({"action": action, "note": "已核对 " + TEST_KEY}))


class HttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = server.build_server(0)
        cls.addClassCleanup(cls.httpd.scratch.cleanup)
        cls.addClassCleanup(cls.httpd.server_close)
        cls.worker = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.worker.start()
        cls.addClassCleanup(cls.worker.join, 5)
        cls.addClassCleanup(cls.httpd.shutdown)

    def request(self, path, data=None, headers=None, status=200):
        connection = http.client.HTTPConnection("127.0.0.1", self.httpd.server_port, timeout=15)
        try:
            if data is None:
                connection.request("GET", path, headers=headers or {})
            else:
                payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
                request_headers = {"Content-Type": "application/json", **(headers or {})}
                connection.request("POST", path, payload, request_headers)
            response = connection.getresponse()
            raw = response.read().decode("utf-8")
            self.assertNotIn(TEST_KEY, raw)
            self.assertEqual(response.status, status, raw[:200])
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            if path == "/api/team" and status == 200:
                job = json.loads(raw)
                deadline = time.monotonic() + 8
                while job["status"] != "completed" and time.monotonic() < deadline:
                    time.sleep(.03)
                    job = self.request("/api/job", {"id": job["id"], "action": "status"})
                self.assertEqual(job["status"], "completed", job)
                job["report"] = job["files"][team.REPORT]
                return [{"event": event} for event in job["events"]] + [{"result": job}]
            return json.loads(raw)
        finally:
            connection.close()

    def test_catalog_compression_matches_plain_directory(self):
        plain = self.request("/api/catalog", headers={"Accept-Encoding": "br, gzip;q=0"})
        connection = http.client.HTTPConnection("127.0.0.1", self.httpd.server_port, timeout=10)
        self.addCleanup(connection.close)
        connection.request("GET", "/api/catalog", headers={"Accept-Encoding": "br, GZip;q=0.8"})
        response = connection.getresponse()
        self.assertEqual(response.getheader("Vary"), "Accept-Encoding")
        self.assertEqual(response.getheader("Content-Encoding"), "gzip")
        compressed = response.read()
        self.assertEqual(len(compressed), int(response.getheader("Content-Length")))
        self.assertLess(len(compressed), len(self.httpd.catalog_json))
        self.assertEqual(json.loads(gzip.decompress(compressed)), plain)
        for value in ("", "gzip;q=NaN", "br", "gzip;q=bad", "gzip;q=0", "xgzip"):
            self.assertFalse(server.accepts_gzip(value))

    def test_expert_ports_persist_but_requests_do_not(self):
        lesson = "a2a-parallel"
        args = server.LESSONS[lesson].meta["sample"]
        first = self.request("/api/run", {"id": lesson, "args": args})["output"]
        ports = self.httpd.peers.ports.copy()
        self.assertEqual(self.httpd.peers.scopes, {})
        second = self.request("/api/run", {"id": lesson, "args": {**args, "trace": "ord-802"}})["output"]
        self.assertEqual(self.httpd.peers.ports, ports)
        self.assertNotEqual(first["contextId"], second["contextId"])
        self.assertEqual([row["line"] for row in first["evidence"]], [5, 6, 7, 8])
        self.assertEqual([row["line"] for row in second["evidence"]], [9])
        self.assertEqual(self.httpd.peers.scopes, {})

    def test_local_pixel_grounding_endpoint(self):
        frame = vision_lab.draw(["105", "207", "309"])
        body = {"instruction": "打开 RB-207", "frame": frame}
        result = self.request("/api/vision", body)
        self.assertEqual((result["action"], result["x"], result["y"]), ("click", 60, 36))
        self.request("/api/vision", {**body, "order": "207"}, status=400)
        self.request("/api/vision", {**body, "frame": ["01"]}, status=400)
        self.request("/api/vision", {**body, "instruction": "click arbitrary"}, status=400)
        self.request("/api/vision", body, {"Origin": "https://external.invalid"}, status=403)
        with patch("vision_train.web_model", return_value=(vision_lab.read_digit, {"total": 500})) as model:
            self.request("/api/vision", {**body, "reader": "model", "frame": []}, status=400)
            self.request("/api/vision", {**body, "reader": "other"}, status=400)
            model.assert_not_called()
            active = self.request("/api/vision", {**body, "reader": "model"})
            self.assertEqual(active["action"], "click")
            self.assertEqual(active["training"]["total"], 500)
            model.assert_called_once_with()

    def test_catalog_source_and_every_default_case(self):
        catalog = self.request("/api/catalog")
        lessons = catalog["lessons"]
        slugs = [item["id"] for item in lessons]
        self.assertCountEqual(slugs, server.LESSONS)
        self.assertEqual(slugs[0], "context-engineering")
        self.assertEqual(catalog["models"], list(models.MODELS))
        self.assertTrue({
            "context-engineering", "harness", "agent-loop", "context-offloading",
            "agentic-rag", "tool-calling", "context-compaction", "token-budget",
            "progressive-disclosure", "hybrid-search", "reranker", "lost-in-the-middle",
            "prompt-caching", "mcp", "agent-evaluation", "root-cause-analysis",
            "drain3", "hierarchical-summary", "map-reduce", "fallback", "multi-agent",
            "network-recovery", "pause-resume", "crash-recovery",
            "tool-grpo", "trajectory-reflection", "graph-rag", "computer-use",
            "moe-routing", "flash-kernel", "pd-split",
        }.issubset(slugs))
        for item in lessons:
            with self.subTest(slug=item["id"]):
                self.assertIn(item["group"], catalog["groups"])
                for field in ("concept", "question", "answer", "guide", "english", "title"):
                    self.assertTrue(item[field].strip(), field)
                tree = ast.parse(item["code"])
                self.assertEqual(tree.body[0].name, item["function"])
                if item["group"] == "recovery":
                    self.assertIn("jobs.py · Job.", item["code"])
                ast.parse(item["assertion"], mode="eval")
                result = self.request("/api/run", {"id": item["id"], "args": item["sample"]})
                self.assertTrue(result["default"])
                self.assertIs(result["passed"], True, result["output"])
                self.assertGreaterEqual(result["elapsed"], 0)

    def test_custom_case_does_not_claim_default_assertion(self):
        result = self.request("/api/run", {
            "id": "harness", "args": {"actions": ["write", "stats", "read"], "budget": 1},
        })
        self.assertIsNone(result["passed"])
        self.assertFalse(result["default"])
        self.assertEqual(result["output"]["trace"], ["write: denied", "stats: ok", "read: limit"])

    def test_rejects_invalid_requests(self):
        self.request("/api/catalog", headers={"Host": "foreign.invalid"}, status=403)
        self.request("/api/run", {}, {"Origin": "https://foreign.invalid"}, 403)
        self.request("/api/run", {}, {"Content-Type": "text/plain"}, 415)
        self.request("/api/run", {"id": "unknown"}, status=404)
        self.request("/api/run", {"id": "mcp", "args": {"log": "x" * 33000}}, status=413)
        self.request("/api/run", {"id": "mcp", "args": {"log": 123}}, status=400)
        self.request("/api/team", {"log": "  "}, status=400)
        self.request("/api/team", {"key": TEST_KEY, "log": "ERROR", "models": ["other"]}, status=400)

    @patch("models.urllib.request.build_opener")
    def test_offline_stream_never_calls_provider(self, opener):
        frames = self.request("/api/team", {"log": team.SAMPLE_LOG})
        opener.assert_not_called()
        self.assertEqual(frames[0]["event"]["role"], "Harness")
        self.assertEqual([frame["event"]["file"] for frame in frames[1:-1] if "file" in frame["event"]],
                         [team.EVIDENCE, team.HYPOTHESIS, team.REPORT])
        self.assertEqual(frames[-1]["result"]["mode"], "offline")
        self.assertIn("L5", frames[-1]["result"]["report"])

    @patch("models.urllib.request.build_opener")
    def test_provider_failover_and_key_redaction(self, opener):
        for bad_response in (model_response(" "), valid_decision("非法动作")):
            with self.subTest(bad_response=bad_response):
                transport = opener.return_value.open
                transport.reset_mock()
                transport.side_effect = [
                    HTTPError(models.ENDPOINT, 429, TEST_KEY, {}, io.BytesIO()),
                    bad_response,
                    valid_decision("关联请求"),
                    valid_decision("连接池耗尽"),
                    valid_decision("核对原文"),
                ]
                frames = self.request("/api/team", {
                    "key": TEST_KEY, "models": list(models.MODELS), "log": team.SAMPLE_LOG,
                })
                requests = [call.args[0] for call in transport.call_args_list]
                self.assertEqual([json.loads(req.data)["model"] for req in requests],
                                 [*models.MODELS, models.MODELS[-1], models.MODELS[-1]])
                for req in requests:
                    self.assertEqual(req.full_url, models.ENDPOINT)
                    self.assertEqual(req.get_header("Authorization"), "Bearer " + TEST_KEY)
                    self.assertNotIn(TEST_KEY, req.data.decode())
                self.assertEqual(frames[-1]["result"]["mode"], "online")
                self.assertIn("[已隐藏]", frames[-1]["result"]["report"])
                self.assertIn("429", str(frames))

    @patch("models.urllib.request.build_opener")
    def test_exhausted_models_fall_back_to_rules(self, opener):
        transport = opener.return_value.open
        transport.side_effect = [HTTPError(models.ENDPOINT, 503, TEST_KEY, {}, io.BytesIO()),
                                 io.BytesIO(b"not JSON"), model_response(None)]
        frames = self.request("/api/team", {
            "log": team.SAMPLE_LOG, "key": TEST_KEY, "models": list(models.MODELS),
        })
        self.assertEqual(transport.call_count, len(models.MODELS))
        self.assertEqual(frames[-1]["result"]["mode"], "mixed")
        self.assertIn("连接池耗尽", frames[-1]["result"]["report"])


class HarnessTest(unittest.TestCase):
    def test_mcp_stdio_handshake_and_tool_invocation(self):
        result = harness.mcp_counter("ERROR 错误 ERROR\nINFO 运行中\nERROR 离线\n")
        self.assertEqual(result["count"], 2)
        self.assertEqual([item["method"] for item in result["requests"]], [
            "initialize", "notifications/initialized", "tools/list", "tools/call",
        ])
        self.assertNotIn("id", result["requests"][1])
        self.assertEqual([item["id"] for item in result["responses"]], [1, 2, 3])
        discovered = result["responses"][1]["result"]["tools"][0]["name"]
        self.assertEqual(result["requests"][3]["params"]["name"], discovered)

    def test_tool_validation_and_stop_conditions(self):
        self.assertEqual(harness.dispatch({"name": "write"})["error"], "unknown_tool")
        call = {"name": "read_lines", "arguments": {"start": True, "count": 1}}
        self.assertEqual(harness.dispatch(call)["error"], "out_of_range")
        self.assertEqual(harness.investigate(["x HTTP 500"], 1)["stop"], "预算耗尽")
        self.assertEqual(harness.investigate(["x HTTP 500", "y ERROR"], 3)["evidence"], [])
        self.assertEqual(harness.resume_job(False, "报告")["writes"], 1)

    def test_fallback_demo_distinguishes_network_from_model_errors(self):
        self.assertEqual(harness.simulate_router(["timeout"] * 3)["selected"], "等待网络恢复")
        self.assertEqual(harness.simulate_router(["429"] * 3)["selected"], "本地规则")
        self.assertEqual(harness.simulate_router(["timeout", "ok", "ok"])["selected"], models.MODELS[1])
        self.assertEqual(harness.simulate_router(["invalid", "429", "timeout"])["selected"], "等待网络恢复")


if __name__ == "__main__":
    unittest.main()
