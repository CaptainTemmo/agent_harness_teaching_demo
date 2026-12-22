"""Telemetry, local model client and CPU scheduling contract tests."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
import io
import json
import os
import subprocess
import sys
from threading import Thread
import unittest
from unittest.mock import patch

import a2a_lab
import models
import observability_lab as lab
import serving_lab
import team


@contextmanager
def receiver():
    calls = []

    class Sink(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            calls.append((self.path, self.headers.get("Authorization"), self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            if self.path.startswith("/v1/"):
                body = {"choices": [{"message": {"content": "ok"}}], "usage": {"completion_tokens": 3}}
                self.wfile.write(json.dumps(body).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Sink) as http:
        t = Thread(target=http.serve_forever, args=(.02,), daemon=True)
        t.start()
        try:
            yield http.server_port, calls
        finally:
            http.shutdown()
            t.join()


class TraceTests(unittest.TestCase):
    def test_trace_propagation_and_failed_attempt(self):
        with lab.trace_step("test.fork"):
            a2a_lab.parallel_investigation(team.SAMPLE_LOG, "ord-801", "none")
            lab.trace_retry(True)
        flow = next(t for t in lab.recent()["traces"] if t["name"] == "test.fork")
        root = flow["spans"][0]
        self.assertEqual({s["name"] for s in flow["spans"] if s["parent"] == root["id"]},
                         {"a2a.signals", "a2a.timeline", "demo.retry"})
        self.assertEqual(sum(s["failed"] for s in flow["spans"]), 1)
        self.assertNotIn("ord-801", str(flow))

    def test_model_cost_is_explicit_and_private(self):
        model = models.MODELS[0]
        result = {"usage": {"prompt_tokens": 1200, "completion_tokens": 300},
                  "choices": [{"message": {"content": "private reply"}}]}
        with patch.dict(os.environ, {"LAB_MODEL_RATES": json.dumps({model: [2, 8]})}), \
                patch("models.urllib.request.build_opener") as opener:
            opener.return_value.open.return_value = io.BytesIO(json.dumps(result).encode())
            with lab.trace_step("test.usage"):
                models.request_text("secret-token", model, "secret-prompt", "private evidence")
                lab.account_usage(model, {})
        flow = next(t for t in lab.recent()["traces"] if t["name"] == "test.usage")
        self.assertEqual(len(flow["spans"]), 2)
        self.assertEqual(flow["spans"][1]["attrs"]["lab.cost_cny"], .0048)
        for fragment in ("secret", "private", "evidence"):
            self.assertNotIn(fragment, str(flow))
        for bad in (True, -1, float("inf")):
            with self.assertRaises(ValueError):
                lab.estimate(1, 1, bad, 0)

    def test_opt_in_export_to_local_sink(self):
        try:
            if not find_spec("opentelemetry.exporter.otlp.proto.http.trace_exporter"):
                self.skipTest("optional OTLP exporter")
        except ImportError:
            self.skipTest("optional OTLP exporter")
        with receiver() as (port, calls):
            env = dict(os.environ, LAB_LANGFUSE_EXPORT="1", LANGFUSE_BASE_URL=f"http://127.0.0.1:{port}",
                       LANGFUSE_PUBLIC_KEY="abc", LANGFUSE_SECRET_KEY="def", NO_PROXY="127.0.0.1")
            code = ("import observability_lab as o\n"
                    "with o.trace_step('local.check'):\n    o.trace_retry(True)\n"
                    "o._provider.force_flush()\n")
            subprocess.run([sys.executable, "-c", code], env=env, timeout=18, check=True)
        self.assertEqual(len(calls), 1)
        endpoint, auth, payload = calls[0]
        self.assertEqual(endpoint, "/api/public/otel/v1/traces")
        self.assertEqual(auth, "Basic YWJjOmRlZg==")
        self.assertIn(b"local.check", payload)
        self.assertNotIn("练习故障".encode(), payload)


class ServingTests(unittest.TestCase):
    def test_non_contiguous_and_tail(self):
        for table in ([2, 0], [0, 1], [4, 3]):
            out = serving_lab.paged_attention(1, [1000, -1000, 1000], [1, 100, 5], 2, table)
            self.assertEqual(out["paged"], 3)
            self.assertEqual(out["error"], 0)
        for table in ([0], [0, 0], [False, 1], [-1, 1]):
            with self.assertRaises(ValueError):
                serving_lab.paged_attention(0, [0, 0], [1, 1], 1, table)

    def test_batched_tokens_conserved_and_single_slot_equivalent(self):
        for cap in [1, 2, 7]:
            lengths = [1, 4, 1, 3, 6, 1]
            result = serving_lab.continuous_batching(lengths, cap)
            for plan in result.values():
                ticks = plan["active_per_step"]
                self.assertEqual([sum(i in t for t in ticks) for i in range(len(lengths))], lengths)
                self.assertTrue(all(len(t) <= cap for t in ticks))
            if cap == 1:
                self.assertEqual(result["fixed"], result["continuous"])

    def test_vllm_local_contract(self):
        with receiver() as (port, calls), patch.dict(os.environ, LAB_VLLM_KEY="mock-only"):
            report = serving_lab.benchmark(port, "tiny-llm", 4)
        self.assertEqual(len(calls), 8)
        self.assertAlmostEqual(report["output_tokens_per_second"] * report["seconds"], 24)
        for path, auth, data in calls:
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(auth, "Bearer mock-only")
            self.assertEqual(json.loads(data)["model"], "tiny-llm")
