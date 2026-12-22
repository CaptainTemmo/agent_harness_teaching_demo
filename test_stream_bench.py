"""A loopback SSE fixture, not model performance data."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import sys
from threading import Thread
import time
import unittest
from unittest.mock import patch

import serving_lab as lab


def frames(count=6, done=True, content=True):
    data = [": heartbeat", 'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            'data: {"choices":[{"delta":{"content":" "}}]}']
    if content:
        data.extend(['data: {"choices":[{"delta":{"content":"第一段"}}]}',
                     'data: {"choices":[{"delta":{"content":"第二段"}}]}'])
    if count is not None:
        data.append('data: {"choices":[],\r\ndata: "usage":{"completion_tokens":' + json.dumps(count) + '}}')
    if done:
        data.append("data: [DONE]")
    return ("\r\n\r\n".join(data) + "\r\n\r\n").encode()


@contextmanager
def sink(payload, delay=0):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            received.append((self.path, self.headers.get("Authorization"),
                             json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.end_headers()
            time.sleep(delay)
            try:
                self.wfile.write(payload)
            except OSError:
                pass  # The client intentionally timed out.

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        t = Thread(target=server.serve_forever, args=(.02,), daemon=True)
        t.start()
        try:
            yield server.server_port, received
        finally:
            server.shutdown()
            t.join()


class StreamTest(unittest.TestCase):
    def test_real_http_frames_and_usage(self):
        with sink(frames()) as (port, calls), patch.dict(os.environ, LAB_VLLM_KEY="mock"):
            out = lab.stream_benchmark(port, "mock", 2, requests=4)
        self.assertEqual(len(calls), 4)
        self.assertEqual(out["successful"], 4)
        self.assertAlmostEqual(out["output_tokens_per_second"] * out["seconds"], 24)
        for path, auth, body in calls:
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(auth, "Bearer mock")
            self.assertTrue(body["stream"] and body["stream_options"]["include_usage"])
        for sample in out["samples"]:
            self.assertEqual(sample["visible_chunks"], 2)
            self.assertEqual(sample["tokens"], 6)
            self.assertGreaterEqual(sample["e2e_ms"], sample["first_visible_ms"])
            self.assertAlmostEqual(sample["tpot_ms"], (sample["e2e_ms"] - sample["first_visible_ms"]) / 5)
        self.assertEqual(lab._percentiles([2, 4, 1, 3, None]), {"count": 4, "p50": 2.5, "p95": 4})

    def test_missing_or_single_token_usage(self):
        for n in (None, True, 1):
            with sink(frames(count=n)) as (port, _):
                out = lab.stream_benchmark(port, "mock", 1, 1)
            self.assertEqual(out["tpot_ms"]["count"], 0)
            self.assertIsNone(out["tpot_ms"]["p50"])
            self.assertEqual(out["output_tokens_per_second"] is not None, type(n) is int)

    def test_bad_streams_do_not_inflate_speed(self):
        for payload in (frames(done=False), frames(content=False), b"data: garbage\n\n",
                        b'data: {"error":{"message":"do not log"}}\n\n'):
            with sink(payload) as (port, _):
                out = lab.stream_benchmark(port, "mock", 1, 1)
            self.assertEqual(out["successful"], 0)
            self.assertIsNone(out["output_tokens_per_second"])
            self.assertIsNone(out["e2e_ms"]["p95"])
            self.assertNotIn("do not log", str(out))

    def test_timeout(self):
        with sink(frames(), delay=.25) as (port, _):
            out = lab.stream_benchmark(port, "mock", 1, 1, timeout=.08)
        self.assertEqual(out["samples"], [{"error": "timeout"}])

    def test_cli_warmup_excluded(self):
        with sink(frames()) as (port, calls):
            cli = subprocess.run([sys.executable, "-m", "serving_lab", "--model", "mock",
                                  "--port", str(port), "--stream-bench", "--requests", "2"],
                                 capture_output=True, timeout=10, check=True)
        self.assertEqual(len(calls), 5)
        self.assertEqual([json.loads(line)["parallel"] for line in cli.stdout.splitlines()], [1, 4])
