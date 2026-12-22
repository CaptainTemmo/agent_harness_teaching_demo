"""Cross-process cache invariants, numerical equivalence and failure handling."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import math
import struct
import subprocess
import unittest
from unittest.mock import patch
from zlib import crc32

import pd_lab as pd
from registry import LESSONS, execute


SAMPLE = LESSONS["pd-split"].meta["sample"]


class SplitTests(unittest.TestCase):
    def test_independent_prefill_and_decode_cache_eviction(self):
        prompts = SAMPLE["requests"] + [SAMPLE["requests"][1]]
        for prefill_capacity, capacity in ((8, 12), (12, 8)):
            result = pd.pd_split(prompts, capacity, 2, "none", prefill_capacity)
            self.assertTrue(result["equivalent"])
            last = result["rows"][-1]
            self.assertEqual(last["prefill_hits"], 0 if prefill_capacity == 8 else 5)
            self.assertEqual(last["reused_tokens"], 0 if capacity == 8 else 5)

    def test_process_transfer_tenant_and_layer_shapes(self):
        result = execute("pd-split", SAMPLE)
        self.assertTrue(result["passed"])
        report = result["output"]
        self.assertEqual(report["max_error"], 0)
        self.assertEqual(report["full_kv_bytes"], 896)
        self.assertEqual(report["sent_kv_bytes"], 704)
        self.assertEqual([r["prefill_hits"] for r in report["rows"]], [0, 3, 0])
        for row in report["rows"]:
            self.assertGreater(row["frame_bytes"], row["accepted_kv_bytes"])
            self.assertGreaterEqual(row["ready_ms"], 0)
            self.assertEqual(row["generated"], row["reference"])

    def test_exact_hit_then_rewrite_then_eviction(self):
        rows = [["A", [1, 2, 3]], ["A", [1, 2, 3]], ["A", [1, 4, 3]],
                ["B", [1, 4, 3]], ["A", [1, 4, 3]]]
        report = pd.pd_split(rows, 3, 8, "none")
        self.assertTrue(report["equivalent"])
        self.assertEqual([r["reused_tokens"] for r in report["rows"]], [0, 3, 1, 0, 0])
        self.assertEqual([r["prefill_hits"] for r in report["rows"]], [0, 3, 1, 0, 0])
        self.assertEqual(report["rows"][1]["accepted_kv_bytes"], 0)
        self.assertGreater(report["rows"][1]["frame_bytes"], 0)

    def test_failure_recompute_and_no_corrupt_cache_commit(self):
        for fault, reason in (("corrupt", "校验失败"), ("stale", "请求标识"), ("exit", "预填充进程")):
            with self.subTest(fault=fault):
                report = pd.pd_split(**{**SAMPLE, "fault": fault})
                self.assertTrue(report["equivalent"])
                self.assertIn(reason, report["rows"][0]["fallback"])
                self.assertEqual(report["rows"][0]["accepted_kv_bytes"], 0)
                self.assertEqual(report["fallbacks"], 3 if fault == "exit" else 1)
                self.assertIsNone(report["sent_kv_bytes"])
                if fault != "exit":
                    self.assertEqual(report["rows"][1]["reused_tokens"], 3)

    def test_reject_invalid_inputs_before_spawning(self):
        with patch.object(pd.subprocess, "Popen") as launch:
            for field, value in [("capacity", 4), ("prefill_capacity", 4), ("count", 0), ("count", True), ("fault", "oops"),
                                 ("requests", []), ("requests", [["A", [16]]]),
                                 ("requests", [["A", [True]]]), ("requests", [["A", [1]*33]]),
                                 ("requests", [[" ", [0]]]), ("requests", [["A", []]])]:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    pd.pd_split(**{**SAMPLE, field: value})
            with pd._SLOTS, pd._SLOTS, self.assertRaisesRegex(ValueError, "繁忙"):
                pd.pd_split(**SAMPLE)
            launch.assert_not_called()

    def test_independent_batches(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            reports = list(pool.map(lambda x: pd.pd_split([["A", [x]]], 1, 1, "none"), [4, 4]))
        for report in reports:
            self.assertEqual(report["reused_tokens"], 0)
            self.assertEqual(report["sent_kv_bytes"], 64)
            self.assertTrue(report["equivalent"])

    def test_launch_failure_and_deadline_cleanup(self):
        with patch.object(pd.subprocess, "Popen", side_effect=OSError("unavailable")):
            result = pd.pd_split(**SAMPLE)
            self.assertTrue(result["equivalent"])
            self.assertEqual(result["fallbacks"], 3)

        children = []
        real_launch = subprocess.Popen

        def record(*args, **kwargs):
            children.append(real_launch(*args, **kwargs))
            return children[-1]

        with patch.object(pd.subprocess, "Popen", side_effect=record), patch.object(pd, "Timer") as timer:
            timer.return_value.start.side_effect = lambda: children[-1].kill()
            result = pd.pd_split(**SAMPLE)
            self.assertTrue(result["equivalent"])
            self.assertEqual(result["fallbacks"], 3)
            timer.return_value.cancel.assert_called_once()
        self.assertIsNotNone(children[0].poll())
        self.assertTrue(children[0].stdin.closed)
        self.assertTrue(children[0].stdout.closed)

    def test_offloaded_history_actually_affects_later_logits(self):
        rows, logits, _ = pd.prefill(pd.PrefixCache(4), "A", [1, 2, 3, 4])
        _, expected = pd.decode(rows.copy(), logits, 2)
        _, lost = pd.decode([(0.,)*16]*4, logits, 2)
        self.assertEqual(expected[0], lost[0])
        self.assertNotEqual(expected[1], lost[1])


class FrameTests(unittest.TestCase):
    def setUp(self):
        self.identity = [1, pd._MODEL, "A", [1, 2, 3], 1]
        self.frame = pd.encode_frame(self.identity, pd.PrefixCache(8), "none")

    def test_full_request_binding(self):
        for idx, replacement in enumerate([2, "revision", "B", [1, 4, 3], 0]):
            other = self.identity.copy()
            other[idx] = replacement
            with self.assertRaisesRegex(ValueError, "请求标识"):
                pd.read_frame(BytesIO(self.frame), other)

    def test_incomplete_oversized_and_bad_numeric_data(self):
        metadata, payload = self.frame[pd._HEADER.size:].split(b"\n", 1)

        def reframe(raw):
            return pd._HEADER.pack(len(raw), crc32(raw)) + raw

        malformed = [
            self.frame[:4], self.frame[:-1], pd._HEADER.pack(8193, 0),
            reframe(metadata + b"\n" + payload[:-1]),
            reframe(metadata + b"\n" + struct.pack("<f", math.nan) + payload[4:]),
            reframe(json.dumps({**json.loads(metadata), "logits": []}).encode() + b"\n" + payload),
        ]
        for packet in malformed:
            with self.assertRaises(ValueError):
                pd.read_frame(BytesIO(packet), self.identity)

    def test_output_is_binary_float32_suffix(self):
        received, meta = pd.read_frame(BytesIO(self.frame), self.identity)
        baseline, logits, _ = pd.prefill(pd.PrefixCache(3), "A", [1, 2, 3])
        self.assertEqual(received, baseline[1:])
        self.assertEqual(meta["logits"], logits)
        self.assertEqual(meta["frame_bytes"], len(self.frame))


if __name__ == "__main__":
    unittest.main()
