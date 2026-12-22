"""Numerical and information-preservation checks for offline performance lessons."""
from copy import deepcopy
import json
import math
import random
import unittest

import frontier_lab as lab
import quant_lab as quant
from quality_sweep import sweep
from registry import LESSONS
import team


class ContextTest(unittest.TestCase):
    def test_grouping_preserves_equality_without_sending_ids(self):
        log = ("ERROR trace_id=private-1 Connection pool exhausted\n"
               "ERROR trace_id=private-1 HTTP 500\n"
               "ERROR trace_id=private-2 deadline exceeded\n"
               "ERROR token=credential")
        result = lab.context_replay(log)
        self.assertTrue(result["equivalent"])
        self.assertNotIn("private-", json.dumps(result["scout"]))
        self.assertNotIn("credential", str(result))
        self.assertEqual([r["request_group"] for r in result["scout"]["samples"]], [1, 1, 2, None])
        self.assertIn("L1", result["report"])
        self.assertIn("L2", result["report"])
        self.assertLess(result["after_bytes"], result["before_bytes"])

    def test_controls_and_escaping_do_not_break_json_or_drop_references(self):
        text = "\x01" * 180 + "HTTP 500" + "\x02" * 50
        rows = [{"kind": "HTTP 服务异常", "line": i, "text": text, "trace": ""} for i in range(1, 6)]
        index = {"counts": {"HTTP 服务异常": 5}, "samples": rows, "note": "n" * 160, "action": "按行排序"}
        review = {"hypothesis": {"note": "n" * 160}, "verified": [f"L{i}  {text}" for i in range(1, 6)]}
        for role, value in ((team.ANALYST, index), (team.REVIEWER, review)):
            original = deepcopy(value)
            compact = team.model_evidence(role, value)
            self.assertEqual(original, value)
            self.assertLessEqual(len(compact), 5000)
            parsed = json.loads(compact)
            self.assertTrue(parsed["abridged"])
            self.assertEqual(compact.count("HTTP 500"), 5)
            if role == team.ANALYST:
                self.assertEqual([r["line"] for r in parsed["samples"]], list(range(1, 6)))
            else:
                self.assertEqual([line.split()[0] for line in parsed["verified"]], [f"L{i}" for i in range(1, 6)])
            with self.assertRaises(ValueError):
                team.model_evidence(role, value, limit=3)

    def test_replay_with_no_candidate_and_size_limits(self):
        self.assertTrue(lab.context_replay("INFO all systems ready")["equivalent"])
        for bad in (" ", "你" * 3000, "INFO\n" * 81):
            with self.assertRaises(ValueError):
                lab.context_replay(bad)


class CacheTest(unittest.TestCase):
    def test_only_full_prefix_matches_and_worker_revisits(self):
        result = lab.peer_cache([[0, "ABC"], [1, "AXC"], [1, "AXC"]], 3, .25)
        steps = result["shared"]["steps"]
        self.assertEqual([s["peer"] for s in steps], [0, 1, 0])
        self.assertEqual([s["recompute"] for s in steps], [3, 2, 0])
        self.assertEqual(steps[2]["local"], 3)
        self.assertEqual(result["max_error"], 0)

    def test_duplicate_eviction_and_expensive_transfers(self):
        args = LESSONS["peer-kv"].meta["sample"]
        cheap = lab.peer_cache(**args)
        expensive = lab.peer_cache(**{**args, "transfer_cost": 2})
        self.assertEqual(cheap["shared"]["transfers"], 5)
        self.assertTrue(any(step["duplicate_evictions"] for step in cheap["shared"]["steps"]))
        self.assertLess(cheap["shared"]["estimated_cost"], cheap["local"]["estimated_cost"])
        self.assertGreater(expensive["shared"]["estimated_cost"], expensive["local"]["estimated_cost"])
        self.assertEqual(cheap["local"]["outputs"], expensive["shared"]["outputs"])

    def test_random_evictions_conserve_work(self):
        rng = random.Random(17)
        for capacity in (1, 3, 6, 12):
            rows = [[rng.randrange(2), "".join(rng.choices("ABCD", k=rng.randint(1, capacity)))] for _ in range(32)]
            result = lab.peer_cache(rows, capacity, .2)
            self.assertEqual(result["max_error"], 0)
            for mode in ("shared", "local"):
                for step in result[mode]["steps"]:
                    self.assertEqual(step["local"] + step["peer"] + step["recompute"], len(step["prefix"]))

    def test_invalid_cache_data(self):
        for rows in (None, [], [[0, "abc"]], [[True, "a"]], [[2, "a"]], [[0, ""]], [[0, "中文"]]):
            with self.assertRaises(ValueError):
                lab.peer_cache(rows, 2, .25)
        for invalid in (-1, math.nan, True):
            with self.assertRaises(ValueError):
                lab.peer_cache([[1, "a"]], 1, invalid)


class QuantTest(unittest.TestCase):
    def test_paired_sweep_and_dense_control(self):
        batch = sweep(3, start=7)
        self.assertEqual([r["seed"] for r in batch["runs"]], [7, 8, 9])
        self.assertEqual(batch["dsa"]["16"]["mean_max_error"], 0)
        for r in batch["runs"]:
            self.assertLessEqual(r["dsa"]["4"]["mass"], r["dsa"]["8"]["mass"])
        for key, summary in batch["quant"].items():
            values = [r["quant"][key] for r in batch["runs"]]
            self.assertEqual(summary["top1_matches"], sum(v["same_top1"] for v in values))
            self.assertAlmostEqual(summary["pooled_rmse"] ** 2, sum(v["rmse"]**2 for v in values) / 3)
        with self.assertRaises(ValueError):
            sweep(0)

    def test_pack_across_byte_boundaries(self):
        for bits in range(1, 5):
            codes = [i % (1 << bits) for i in range(35)]
            blob = quant.pack(codes, bits)
            self.assertEqual(len(blob), math.ceil(len(codes) * bits / 8))
            self.assertEqual(quant.unpack(blob, bits, len(codes)), codes)

    def test_orthogonal_rotation_and_zero_residual(self):
        rotation, sketch = quant.random_bases(16, 19)
        for i, x in enumerate(rotation):
            for j, y in enumerate(rotation):
                self.assertAlmostEqual(quant.dot(x, y), float(i == j), places=11)
        for bits in (1, 2, 3, 4):
            code = quant.codebook(16, bits)
            self.assertEqual(len(set(code)), 1 << bits)
            self.assertEqual(tuple(sorted(code)), code)
            self.assertAlmostEqual(sum(code), 0, places=10)
            blob = quant.encode([0.] * 16, bits, rotation, sketch)
            self.assertEqual(quant.score(blob, bits, rotation[0], sketch[0]), 0)

    def test_one_bit_residual_corrects_score_in_expectation(self):
        # Same query and key. Average over independent sketches, with rotation held fixed.
        rng = random.Random(23)
        rotation, _ = quant.random_bases(16, 42)
        key = quant.unit([rng.gauss(0, 1) for _ in range(16)])
        q = [quant.dot(axis, key) for axis in rotation]
        base = quant.score(quant.encode(key, 1, rotation), 1, q)
        scores = []
        for _ in range(300):
            sketch = [[rng.gauss(0, 1) for _ in key] for _ in key]
            projected = [quant.dot(row, q) for row in sketch]
            scores.append(quant.score(quant.encode(key, 1, rotation, sketch), 1, q, projected))
        self.assertGreater(abs(1 - base), .05)
        self.assertAlmostEqual(sum(scores) / len(scores), 1, delta=.04)

    def test_payload_counts_metadata_and_validates_inputs(self):
        for bits in (2, 3, 4):
            result = quant.turboquant(32, bits, 5, 4)
            self.assertEqual(result["fp16_bytes"], 320)
            for name, norms in (("mse", 1), ("ip", 2)):
                width = 4 * norms + 4 * bits
                self.assertEqual(result[name]["bytes"], 5 * width)
                self.assertEqual(len(bytes.fromhex(result[name]["first_key_hex"])), width)
        for args in ((8, 3, 1, 0), (64, 1, 4, 2), (64, 2, 129, 3), (64, 2, 4, False)):
            with self.assertRaises(ValueError):
                quant.turboquant(*args)
