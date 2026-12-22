"""Invariants for routing, dispatch, causal masking and numerical comparisons."""
import ast
from importlib.util import find_spec
import math
import unittest
from unittest.mock import patch

import expert_parallel
import gpu_kernels
import moe_lab as lab
from registry import LESSONS, execute, source_for


class MoETests(unittest.TestCase):
    def setUp(self):
        self.sample = LESSONS["moe-routing"].meta["sample"]

    def test_default_lessons_and_source(self):
        for key in ("moe-routing", "flash-kernel"):
            item = LESSONS[key]
            self.assertTrue(execute(key, item.meta["sample"])["passed"])
            ast.parse(source_for(item.run))

    def test_balance_and_remote_traffic_are_distinct(self):
        result = lab.moe_routing(**self.sample)
        self.assertEqual(result["before"]["dispatch"], [[8, 0], [8, 0]])
        self.assertEqual(result["after"]["dispatch"], [[2, 6], [6, 2]])
        self.assertEqual([h["peak_ratio"] for h in result["history"]], [2, 2, 1.5, 1, 1])
        self.assertGreater(result["output_delta"], .1)
        self.assertEqual(result["history"][-1]["bias"], result["history"][-2]["bias"])

    def test_bias_does_not_modify_mixing_weights(self):
        chosen, loads = lab._route([[1, 2]], 2, [-1, .4, .3, -.3])
        self.assertEqual(loads, [0, 1, 1, 0])
        w = dict(chosen[0])
        self.assertAlmostEqual(w[1] / w[2], (1 + math.exp(1)) / (1 + math.exp(-2)))

    def test_tie_break_oscillation_and_unchanged_routes(self):
        self.assertEqual(lab._route([[0, 0]], 2, [0.] * 4)[1], [1, 1, 0, 0])
        for kwargs in ({"rate": 0}, {"rounds": 0}, {"top_k": 4}):
            result = lab.moe_routing(**{**self.sample, **kwargs})
            self.assertEqual(result["before"], result["after"])
        result = lab.moe_routing(**{**self.sample, "rate": 1})
        self.assertEqual(result["history"][1]["loads"], [0, 0, 8, 8])
        self.assertEqual(result["history"][2]["loads"], [8, 8, 0, 0])

    def test_odds_and_extreme_values(self):
        tokens = [[10, -10], [0, 0], [-10, 10], [-1, -.5], [.1, -.9]]
        for k in range(1, 5):
            result = lab.moe_routing(tokens, k, 12, .07)
            after = result["after"]
            self.assertLess(result["max_error"], 1e-12)
            self.assertEqual(sum(after["loads"]), k * len(tokens))
            self.assertEqual([sum(row) for row in after["dispatch"]], [3*k, 2*k])
            for plan in after["routes"]:
                self.assertEqual(len(dict(plan)), k)
                self.assertAlmostEqual(sum(w for _, w in plan), 1.)

    def test_malformed_routing(self):
        for kwargs in ({"tokens": []}, {"tokens": [[0, True]]}, {"tokens": [[math.nan, 0]]},
                       {"tokens": [0]}, {"top_k": False}, {"top_k": 5}, {"rate": math.inf},
                       {"rounds": -1}, {"rounds": 33}, {"tokens": [[1, 2]] * 65}):
            with self.assertRaises(ValueError):
                lab.moe_routing(**{**self.sample, **kwargs})

    @unittest.skipUnless(find_spec("torch"), "Optional CPU process group")
    def test_two_process_gloo(self):
        import torch.distributed as dist
        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Gloo not installed")
        run = expert_parallel.run()
        self.assertLess(run["max_error"], 1e-12)
        self.assertEqual([r["received"] for r in run["ranks"]], [[2, 6], [6, 2]])


class KernelTests(unittest.TestCase):
    def test_causal_uniform_weights(self):
        q = k = [[0.]] * 4
        v = [[1.], [3.], [5.], [7.]]
        for block in (1, 2, 3, 4, 6):
            actual, stats = lab._tiled(q, k, v, block)
            self.assertEqual(actual, [[1.], [2.], [3.], [4.]])
            self.assertEqual(stats["valid_scores"], 10)

    def test_future_tokens_invisible_even_in_diagonal_tile(self):
        q, k, v = lab._inputs(5, 3, 19)
        original, _ = lab._tiled(q, k, v, 4)
        v[3] = [1e8] * 3
        updated, _ = lab._tiled(q, k, v, 4)
        self.assertEqual(original[:3], updated[:3])
        self.assertNotEqual(original[3], updated[3])

    def test_online_rescale_under_large_logits(self):
        q = [[1000.]] * 3
        k = [[-1000.], [0.], [1000.]]
        v = [[10.], [20.], [30.]]
        self.assertEqual(lab._tiled(q, k, v, 2)[0], v)

    def test_tail_blocks_and_tile_counts(self):
        for length, width, block in ((1, 1, 64), (5, 3, 1), (40, 3, 8), (65, 32, 32), (128, 1, 12)):
            r = lab.flash_kernel(length, width, block, seed=17)
            n = math.ceil(length / block)
            self.assertEqual(r["tiles"] + r["skipped"], n * n)
            self.assertEqual(r["tiles"], n * (n + 1) // 2)
            self.assertEqual(r["tile_scores"], min(length, block) ** 2)
            self.assertEqual(r["valid_scores"], length * (length + 1) // 2)
            self.assertLess(r["max_error"], 1e-12)

    def test_runner_and_nonfinite_detection(self):
        self.assertLess(gpu_kernels.check("cpu", 33)["max_error"], 1e-12)
        for bad in (math.nan, math.inf, 99):
            with patch.object(gpu_kernels, "_cuda", return_value=[[bad] * 32]):
                with self.assertRaises(AssertionError):
                    gpu_kernels.check("cuda", 1)

    def test_invalid_inputs(self):
        for args in ((0, 8, 8, 0), (4, 33, 8, 0), (4, 2, 0, 0), (4, 2, True, 0), (4, 2, 1, -1)):
            with self.assertRaises(ValueError):
                lab.flash_kernel(*args)
        for backend, length in (("unknown", 4), ("cpu", 257)):
            with self.assertRaises(ValueError):
                gpu_kernels.check(backend, length)
