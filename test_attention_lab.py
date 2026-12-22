"""Numerical invariants and negative controls for the CPU attention labs."""
import math
from random import Random
import unittest

import attention_lab as lab
from registry import LESSONS, execute


class LatentAttentionTests(unittest.TestCase):
    def test_default_cases(self):
        for slug in ("mla-absorption", "dsa-indexer"):
            self.assertTrue(execute(slug, LESSONS[slug].meta["sample"])["passed"])

    def test_absorption_across_lengths_and_positions(self):
        rng = Random(3)
        for n in (1, 2, 7, 128):
            hidden = [[rng.uniform(-2, 2) for _ in range(4)] for _ in range(n)]
            result = lab.mla_compare(hidden, 203)
            self.assertEqual(result["显式缓存元素"], n * 14)
            self.assertEqual(result["潜向量缓存元素"], n * 4)
            self.assertLess(result["输出最大误差"], 1e-12)
            self.assertLess(result["注意力最大误差"], 1e-12)
            for weights in result["各头注意力"]:
                self.assertAlmostEqual(math.fsum(weights), 1.0)

    def test_rotary_relative_position(self):
        rows = LESSONS["mla-absorption"].meta["sample"]["hidden"]
        base = lab.mla_compare(rows, 0)
        shifted = lab.mla_compare(rows, 100000)
        swapped = lab.mla_compare([rows[1], rows[0], *rows[2:]], 0)
        self.assertLess(lab._max_error(base["显式输出"], shifted["显式输出"]), 1e-12)
        self.assertGreater(lab._max_error(base["显式输出"], swapped["显式输出"]), .001)
        self.assertNotEqual(base["末位置压缩缓存"]["共享位置键"], shifted["末位置压缩缓存"]["共享位置键"])

    def test_single_token_projects_only_values(self):
        layer = lab._layer(17)
        x = [0.3, -0.1, 0.9, 1]
        c = lab._project(layer["down"], x)
        heads = [lab._project(h["out"], lab._project(h["v"], c)) for h in layer["heads"]]
        expected = [sum(col) for col in zip(*heads)]
        out = lab.mla_compare([x], 12)
        self.assertLess(lab._max_error(expected, out["吸收后输出"]), 1e-12)

    def test_reject_bad_vectors(self):
        for rows in ([], [[0]*4]*129, [[1, 2]], [None], [[1, 2, 3, False]],
                     [[-11, 0, 1, 1]], [[1, 2, 3, float("nan")]]):
            with self.assertRaises(ValueError):
                lab.mla_compare(rows, 1)
        with self.assertRaises(ValueError):
            lab.mla_compare([[1]*4], True)


class IndexerTests(unittest.TestCase):
    def test_full_budget_is_exact(self):
        for n, seed in ((3, 0), (16, 17), (64, 95)):
            result = lab.dsa_compare(n, n, 3, seed)
            self.assertEqual(result["选中位置"], list(range(n)))
            self.assertAlmostEqual(result["覆盖质量"], 1.0)
            self.assertEqual(result["输出最大误差"], 0)

    def test_relu_features_and_kl_step(self):
        features = lab._features([1, 0, -2, 1], [[2, 0, 0, 0], [-2, 0, 0, 0]])
        self.assertEqual(features, [[1, 0, -2, 1, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, -4, 2]])
        gate, start, end = lab._fit_indexer([([[1, 0]*4, [0]*8], [.7, .3])], 1)
        self.assertAlmostEqual(gate[0], .2)
        self.assertLess(end, start)

    def test_top_k_only_changes_selected_context(self):
        small = lab.dsa_compare(16, 4, 40, 17)
        large = lab.dsa_compare(16, 8, 40, 17)
        self.assertEqual(small["门控参数"], large["门控参数"])
        self.assertEqual(small["稠密输出"], large["稠密输出"])
        self.assertTrue(set(small["选中位置"]) < set(large["选中位置"]))
        self.assertLessEqual(small["覆盖质量"], large["覆盖质量"])
        self.assertAlmostEqual(sum(small["教师分布"][i] for i in small["选中位置"]), small["覆盖质量"])

    def test_training_loss_is_not_a_quality_guarantee(self):
        zero = lab.dsa_compare(16, 4, 0, 17)
        trained = lab.dsa_compare(16, 4, 40, 17)
        self.assertEqual(zero["选中位置"], [0, 1, 2, 3])
        self.assertLess(trained["训练后 KL"], zero["训练前 KL"])
        self.assertLess(trained["覆盖质量"], zero["覆盖质量"])
        self.assertGreater(trained["输出最大误差"], zero["输出最大误差"])

    def test_resource_limits(self):
        for params in ((2, 1, 0, 0), (65, 3, 1, 2), (3, 4, 0, 0), (3, True, 0, 0),
                       (3, 1, 101, 2), (3, 1, 2, -1), (3, 1, 0, 2**32)):
            with self.assertRaises(ValueError):
                lab.dsa_compare(*params)
