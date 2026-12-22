"""Numerical checks for CPU inference lessons, independent of model providers."""

from collections import Counter
import random
import unittest

from inference_lab import gqa_forward, online_attention, speculative_decoding
from registry import LESSONS, execute


class AttentionTest(unittest.TestCase):
    def test_dense_and_online_agree_for_partial_and_oversized_blocks(self):
        rng = random.Random(42)
        query = [1.5, -0.1, 0.7]
        keys = [[rng.uniform(-5, 5) for _ in query] for _ in range(11)]
        values = [[rng.uniform(-5, 5) for _ in query] for _ in keys]
        for block in [1, 2, 4, 11, 32]:
            with self.subTest(block=block):
                result = online_attention(query, keys, values, block)
                self.assertLess(result["最大绝对误差"], 1e-12)
                self.assertEqual(result["单块最多分数"], min(block, 11))
                self.assertEqual(result["分块轨迹"][-1]["已读位置数"], 11)

    def test_moving_max_rescales_history_and_avoids_overflow(self):
        result = online_attention([1], [[-1000], [1000], [1000]], [[99], [2], [4]], 1)
        self.assertEqual(result["分块输出"], [3])
        self.assertEqual(result["分块轨迹"][1]["旧项缩放"], 0)
        self.assertEqual(result["分块轨迹"][2]["分母"], 2)

    def test_gqa_matches_replicated_heads_and_shares_storage(self):
        sample = LESSONS["gqa-forward"].meta["sample"]
        queries, keys, values = sample["queries"], sample["keys"], sample["values"]
        grouped = gqa_forward(queries, keys, values)
        expanded = gqa_forward(queries, [keys[0], keys[0], keys[1], keys[1]],
                               [values[0], values[0], values[1], values[1]])
        self.assertEqual(grouped["拼接输出"], expanded["拼接输出"])
        self.assertEqual(grouped["缓存元素数"] * 2, expanded["缓存元素数"])
        self.assertNotEqual(grouped["逐头计算"][0]["位置权重"], grouped["逐头计算"][1]["位置权重"])
        self.assertEqual(expanded["查询头到 KV 头"], [0, 1, 2, 3])
        mqa = gqa_forward(queries, keys[:1], values[:1])
        self.assertEqual(mqa["查询头到 KV 头"], [0] * 4)
        self.assertEqual(mqa["拼接输出"][:4], grouped["拼接输出"][:4])

    def test_bad_shapes_nonfinite_and_invalid_blocks(self):
        for args in [
            ([], [[1]], [[1]], 1), ([0], [], [], 1), ([1], [[2]], [], 1),
            ([0], [[1, 2]], [[2]], 1), ([True], [[1]], [[1]], 1),
            ([0], [[1]], [[float("inf")]], 1), ([0], [[0]], [[0]], 0),
            ([0], [[0]], [[0]], True), ([0], [[0]], [[0]], 129),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                online_attention(*args)
        two_heads = [[[1]], [[2]]]
        ragged = [[[1]], [[2], [3]]]
        for args in [
            ([[1]] * 3, two_heads, two_heads), ([[1]], [], []),
            ([[1]] * 2, ragged, ragged), ([[1], [1, 2]], two_heads, two_heads),
            ([[1]] * 2, two_heads, two_heads[:1]), ([[1]], [[[1]]], [[[float("nan")]]]),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                gqa_forward(*args)


class SpeculativeTest(unittest.TestCase):
    def test_partial_acceptance_stops_at_first_rejection(self):
        sample = LESSONS["speculative-decoding"].meta["sample"]
        result = speculative_decoding(**sample)
        self.assertEqual(result, speculative_decoding(**sample))
        self.assertEqual(result["草稿"], [1, 2, 0])
        self.assertEqual(len(result["验证轨迹"]), 2)
        self.assertEqual(result["本轮输出"], [1, 0])
        self.assertEqual(result["末次采样分布"], [0.66666667, 0.33333333, 0])

    def test_deterministic_models_switch_tokens_and_get_bonus_on_full_acceptance(self):
        alternate = [[0, 1], [1, 0]]
        result = speculative_decoding(alternate, alternate, 0, 3, 17)
        self.assertEqual(result["本轮输出"], [1, 0, 1, 0])
        self.assertEqual(result["接受数"], 3)
        self.assertEqual(result["末次采样分布"], [1, 0])

    def test_disjoint_support_replaces_draft_even_if_target_missing_from_draft(self):
        result = speculative_decoding([[1, 0]] * 2, [[0, 1]] * 2, 1, 3, 9)
        self.assertEqual(result["本轮输出"], [1])
        self.assertEqual(result["接受数"], 0)
        self.assertEqual(len(result["验证轨迹"]), 1)

    def test_first_token_frequencies_recover_target_with_fixed_seeds(self):
        draft = [[0.8, 0.2, 0]] * 3
        target = [[0.2, 0.5, 0.3]] * 3
        trials = 5000
        counts = Counter(speculative_decoding(draft, target, 0, 2, seed)["本轮输出"][0]
                         for seed in range(trials))
        for token, expected in enumerate(target[0]):
            self.assertAlmostEqual(counts[token] / trials, expected, delta=0.03)

    def test_reject_invalid_models_and_controls(self):
        sample = LESSONS["speculative-decoding"].meta["sample"]
        for changes in [
            {"draft": []}, {"target": [[1, 0]] * 2}, {"target": [[0.1, 0.2, 0.3]] * 3},
            {"draft": [[1, 1, -1]] * 3}, {"draft": [[0.5, 0.5]] * 3},
            {"draft": [[1, 0, False]] * 3}, {"target": [[1, 0, float("nan")]] * 3},
            {"previous": -1}, {"previous": 3}, {"lookahead": 0}, {"lookahead": 17},
            {"seed": True}, {"seed": 2**32},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                speculative_decoding(**(sample | changes))


class InferenceLessonTest(unittest.TestCase):
    def test_defaults_pass_through_registry(self):
        for slug in ("online-attention", "gqa-forward", "speculative-decoding"):
            with self.subTest(slug=slug):
                self.assertTrue(execute(slug, LESSONS[slug].meta["sample"])["passed"])


if __name__ == "__main__":
    unittest.main()
