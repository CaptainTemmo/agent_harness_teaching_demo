"""Deterministic checks for the four training and serving lessons."""

import math
import unittest

from training import dpo_loss, group_advantages, kv_cache_size, sft_loss


class TrainingTests(unittest.TestCase):
    def test_shifted_targets_include_first_response_and_ignore_prompt(self):
        roles = ["system", "user", "assistant", "tool", "assistant", "padding"]
        output = sft_loss(roles, [0, 0.25, 0, 1, 0])
        self.assertEqual(output["目标掩码"], [0, 1, 0, 1, 0])
        self.assertAlmostEqual(output["平均损失"], math.log(2), places=6)
        self.assertEqual(output, sft_loss(roles, [1, 0.25, 1, 1, 1]))

    def test_sft_rejects_empty_supervision_or_invalid_probabilities(self):
        cases = [
            (["assistant", "user"], [1]), (["user", "assistant"], []),
            (["user", "assistant"], [0]), (["user", "assistant"], [True]),
            (["user", "assistant"], [1.5]), (["user", "assistant"], [float("nan")]),
        ]
        for roles, probs in cases:
            with self.subTest(roles=roles, probs=probs), self.assertRaises(ValueError):
                sft_loss(roles, probs)

    def test_dpo_reference_baseline_and_stable_extremes(self):
        same = dpo_loss(-1, -3, -1, -3, 0.1)
        self.assertAlmostEqual(same["DPO 损失"], math.log(2), places=6)
        self.assertGreater(dpo_loss(-1, -2, -1, -4, 1)["DPO 损失"], math.log(2))
        self.assertEqual(dpo_loss(-10000, 0, 0, 0, 1)["DPO 损失"], 10000)
        self.assertEqual(dpo_loss(0, -10000, 0, 0, 1)["DPO 损失"], 0)

    def test_dpo_rejects_invalid_log_probabilities_and_temperature(self):
        for logp, beta in [(1, 1), (0, 0), (0, -1), (float("-inf"), 1)]:
            with self.subTest(logp=logp, beta=beta), self.assertRaises(ValueError):
                dpo_loss(logp, 0, 0, 0, beta)

    def test_grpo_constant_groups_and_translation(self):
        result = group_advantages([0.1, 0.1, 0.1], 1e-6)
        self.assertFalse(result["有相对奖励差异"])
        self.assertEqual(result["组内优势"], [0, 0, 0])
        centered = group_advantages([-2, 0, 2], 1e-6)["组内优势"]
        self.assertEqual(sum(centered), 0)
        self.assertEqual(centered, group_advantages([1, 3, 5], 1e-6)["组内优势"])

    def test_grpo_rejects_missing_groups_and_bad_stabilizer(self):
        for rewards, epsilon in [([0], 1e-6), ([0, "1"], 1e-6), ([1, 1], 0)]:
            with self.subTest(rewards=rewards, epsilon=epsilon), self.assertRaises(ValueError):
                group_advantages(rewards, epsilon)

    def test_gqa_memory_scales_with_head_count_and_sequence_size(self):
        for heads, mode, gib in [(1, "MQA", 0.25), (8, "GQA", 2), (32, "MHA", 8)]:
            with self.subTest(heads=heads):
                result = kv_cache_size(32, 32, heads, 128, 4, 4096, 2)
                self.assertEqual(result["注意力类型"], mode)
                self.assertEqual(result["KV 缓存 GiB"], gib)
                self.assertEqual(result["MHA 对照 GiB"], 8)
                self.assertEqual(kv_cache_size(32, 32, heads, 128, 4, 8192, 2)["KV 缓存 GiB"], gib * 2)

    def test_kv_rejects_invalid_groups_and_dtype(self):
        for heads, width in [(0, 1), (3, 2), (64, 4), (8, 3), (True, 2)]:
            with self.subTest(heads=heads, width=width), self.assertRaises(ValueError):
                kv_cache_size(32, 32, heads, 128, 4, 4096, width)


if __name__ == "__main__":
    unittest.main()
