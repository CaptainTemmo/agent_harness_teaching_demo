"""每个边界用例可直接运行：python -m unittest -v test_context_lab。"""

import unittest

import context_lab as lab


class ContextTests(unittest.TestCase):
    def test_selects_only_target_request(self):
        result = lab.assemble_context("B02", 100)
        self.assertEqual(result["入选行号"], [11])
        self.assertEqual(result["过滤的其他请求"], 4)
        self.assertEqual(lab.assemble_context("A17", 1)["证据"], [])

    def test_file_window_stays_in_bounds(self):
        result = lab.offload_log(rows=4, target_line=1, radius=10)
        self.assertEqual(result["引用"], "events.log#L1-L4")
        self.assertEqual(len(result["片段"]), 4)
        self.assertTrue(result["已清理"])
        with self.assertRaises(ValueError):
            lab.offload_log(rows=4, target_line=5, radius=1)

    def test_compaction_separates_hypothesis_and_observation(self):
        history = "事实|超时\n假设|连接泄漏\n调试|日志\n事实|超时\n待办|重试"
        result = lab.compact_history(history, 0)
        self.assertEqual(result["历史状态"]["事实"], ["超时"])
        self.assertEqual(result["历史状态"]["假设"], ["连接泄漏"])
        self.assertEqual(result["历史状态"]["待办"], ["重试"])
        self.assertEqual(result["近期原文"], [])
        self.assertEqual(result["省略记录数"], 2)
        self.assertEqual(lab.compact_history(history, 8)["近期原文"], history.splitlines())

    def test_token_limit_boundaries(self):
        self.assertEqual(lab.allocate_tokens(10, 3, 2, 2, 3)["策略"], "直接放入上下文")
        self.assertIn("外部存储", lab.allocate_tokens(10, 3, 2, 2, 4)["策略"])
        self.assertEqual(lab.allocate_tokens(10, 3, 7, 2, 1)["策略"], "先压缩历史")
        self.assertIn("缩减", lab.allocate_tokens(10, 10, 0, 2, 1)["策略"])
        with self.assertRaises(ValueError):
            lab.allocate_tokens(10, 1, 2, -1, 2)

    def test_disclosure_levels(self):
        catalog = lab.disclose_topic("网关", 1)["可见内容"]
        self.assertEqual(list(catalog), ["索引"])
        full = lab.disclose_topic("网关", 3)["可见内容"]
        self.assertIn("网关等待", full["示例"])
        with self.assertRaises(ValueError):
            lab.disclose_topic("../", 1)

    def test_position_experiment_controls_distractors(self):
        cases = lab.position_probe(8, 4)["位置对照"]
        self.assertTrue(all(case["首尾检索命中"] for case in cases))
        tokens = [sorted(case["完整输入"].split()) for case in cases]
        self.assertEqual(tokens[0], tokens[1])
        self.assertEqual(tokens[0], tokens[2])

    def test_cache_counts_only_consecutive_complete_blocks(self):
        result = lab.prefix_cache("甲 乙 丙 丁 戊", "甲 乙 丙 错 戊", 2)
        self.assertEqual(result["模拟复用词数"], 2)
        self.assertEqual(result["仍占窗口词数"], 5)
        self.assertEqual(lab.prefix_cache("甲 乙", "丙 乙", 1)["模拟复用词数"], 0)

    def test_truncation_can_be_reconstructed(self):
        original = "0123456789"
        self.assertFalse(lab.truncate_observation(original, 10)["已截断"])
        for limit in (3, 4, 5, 8, 9):
            result = lab.truncate_observation(original, limit)
            start, end = result["省略区间"]
            self.assertEqual(len(result["可见片段"]), limit)
            self.assertEqual(result["可见片段"].replace("…", original[start:end]), original)


class AlgorithmTests(unittest.TestCase):
    def test_causal_mask_and_stable_softmax(self):
        result = lab.scaled_attention([0, 0], 2)
        self.assertEqual(result["注意力权重"], [0.5, 0.5, 0.0])
        self.assertEqual(result["加权结果"], 15)
        self.assertEqual(lab.scaled_attention([1000, -1000], 3)["加权结果"], 10)
        with self.assertRaises(ValueError):
            lab.scaled_attention([float("nan"), 1], 1)

    def test_nucleus_threshold_and_draw(self):
        self.assertEqual(lab.nucleus_sampling(0.5, 0.99)["选中"], "查日志")
        self.assertEqual(lab.nucleus_sampling(0.51, 0.99)["选中"], "查源码")
        self.assertEqual(lab.nucleus_sampling(1, 0.99)["选中"], "完成")
        with self.assertRaises(ValueError):
            lab.nucleus_sampling(0, 0.1)
        with self.assertRaises(ValueError):
            lab.nucleus_sampling(0.5, 1)

    def test_zero_scale_preserves_frozen_output(self):
        result = lab.lora_forward([2, 3, 4, 5], 0)
        self.assertEqual(result["冻结层输出"], result["适配后输出"])
        with self.assertRaises(ValueError):
            lab.lora_forward([1, 2, 3], 1)


if __name__ == "__main__":
    unittest.main()
