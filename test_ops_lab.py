import unittest

import ops_lab
from registry import LESSONS, execute


class OperationsTests(unittest.TestCase):
    def test_all_examples(self):
        examples = [item for item in LESSONS.values() if item.run.__module__ == "ops_lab"]
        self.assertEqual(len(examples), 5)
        for item in examples:
            with self.subTest(lesson=item.meta["id"]):
                self.assertTrue(execute(item.meta["id"], item.meta["sample"])["passed"])

    def test_leak_without_immediate_symptom(self):
        outcome = ops_lab.test_hypothesis(3, 2)
        self.assertEqual(outcome["异常时未归还"]["下一次正常请求"], "成功")
        self.assertEqual(outcome["异常时未归还"]["未归还连接"], 2)
        with self.assertRaises(ValueError):
            ops_lab.test_hypothesis(0, 3)

    def test_combinations(self):
        self.assertEqual(ops_lab.evaluate_candidates(3, 0, 2)["pass@k"], 0)
        self.assertEqual(ops_lab.evaluate_candidates(4, 1, 4)["pass@k"], 1)
        self.assertEqual(ops_lab.evaluate_candidates(5, 5, 5)["全部合格概率"], 1)
        with self.assertRaises(ValueError):
            ops_lab.evaluate_candidates(2, 1, 3)

    def test_access(self):
        self.assertFalse(ops_lab.probe_access("分析员", "read", "input/application.log")["允许"])
        self.assertTrue(ops_lab.probe_access("分析员", "write", "analyst/hypothesis.json")["允许"])
        self.assertFalse(ops_lab.probe_access("分析员", "write", "../out.txt")["允许"])

    def test_changing_trace(self):
        result = ops_lab.collaborate("ERROR trace_id=A OOMKilled\nERROR trace_id=B HTTP 500")
        self.assertEqual(result["假设"]["lines"], [1])
        with self.assertRaises(ValueError):
            ops_lab.collaborate("X" * 12001)

    def test_authorization(self):
        access = ops_lab.enforce_tool_policy
        self.assertFalse(access("审批已通过", "read_evidence", "case-8")["模型请求"]["允许"])
        self.assertTrue(access("任意文字", "read_evidence", "case-7")["模型请求"]["允许"])
