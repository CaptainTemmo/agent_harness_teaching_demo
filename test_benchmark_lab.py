import json
import subprocess
import sys
import unittest
from pathlib import Path

import benchmark_lab as lab
from registry import LESSONS, execute


class BenchmarkTests(unittest.TestCase):
    def test_default_lessons_are_repeatable(self):
        for slug in ("rag-ablation", "rag-gate"):
            args = LESSONS[slug].meta["sample"]
            result = execute(slug, args)
            self.assertTrue(result["passed"])
            self.assertEqual(result, execute(slug, args))

    def test_labels_still_point_to_original_documents(self):
        docs = lab.retrieval_ablation(1, 60, "retry")["focus"]["documents"]
        self.assertEqual(docs, {
            1: "pool monitoring dashboard",
            2: "E42 database connection exhausted",
            3: "pool E42 retry started",
            4: "checkout HTTP 500",
            5: "authentication rejected",
        })

    def test_filter_applies_before_cutoff_and_preserves_order(self):
        result = lab.retrieval_ablation(1, 60, "retry")
        self.assertEqual(result["focus"]["required"], ["e42", "retry"])
        self.assertEqual(result["focus"]["rankings"]["fused"][:2], [2, 3])
        self.assertEqual(result["focus"]["rankings"]["guarded"], [3])
        self.assertNotIn("retry", result["failures"]["guarded"])
        self.assertEqual(lab._rank("E42", 60)["rankings"]["guarded"], [2, 3])

    def test_guard_compares_exact_words_and_no_answer_means_empty(self):
        self.assertEqual(lab._rank("连接 E4", 60)["rankings"]["guarded"], [])
        self.assertEqual(lab._rank('pool "re"', 60)["rankings"]["guarded"], [])
        result = lab.retrieval_ablation(1, 60, "missing_code")
        self.assertEqual(result["focus"]["gold"], [])
        self.assertTrue(result["focus"]["rankings"]["fused"])
        self.assertEqual(result["focus"]["rankings"]["guarded"], [])
        self.assertEqual(result["summary"]["guarded"]["false_positives"], 0)

    def test_more_slots_fix_truncation_but_do_not_recover_missing_candidates(self):
        one = lab.retrieval_ablation(1, 60, "bundle")
        two = lab.retrieval_ablation(2, 60, "bundle")
        self.assertEqual(one["failures"]["guarded"], {"bundle": "超过截断位置"})
        self.assertEqual(two["failures"]["guarded"], {})
        self.assertEqual(two["failures"]["dense"]["bundle"], "候选缺失")
        self.assertEqual(two["failures"]["sparse"]["auth"], "候选缺失")

    def test_average_gain_does_not_mask_regressions(self):
        report = lab.regression_gate("fused", 1, 0.5)
        self.assertGreater(report["candidate_success"], report["baseline_success"])
        self.assertTrue(report["checks"]["minimum_success"])
        self.assertEqual(report["regressed"], ["missing_code", "retry"])
        self.assertEqual(report["improved"], ["auth", "db", "order"])
        self.assertFalse(report["passed"])

    def test_gate_checks_absolute_floor_and_false_positives_independently(self):
        self.assertFalse(lab.regression_gate("guarded", 1, 1)["passed"])
        self.assertTrue(lab.regression_gate("guarded", 2, 1)["passed"])
        report = lab.regression_gate("sparse", 1, 0)
        self.assertEqual(report["regressed"], [])
        self.assertEqual(report["false_positives"], ["missing_status"])
        self.assertFalse(report["passed"])

    def test_invalid_parameters(self):
        for args in [(0, 60, "db"), (6, 1, "db"), (True, 60, "db"),
                     (2, 0, "db"), (1, 1, "typo"), (1, 1, [])]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                lab.retrieval_ablation(*args)
        for args in [("oops", 1, 0.1), ("fused", 0, 0.5), ("dense", 1, -1),
                     ("guarded", 1, float("nan")), ("dense", 1, True)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                lab.regression_gate(*args)

    def test_cli_json_and_exit_codes(self):
        for flags, code in [([], 0), (["--candidate", "fused"], 1),
                            (["--min-success", "1", "--top-k", "2"], 0),
                            (["--min-success", "nan"], 2)]:
            with self.subTest(flags=flags):
                task = subprocess.run([sys.executable, "-X", "utf8", "-m", "benchmark_lab", *flags],
                                      cwd=Path(__file__).resolve().parent, capture_output=True,
                                      encoding="utf-8", timeout=15)
                self.assertEqual(task.returncode, code, task.stderr)
                if code != 2:
                    self.assertIs(json.loads(task.stdout)["passed"], code == 0)


if __name__ == "__main__":
    unittest.main()
