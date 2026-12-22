"""Reference calculations are always tested. Optional CPU backends run when installed."""
from importlib.util import find_spec
from concurrent.futures import ThreadPoolExecutor
import json
import math
import random
import subprocess
import unittest
from unittest.mock import MagicMock, patch

import neural_lab as lab
from registry import LESSONS, execute


class NeuralTests(unittest.TestCase):
    def test_defaults_have_no_optional_imports_or_workers(self):
        with patch("neural_lab.subprocess.run") as worker:
            for slug in ["neural-retrieval", "lora-train", "dpo-train", "tiny-lm"]:
                sample = LESSONS[slug].meta["sample"]
                result = execute(slug, sample)
                self.assertTrue(result["passed"])
                self.assertIn("Python", result["output"]["后端"])
            worker.assert_not_called()

    def test_cutoff_precedes_reranking(self):
        query = "连接池 借出 未还"
        one = lab.neural_search("python", query, 1)
        three = lab.neural_search("python", query, 3)
        self.assertEqual(one["重排"][0]["id"], 1)
        self.assertEqual(three["重排"][0]["id"], 2)
        self.assertCountEqual([r["id"] for r in three["召回"]], [r["id"] for r in three["重排"]])
        for row in three["召回"]:
            self.assertLessEqual(row["分数"], 1.)

    def test_uses_holdout_labels_and_keeps_initial_policy_fixed(self):
        state = random.getstate()
        for rank in [1, 2, 3]:
            out = lab.train_lora("python", rank, 60)
            self.assertTrue(out["主干冻结"])
            self.assertEqual(out["训练参数"], rank * 18)
            self.assertLess(out["最终损失"], out["初始损失"])
            self.assertEqual(out["训练前验证"]["正确数"], 0)
        self.assertEqual(random.getstate(), state)

    def test_flipping_preference_optimizes_the_wrong_objective(self):
        right, wrong = [lab.train_dpo("python", 60, .5, flip) for flip in (False, True)]
        for run in (right, wrong):
            self.assertAlmostEqual(run["初始损失"], math.log(2))
            self.assertLess(run["最终损失"], .1)
            self.assertTrue(run["主干冻结"])
        self.assertEqual(right["验证目标"], wrong["验证目标"])
        key = "目标相对通用动作的平均分差"
        self.assertGreater(right["训练后验证"][key], 0)
        self.assertLess(wrong["训练后验证"][key], 0)

    def test_web_inputs_cannot_select_model_paths_or_launch_unbounded_jobs(self):
        with patch("neural_lab.subprocess.run") as worker:
            for func, args in [
                (lab.neural_search, ("pretrained", "连接池", 3)),
                (lab.neural_search, ("torch", "连接池", True)),
                (lab.neural_search, ("torch", "连接池 " * 13, 2)),
                (lab.neural_search, ("torch", "unseen", 3)),
                (lab.train_lora, ("torch", 0, 1)),
                (lab.train_lora, ("torch", 1, 101)),
                (lab.train_dpo, ("torch", 10, float("nan"), False)),
                (lab.train_dpo, ("torch", 10, .5, 1)),
            ]:
                with self.assertRaises(ValueError):
                    func(*args)
            worker.assert_not_called()

    def test_worker_availability_busy_and_timeout(self):
        with patch("neural_lab.find_spec", return_value=None):
            with self.assertRaisesRegex(ValueError, "NEURAL.md"):
                lab.train_lora("torch", 1, 5)
        with patch("neural_lab.find_spec", return_value=True), patch("neural_lab.subprocess.run") as run:
            with lab._TRAINING:
                with self.assertRaisesRegex(ValueError, "稍后重试"):
                    lab.train_lora("torch", 1, 5)
            run.assert_not_called()
            run.side_effect = subprocess.TimeoutExpired("worker", 60)
            with self.assertRaisesRegex(ValueError, "已停止"):
                lab.train_lora("torch", 1, 5)
            run.side_effect = None
            run.return_value = subprocess.CompletedProcess([], 0, json.dumps({"ok": True}))
            self.assertEqual(lab.train_lora("torch", 1, 5), {"ok": True})
            self.assertEqual(json.loads(run.call_args.kwargs["input"]), ["lora", [1, 5, 1., False]])

    def test_retrieval_backpressure_and_crash_recovery(self):
        worker = lab.RetrievalWorker()
        self.addCleanup(worker.close)
        with worker.slots, worker.slots, worker.slots, worker.slots:
            with self.assertRaisesRegex(ValueError, "队列已满"):
                worker.request("连接池", 2)
        first, second = MagicMock(), MagicMock()
        first.stdout.readline.return_value = ""
        second.stdout.readline.return_value = '{"valid":true}'
        with patch.object(lab, "find_spec", return_value=True), \
                patch.object(subprocess, "Popen", side_effect=[first, second]) as spawn:
            with lab._TRAINING, self.assertRaisesRegex(ValueError, "训练正在运行"):
                worker.request("连接池", 2)
            with self.assertRaisesRegex(ValueError, "下次查询将重启"):
                worker.request("连接池", 2)
            self.assertIsNone(worker.process)
            self.assertEqual(worker.request("身份", 2), {"valid": True})
            self.assertEqual(spawn.call_count, 2)
            worker.close()
            worker.close()
            for child in (first, second):
                child.stdin.close.assert_called_once()
                child.stdout.close.assert_called_once()

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch CPU dependency")
    def test_autograd_matches_independent_manual_gradient_steps(self):
        import torch

        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        for params in [("lora", 3, 60, 1., False), ("dpo", 2, 25, .5, False), ("dpo", 2, 25, 1., True)]:
            with self.subTest(params=params):
                expected = lab._python_adapter(*params)
                actual = lab._torch_adapter(*params)
                self.assertTrue(actual["主干冻结"])
                self.assertEqual(actual["损失轨迹"], expected["损失轨迹"])
                self.assertEqual(actual["训练后验证"], expected["训练后验证"])

    @unittest.skipUnless(find_spec("torch") and find_spec("qdrant_client"), "Optional CPU and Qdrant")
    def test_cpu_cross_encoder_with_local_qdrant(self):
        lab.close_retrieval()
        self.addCleanup(lab.close_retrieval)
        result = lab.neural_search("torch", "连接池 借出 未还", 3)
        self.assertIn("Qdrant", result["后端"])
        self.assertEqual(result["训练"]["训练对数"], 72)
        self.assertTrue(math.isfinite(result["训练"]["配对训练损失"]))
        self.assertEqual(len(result["召回"]), 3)
        self.assertCountEqual([d["id"] for d in result["召回"]], [d["id"] for d in result["重排"]])
        self.assertEqual(result["重排"], sorted(result["重排"], key=lambda d: -d["分数"]))
        self.assertFalse(result["服务"]["本次复用"])
        self.assertGreater(result["服务"]["训练毫秒"], 0)
        child = lab._retrieval.process
        queries = ["身份 令牌 过期", "连接池 借出 未还", "网络 连接 拒绝"]
        with ThreadPoolExecutor(max_workers=3) as pool:
            hot = list(pool.map(lambda q: lab.neural_search("torch", q, 3), queries))
        self.assertIs(lab._retrieval.process, child)
        self.assertEqual(hot[1]["重排"], result["重排"])
        self.assertEqual(hot[1]["召回"], result["召回"])
        self.assertEqual([r["重排"][0]["id"] for r in hot], [5, 2, 4])
        for row in hot:
            self.assertTrue(row["服务"]["本次复用"])
            self.assertEqual(row["服务"]["训练毫秒"], 0)
            self.assertEqual(row["服务"]["建库毫秒"], 0)
        lab.close_retrieval()
        self.assertIsNotNone(child.poll())


if __name__ == "__main__":
    unittest.main()
