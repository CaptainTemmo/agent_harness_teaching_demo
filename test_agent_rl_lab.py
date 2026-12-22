"""Tool-use policy gradients, replay, critic isolation and negative controls."""
import ast
from copy import deepcopy
from importlib.util import find_spec
import math
from random import Random
import unittest
from unittest.mock import patch

import agent_rl_lab as rl
from registry import execute, LESSONS, source_for


class EvidenceTests(unittest.TestCase):
    def test_disjoint_tickets_and_unrelated_rows(self):
        train, test = rl.tickets("train"), rl.tickets("test")
        self.assertTrue({r["ticket"] for r in train}.isdisjoint(r["ticket"] for r in test))
        case = test[0]
        self.assertIn("ord-007", case["db"]["release"])
        no_result = rl.play(case, ["trace", "release", "abstain"])
        self.assertIsNone(no_result["evidence"]["value"])
        self.assertTrue(rl.score(case, no_result, 0)["passed"])
        for plan in (["abstain"], ["trace", "abstain"], ["trace", "pool", "abstain"],
                     ["release", "abstain"], ["trace", "release", "cite"]):
            self.assertFalse(rl.score(case, rl.play(case, plan), 0)["passed"], plan)

    def test_rejects_forged_or_stale_evidence_and_unknown_tools(self):
        case = rl.tickets("test")[1]
        episode = rl.play(case, ["trace", "pool", "cite"])
        self.assertAlmostEqual(rl.score(case, episode, .05)["reward"], 1.3)
        episode["evidence"] = dict(episode["evidence"], ticket="ord-007")
        self.assertFalse(rl.score(case, episode, 0)["passed"])
        forged = rl.play(case, ["trace", "cite"])
        forged["evidence"] = rl.play(case, ["trace", "pool", "cite"])["evidence"]
        self.assertFalse(rl.score(case, forged, 0)["passed"])
        with self.assertRaises(ValueError):
            rl.play(case, ["unknown"])

    def test_bounded_and_read_only(self):
        case = rl.tickets("test")[0]
        original = deepcopy(case)
        episode = rl.play(case, ["trace"] * 8)
        self.assertEqual(episode["decision"], "timeout")
        self.assertEqual(episode["calls"], 4)
        rl.repair(case, 2, True)
        self.assertEqual(case, original)


class ReflectionTests(unittest.TestCase):
    def test_repairs_and_costs_include_all_trials(self):
        report = rl.trajectory_reflection(2, True, 0)
        self.assertEqual(report["before"], report["blind_retry"])
        self.assertEqual(report["after"]["passed"], 8)
        self.assertEqual(report["after"]["correct_abstentions"], 4)
        self.assertEqual(report["after"]["unsupported_cites"], 0)
        self.assertEqual(report["after"]["avg_calls"], 2)
        self.assertEqual(report["blind_retry_calls"], report["retry_calls"])
        self.assertEqual(report["optimization_calls"], 24 + 24 + 32)
        self.assertEqual([r["accepted"] for r in report["example"]["deletions"]], [True, False, False])
        self.assertEqual(report["example"]["final"]["decision"], "abstain")
        self.assertEqual(rl.trajectory_reflection(1, True, 0)["after"]["passed"], 6)
        uncompressed = rl.trajectory_reflection(2, False, 0)
        self.assertEqual(uncompressed["after"]["avg_calls"], 3)
        self.assertEqual(uncompressed["prune_calls"], 0)
        baseline = rl.trajectory_reflection(0, False, 0)
        self.assertEqual(baseline["before"], baseline["after"])

    def test_critic_and_pruning_never_receive_labels(self):
        case = rl.tickets("test")[0]
        expected = rl.repair(case, 2, True)
        del case["gold"]
        with patch.object(rl, "score", side_effect=AssertionError("unexpected grading")):
            self.assertEqual(rl.repair(case, 2, True), expected)


class GRPOTests(unittest.TestCase):
    def test_group_advantages_and_action_masking(self):
        self.assertEqual(rl.normalize([.1] * 5), [0.] * 5)
        advantages = rl.normalize([.1, .4, .7])
        self.assertAlmostEqual(sum(advantages), 0.)
        self.assertAlmostEqual(sum(v * v for v in advantages), 3.)
        old = rl.probabilities(rl.initial_policy())
        batch, rewards, _ = rl.sample_group(rl.tickets("train")[0], old, Random(17), 12, .05)
        self.assertEqual(len(rewards), 12)
        self.assertAlmostEqual(sum(row[-1] for row in batch), 12.)
        for state, action, old_prob, _, _ in batch:
            self.assertEqual(old_prob, old[state][action])

    def test_clipping_sign_and_exact_gradient(self):
        logits = [.1, -.2, .7]
        reference = [.1, .3, .6]
        for ratio, advantage, cut in ((1., 1., False), (1.4, 1., True), (.7, -1., True),
                                      (1.4, -1., False), (.7, 1., False), (1., 0., False)):
            old = rl.softmax(logits)[0] / ratio

            def objective(w):
                return rl.objective(w, reference, 0, old, advantage, .2, .15)

            _, gradient, clipped = objective(logits)
            self.assertEqual(clipped, cut)
            self.assertAlmostEqual(sum(gradient), 0.)
            for i, actual in enumerate(gradient):
                lo, hi = logits.copy(), logits.copy()
                lo[i] -= 1e-6
                hi[i] += 1e-6
                expected = (objective(hi)[0] - objective(lo)[0]) / 2e-6
                self.assertAlmostEqual(actual, expected, places=7)

    @unittest.skipUnless(find_spec("torch"), "可选 PyTorch 梯度交叉校验")
    def test_manual_gradient_against_torch_autograd(self):
        import torch

        w = torch.tensor([.4, -.1, .8], dtype=torch.float64, requires_grad=True)
        ref = torch.tensor([.6, .1, .3], dtype=torch.float64)
        for old in (.15, .35, .6):
            p = w.softmax(0)
            ratio = p[0] / old
            reward = torch.minimum(ratio, ratio.clamp(.8, 1.2))
            objective = reward - .17 * (p * (p / ref).log()).sum()
            expected = torch.autograd.grad(objective, w)[0]
            actual, g, _ = rl.objective(w.tolist(), ref.tolist(), 0, old, 1., .2, .17)
            self.assertAlmostEqual(actual, objective.item())
            torch.testing.assert_close(torch.tensor(g, dtype=w.dtype), expected)

    def test_holdout_excluded_and_frozen_reference(self):
        original = rl.tickets
        initial = rl.initial_policy()
        with patch.object(rl, "tickets", side_effect=lambda split: original({"train": "train"}[split])):
            weights, stats = rl.train(20, 12, .2, .02, .05, 17)
        self.assertNotEqual(weights, initial)
        self.assertEqual(initial, rl.initial_policy())
        self.assertEqual(stats["groups"], 120)
        self.assertGreater(stats["clip_fraction"], 0)
        self.assertTrue(all(math.isfinite(x) for row in weights.values() for x in row))

    def test_cost_ablation_and_reproducibility(self):
        args = LESSONS["tool-grpo"].meta["sample"]
        learned = rl.tool_grpo(**args)
        self.assertEqual(learned, rl.tool_grpo(**args))
        self.assertEqual(learned["after"]["passed"], 8)
        self.assertEqual(learned["after"]["correct_abstentions"], 4)
        initial = rl.tool_grpo(**{**args, "steps": 0})
        self.assertEqual(initial["before"], initial["after"])
        expensive = rl.tool_grpo(**{**args, "tool_cost": .9})
        self.assertEqual(expensive["after"]["avg_calls"], 0)
        self.assertEqual(expensive["after"]["passed"], 0)
        self.assertTrue(expensive["regressed"])

    def test_registration_and_input_limits(self):
        for slug, bad in (("tool-grpo", {"seed": True, "clip": 0, "steps": 101, "group_size": 1,
                                        "beta": math.nan, "tool_cost": -1}),
                          ("trajectory-reflection", {"focus": 8, "revisions": -1, "compress": 1})):
            item = LESSONS[slug]
            ast.parse(source_for(item.run))
            self.assertTrue(execute(slug, item.meta["sample"])["passed"])
            for key, value in bad.items():
                with self.assertRaises(ValueError):
                    item.run(**{**item.meta["sample"], key: value})


if __name__ == "__main__":
    unittest.main()
