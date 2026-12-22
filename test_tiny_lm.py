"""Causality, target alignment and real CPU updates in the optional language-model CLI."""
from importlib.util import find_spec
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional PyTorch dependency")
class TinyLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import tiny_lm

        cls.torch = torch
        cls.lm = tiny_lm
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())

    def test_mask_includes_first_response_and_eos_but_no_padding_or_prompt(self):
        chosen, brief = self.lm.examples()
        pairs = [chosen[1], brief[0]]
        x, target, mask = self.lm.batch(pairs)
        self.assertEqual(mask.sum(dim=1).tolist(), [5, 3])
        for i, (prompt, answer) in enumerate(pairs):
            self.assertEqual(target[i][mask[i]].tolist(), [self.lm.IDS[word] for word in answer])
            self.assertEqual(x[i][mask[i]][0].item(), self.lm.IDS[prompt[-1]])

    def test_future_tokens_do_not_change_previous_predictions(self):
        model = self.lm.TinyLM()
        x = self.lm.batch([self.lm.examples()[0][0]])[0]
        altered = x.clone()
        altered[0, -1] = self.lm.IDS["检查"]
        self.torch.testing.assert_close(model(x)[:, :-1], model(altered)[:, :-1])

    def test_train_freeze_reference_and_restore_adapter(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "adapter.pt"
            result = self.lm.run(path)
            self.assertTrue(result["主干冻结"])
            for key in ["预训练交叉熵", "SFT 交叉熵", "DPO 损失"]:
                self.assertLess(result[key]["最终"], result[key]["初始"])
            self.assertAlmostEqual(result["DPO 损失"]["初始"], math.log(2), places=6)
            gap = result["回答平均对数概率差"]
            self.assertGreater(gap["优化后"], gap["参考"])
            self.assertTrue(result["适配器"]["重载输出一致"])
            weights = self.torch.load(path, weights_only=True, map_location="cpu")
            self.assertEqual(set(weights), {"a", "b"})
            self.assertEqual(sum(t.numel() for t in weights.values()), result["LoRA 参数数"])


if __name__ == "__main__":
    unittest.main()
