"""Optional PyTorch numerical and benchmark integrity checks."""
from importlib.util import find_spec
from statistics import median
import unittest
from unittest.mock import patch

import sdpa_bench as lab


@unittest.skipUnless(find_spec("torch"), "PyTorch 未安装")
class SDPABenchTests(unittest.TestCase):
    def test_shared_inputs_and_timings(self):
        import torch
        threads = torch.get_num_threads()
        rng = torch.get_rng_state()
        result = lab.benchmark(length=31, heads=2, width=8, warmup=1, repeats=3)
        self.assertEqual(torch.get_num_threads(), threads)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(result["shape"], [1, 2, 31, 8])
        self.assertLess(result["max_abs_error"], result["atol"])
        self.assertGreater(result["explicit_over_sdpa"], 0)
        for name, values in result["samples_ms"].items():
            self.assertEqual(len(values), 3)
            self.assertGreater(min(values), 0)
            self.assertEqual(result["median_ms"][name], median(values))

    def test_causal_excludes_future_and_includes_self(self):
        import torch
        x = torch.zeros(1, 1, 3, 1)
        value = torch.tensor([1., 3., 8.]).view_as(x)
        mask = torch.ones(3, 3, dtype=torch.bool).triu_(1)
        result = lab.explicit_attention(x, x, value, mask)
        torch.testing.assert_close(result.flatten(), torch.tensor([1., 2., 4.]))

    def test_mismatch_stops_before_timing_and_restores_threads(self):
        import torch
        threads = torch.get_num_threads()
        with patch.object(lab, "explicit_attention", side_effect=lambda q, *_: q * 0 + 99):
            with self.assertRaises(AssertionError):
                lab.benchmark(length=8)
        self.assertEqual(torch.get_num_threads(), threads)

    def test_invalid_args_and_unavailable_cuda(self):
        for params in ({"length": 4096}, {"heads": 0}, {"threads": True},
                       {"repeats": -1}, {"device": "other"}):
            with self.assertRaises(ValueError):
                lab.benchmark(**params)
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                lab.benchmark(device="cuda")
