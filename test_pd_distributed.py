"""Protocol checks run offline. Set LAB_TEST_GLOO=1 to run the two-process test too."""
from importlib.util import find_spec
import json
import os
import unittest
from unittest.mock import patch

import pd_distributed as gloo
import pd_lab as pd
from registry import LESSONS


SAMPLE = LESSONS["pd-split"].meta["sample"]


class DistributedKVTest(unittest.TestCase):
    def check_report(self, report):
        self.assertTrue(report["equivalent"])
        self.assertEqual(report["max_error"], 0)
        self.assertEqual(report["full_kv_bytes"], 896)
        self.assertEqual(report["sent_kv_bytes"], 704)
        self.assertEqual([r["reused_tokens"] for r in report["rows"]], [0, 3, 0])
        self.assertEqual([r["prefill_hits"] for r in report["rows"]], [0, 3, 0])
        self.assertTrue(all(r["frame_bytes"] > r["kv_bytes"] for r in report["rows"]))

    def test_wire_contract_without_optional_dependencies(self):
        cache = pd.PrefixCache(SAMPLE["prefill_capacity"])
        with patch.object(gloo, "send") as send, patch.object(gloo, "receive") as receive:
            receive.side_effect = lambda peer: pd.encode_frame(json.loads(send.call_args.args[0]), cache, "none")
            self.check_report(gloo.generate(SAMPLE))
            self.assertEqual(send.call_count, 3)
            self.assertEqual(receive.call_count, 3)

    def test_prefill_rejects_wrong_tenant_before_send(self):
        wrong = [0, pd._MODEL, "B", SAMPLE["requests"][0][1], 0]
        with patch.object(gloo, "send") as send, patch.object(gloo, "receive", return_value=json.dumps(wrong)):
            with self.assertRaises(ValueError):
                gloo.serve(SAMPLE)
            send.assert_not_called()

    @unittest.skipUnless(os.getenv("LAB_TEST_GLOO") == "1" and find_spec("torch"),
                         "Set LAB_TEST_GLOO=1 with PyTorch Gloo for the integration run")
    def test_two_process(self):
        self.check_report(gloo.run())


if __name__ == "__main__":
    unittest.main()
