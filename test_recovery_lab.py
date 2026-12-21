import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import recovery_lab as recovery
from models import MODELS


class RecoveryTests(unittest.TestCase):
    def test_delays_are_bounded_and_all_candidates_are_retried(self):
        result = recovery.network_recovery(3600, -1, 10, 5)
        self.assertEqual(result["state"], "waiting_network")
        for event in result["timeline"][:-1]:
            self.assertEqual([row["model"] for row in event["attempts"]], list(MODELS))
            self.assertLessEqual(event["cap"] / 2, event["sampled_delay"])
            self.assertLessEqual(event["sampled_delay"], event["cap"])
            self.assertLessEqual(event["cap"], 30)

    def test_false_online_signal_does_not_commit(self):
        result = recovery.network_recovery(5, 1, 6, 7)
        self.assertEqual(result["timeline"][1]["trigger"], "online_probe")
        self.assertEqual(result["timeline"][1]["attempts"][0]["result"], "offline")
        self.assertGreaterEqual(result["elapsed"], 5)
        self.assertEqual(result["state"], "recovered")

    def test_no_outage(self):
        result = recovery.network_recovery(0, -1, 1, 7)
        self.assertEqual(result["elapsed"], 0)
        self.assertEqual(len(result["timeline"][0]["attempts"]), 1)

    def test_pause_only_at_boundary(self):
        result = recovery.pause_resume(["pause", "pause", "checkpoint", "checkpoint"])
        self.assertEqual(result["trace"][0]["state"], "pausing")
        self.assertEqual(result["state"], "paused")
        self.assertEqual(result["handoffs"], ["scout"])
        self.assertEqual(result["next_role"], "analyze")

    def test_resume_withdraws_pending_pause(self):
        result = recovery.pause_resume(["pause", "resume", "checkpoint"])
        self.assertEqual(result["state"], "running")
        self.assertEqual(result["handoffs"], ["scout"])

    def test_cancel_is_terminal(self):
        for actions in [["pause", "checkpoint", "cancel"], ["cancel", "checkpoint"]]:
            result = recovery.pause_resume(actions + ["resume", "checkpoint"])
            self.assertEqual(result["state"], "cancelled")
            self.assertEqual(result["handoffs"], ["scout"])
            self.assertIsNone(result["next_role"])

    def test_crash_windows(self):
        for phase, expected in [("before_publish", 1), ("after_publish", 2),
                                ("after_commit", 2), ("corrupt", 1)]:
            with self.subTest(phase=phase):
                result = recovery.crash_recovery(phase, False, False)
                self.assertEqual(result["verified_cursor"], expected)
                self.assertEqual(result["replayed"], ["scout", "analyze", "review"][expected:])
                self.assertEqual(result["state"], "completed")

    def test_cloud_recovery_needs_credentials(self):
        blocked = recovery.crash_recovery("after_publish", True, False)
        self.assertEqual(blocked["state"], "awaiting_key")
        self.assertEqual(blocked["replayed"], [])
        continued = recovery.crash_recovery("after_publish", True, True)
        self.assertEqual(continued["replayed"], ["review"])

    def test_old_input_invalidates_subsequent_handoffs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            recovery._publish(root / "scout.json", recovery._handoff("scout", "old-input"))
            self.assertEqual(recovery._load_prefix(root, ["scout"]), (0, "demo-v1"))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            recovery.network_recovery(0, -1, 1_000_000, 0)
        with self.assertRaises(ValueError):
            recovery.pause_resume(["invalid"])
        with self.assertRaises(ValueError):
            recovery.crash_recovery("unknown", False, False)
