"""Completion metadata is optional and separate from sampled model trajectories."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from skill_rsi.rollout.harness import read_harness_result


class HarnessResultTests(unittest.TestCase):
    def test_only_explicit_final_footer_is_consumed_and_log_prefix_is_bounded(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(read_harness_result(root))
            result = {"schema": "skill-rsi.harness-result.v1", "finished": False, "info": {"steps": 1}}
            path = root / "stdout.log"
            path.write_text(json.dumps(result) + "\n")
            self.assertIsNone(read_harness_result(root))
            path.write_text(
                "ordinary log\n" * 20000 + "SKILL_RSI_HARNESS_RESULT " + json.dumps(result) + "\n"
            )
            self.assertEqual(read_harness_result(root), result)

    def test_invalid_explicit_completion_is_not_silently_treated_as_finished(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for value in (
                {"schema": "wrong", "finished": False, "info": {}},
                {"schema": "skill-rsi.harness-result.v1", "finished": 1, "info": {}},
                {"schema": "skill-rsi.harness-result.v1", "finished": True, "info": {"cost": float("nan")}},
            ):
                (root / "stdout.log").write_text("SKILL_RSI_HARNESS_RESULT " + json.dumps(value))
                with self.subTest(value=value), self.assertRaises(ValueError):
                    read_harness_result(root)
