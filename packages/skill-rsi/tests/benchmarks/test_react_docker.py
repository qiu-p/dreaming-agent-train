"""Pinned ReAct in a tool volume; real task/CLI/reward with a scripted policy."""

import importlib.util
import json
import os
import subprocess
import unittest
from pathlib import Path

from test_librarian_docker import LibrarianDockerWorkflow


@unittest.skipUnless(
    os.environ.get("SKILL_RSI_TEST_LIBRARIAN_TASK_IMAGE")
    and os.environ.get("SKILL_RSI_TEST_REACT_TOOL_IMAGE")
    and os.environ.get("SKILL_RSI_LIBRARIAN_PYTHON")
    and importlib.util.find_spec("openenv"),
    "requires opt-in task/ReAct tool images and isolated grader",
)
class ReActDockerTests(LibrarianDockerWorkflow, unittest.TestCase):
    def exercise(self, steps):
        image = os.environ["SKILL_RSI_TEST_LIBRARIAN_TASK_IMAGE"]
        harness = {
            "name": "custom", "id": "react",
            "version": "uni-agent@77591814f1412450ed65bfa9c757a2acd576fc08",
            "command": ["/opt/react/bin/python", "/opt/react/runner.py"],
            "args": ["--max-steps", str(steps)],
            "runtime": {
                "image": os.environ["SKILL_RSI_TEST_REACT_TOOL_IMAGE"],
                "source_path": "/opt/react", "mount_path": "/opt/react",
                "mode": "volume", "pull_policy": "never",
            },
        }
        result = self.assert_workflow(image, harness, tool_name="shell", calls=min(steps, 2))
        volumes = set()
        for attempt in result["batch"]["attempts"]:
            receipt = json.loads((Path(attempt["path"]) / "receipt.json").read_text())
            outcome = receipt["execution"]["harness_result"]
            self.assertEqual(outcome["finished"], steps > 1)
            self.assertEqual(outcome["info"]["steps"], min(steps, 2))
            self.assertNotIn("error", outcome["info"])
            self.assertEqual(receipt["execution"]["returncode"], 0)
            self.assertTrue(receipt["trainable"])
            runtime = receipt["environment"]["harness_runtime"]
            self.assertTrue(runtime["read_only"])
            volumes.add(runtime["volume_name"])
            self.assertNotEqual(
                subprocess.run(["docker", "volume", "inspect", runtime["volume_name"]],
                               capture_output=True, check=False, timeout=30).returncode,
                0,
            )
        self.assertEqual(len(volumes), 2)

    def test_native_loop_completes_and_private_verifier_scores(self):
        self.exercise(3)

    def test_step_budget_exhaustion_is_a_scored_unfinished_attempt(self):
        self.exercise(1)


if __name__ == "__main__":
    unittest.main()
