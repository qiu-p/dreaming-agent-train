"""Native Mini SWE in an independent readonly tool volume inside a task container.

Opt in using SKILL_RSI_TEST_LIBRARIAN_TASK_IMAGE, SKILL_RSI_TEST_MINI_SWE_TOOL_IMAGE,
and SKILL_RSI_LIBRARIAN_PYTHON. The policy is scripted; no GPU training is claimed.
"""

import importlib.util
import json
import os
import shlex
import subprocess
import unittest
from pathlib import Path

from test_librarian_docker import LibrarianDockerWorkflow


@unittest.skipUnless(
    os.environ.get("SKILL_RSI_TEST_LIBRARIAN_TASK_IMAGE")
    and os.environ.get("SKILL_RSI_TEST_MINI_SWE_TOOL_IMAGE")
    and os.environ.get("SKILL_RSI_LIBRARIAN_PYTHON")
    and importlib.util.find_spec("openenv"),
    "requires opt-in split Docker images and isolated grader",
)
class LibrarianSplitDockerTests(LibrarianDockerWorkflow, unittest.TestCase):
    def test_split_native_harness_uses_task_tools_and_cleans_up(self):
        task_image = os.environ["SKILL_RSI_TEST_LIBRARIAN_TASK_IMAGE"]
        tool_image = os.environ["SKILL_RSI_TEST_MINI_SWE_TOOL_IMAGE"]
        # The task environment provides Librarian; it has no installed Mini harness.
        subprocess.run(
            ["docker", "run", "--rm", "--network", "none", "--entrypoint", "python",
             task_image, "-c", "import importlib.util; "
             "assert importlib.util.find_spec('minisweagent') is None; "
             "import skill_rsi.benchmarks.librarian.runtime"],
            check=True, capture_output=True, text=True, timeout=60,
        )
        project = Path(__file__).resolve().parents[2]
        harness = json.loads((project / "examples/librarian/harness-runtime.json").read_text())
        harness["runtime"]["image"] = tool_image
        harness["runtime"]["pull_policy"] = "never"
        harness["args"] = ["--step-limit", "3"]
        # Native shell commands still use the task's Python; only the agent
        # interpreter is relocated. A readonly mount must reject even an explicit
        # attempted write, independently of the container user's permissions.
        probe = "\n".join([
            "import errno,sys",
            "assert sys.prefix == '/opt/mini-swe', sys.prefix",
            "import minisweagent",
            "try:",
            " open('/opt/mini-swe/.write-probe','w')",
            "except OSError as exc:",
            " assert exc.errno == errno.EROFS, exc",
            "else:",
            " raise AssertionError('runtime is writable')",
        ])
        prefix = "/opt/mini-swe/bin/python -c " + shlex.quote(probe)
        prefix += " && python -c " + shlex.quote("import sys; assert sys.prefix == '/usr/local'")
        result = self.assert_workflow(task_image, harness, prefix + " && ")
        self.assertEqual(result["receipt"]["reward"], 1)
        volumes = set()
        for attempt in result["batch"]["attempts"]:
            environment = json.loads((Path(attempt["path"]) / "environment.json").read_text())
            runtime = environment["harness_runtime"]
            self.assertTrue(runtime["read_only"])
            self.assertTrue(runtime["resolved_image_id"].startswith("sha256:"))
            self.assertTrue(environment["task_image"]["resolved_image_id"].startswith("sha256:"))
            self.assertNotEqual(runtime["resolved_image_id"], environment["task_image"]["resolved_image_id"])
            volumes.add(runtime["volume_name"])
            self.assertNotEqual(
                subprocess.run(["docker", "volume", "inspect", runtime["volume_name"]],
                               capture_output=True, check=False, timeout=30).returncode,
                0,
            )
        self.assertEqual(len(volumes), 2, "concurrent attempts must own separate volumes")


if __name__ == "__main__":
    unittest.main()
