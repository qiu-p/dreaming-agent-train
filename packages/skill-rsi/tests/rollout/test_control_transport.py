"""Framework controls have a separate byte budget from task artifacts."""

import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from skill_rsi.rollout.execution import ExecutionSpec, create_executor


class ControlTransportTests(unittest.TestCase):
    def test_control_transport_does_not_consume_the_tasks_public_artifact_budget(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            workspace = root / "workspace"
            workspace.mkdir()
            control = root / "intervention-control"
            control.mkdir()
            (control / "entry.py").write_bytes(b"a" * 4096)
            executor = create_executor(
                ExecutionSpec(kind="docker", image="unused:test", max_artifact_bytes=1024),
                workspace=workspace,
                root=root,
            )
            transferred = {}

            def capture(archive, destination):
                archive.seek(0)
                with tarfile.open(fileobj=archive, mode="r:") as packed:
                    transferred["data"] = packed.extractfile("skill-rsi-control/entry.py").read()
                transferred["destination"] = destination

            try:
                with patch.object(executor, "_upload", side_effect=capture) as upload:
                    executor._stage_control(control)
                    upload.assert_called_once()
                self.assertEqual(transferred, {"destination": "/tmp", "data": b"a" * 4096})
                (workspace / "too-large.txt").write_bytes(b"b" * 2048)
                with self.assertRaisesRegex(ValueError, "public workspace exceeds"):
                    executor._upload_workspace()
            finally:
                executor.close()


if __name__ == "__main__":
    unittest.main()
