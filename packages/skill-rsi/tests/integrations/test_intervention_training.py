"""Original Uni-Agent task runner + Skill_RSI interventions and private rewards.

The native CLI and model responses are synthetic; actual registration, callbacks,
policy runtime, task bridge, Docker transport and private grading are exercised.
"""

import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

AVAILABLE = importlib.util.find_spec("uni_agent") is not None
_fixture_path = Path(__file__).resolve().parents[1] / "rollout/test_episode_composition.py"
_spec = importlib.util.spec_from_file_location("_intervention_fixtures", _fixture_path)
fixtures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixtures)


@unittest.skipUnless(AVAILABLE, "install selected Uni-Agent/VERL runtime")
class InterventionNativeTrainingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.public = self.root / "public"
        self.public.mkdir()
        private = self.root / "private"
        private.mkdir()
        (private / "memory.json").write_text('{"answer":"ok"}')
        (self.root / "tasks.json").write_text(
            json.dumps(
                [
                    {
                        "id": "memory",
                        "instruction": "Solve the public synthetic task",
                        "public_dir": "public",
                    },
                ]
            )
        )
        self.solver = fixtures.server(self, "solver")
        self.policy = fixtures.server(self, "policy")

    async def execute(self, *, docker=False, acknowledge=True):
        from skill_rsi.integrations.uni_agent import export_task_configs, run_task
        from skill_rsi.rollout.suites import freeze_suite
        from uni_agent.gateway.session import SessionHandle

        python = "python" if docker else sys.executable
        fixed_url = f"http://127.0.0.1:{self.solver.server_port}/v1"
        harness = fixtures.intervention_harness(
            self.root, self.public, python, target="memory_policy", solver_url=fixed_url
        )
        harness["command"] = [python, "actor.py"]
        if not acknowledge:
            actor = self.public / "actor.py"
            actor.write_text(
                actor.read_text().replace(
                    "if os.environ.get('SKILL_RSI_TRAIN_TARGET') == 'memory_policy':", "if False:"
                )
            )
        execution = (
            {"kind": "docker", "image": os.environ["SKILL_RSI_TEST_DOCKER_IMAGE"], "network": "bridge"}
            if docker
            else {"kind": "local"}
        )
        manifest = freeze_suite(
            {
                "kind": "manifest",
                "manifest": "tasks.json",
                "evaluator": {
                    "kind": "json_exact",
                    "expected_dir": "private",
                    "output": "result.json",
                },
            },
            self.root,
            self.root / "frozen",
            execution=execution,
        )
        config = export_task_configs(manifest, harness=harness, output_root=self.root / "episodes")[0]
        session = SessionHandle(
            "memory-training",
            base_url=f"http://127.0.0.1:{self.policy.server_port}/sessions/memory-training/v1",
        )
        with patch.dict(
            os.environ, {"SYNTHETIC_SOLVER_KEY": "solver-secret", "PRIVATE_VERIFIER_KEY": "hidden-grader-key"}
        ):
            return await run_task(
                session=session,
                tools_kwargs={"task": config},
                raw_prompt=config["prompt"],
                model_name="trained-memory-model",
                api_key="policy-session-secret",
            )

    async def test_memory_policy_uses_native_session_and_private_reward(self):
        result = await self.execute()
        self.assertEqual(result.reward, 1)
        receipt = json.loads(Path(result.extra_info["skill_rsi"]["receipt"]).read_text())
        self.assertEqual(receipt["status"], "completed")
        intervention = receipt["intervention"]
        self.assertEqual(intervention["train_target"], "memory_policy")
        self.assertEqual(intervention["delivery_requirement"], "confirmed")
        self.assertTrue(intervention["verified"])
        self.assertEqual(len(self.policy.calls), 1)
        self.assertEqual(self.policy.calls[0]["path"], "/sessions/memory-training/v1/chat/completions")
        self.assertEqual(self.policy.calls[0]["body"]["model"], "trained-memory-model")
        self.assertEqual(self.policy.calls[0]["authorization"], "Bearer policy-session-secret")
        self.assertEqual(len(self.solver.calls), 1)
        self.assertEqual(self.solver.calls[0]["body"]["model"], "fixed-solver")
        self.assertEqual(self.solver.calls[0]["authorization"], "Bearer solver-secret")
        self.assertIn("Skill RSI", self.solver.calls[0]["body"]["messages"][0]["content"])
        serialized = json.dumps(receipt)
        for secret in ("policy-session-secret", "solver-secret", "hidden-grader-key"):
            self.assertNotIn(secret, serialized)
        self.assertEqual(receipt["capture_owner"], "uni_agent_gateway")
        self.assertEqual(intervention["cleanup_status"], "completed")

    async def test_unconfirmed_memory_action_is_rejected_before_private_grading(self):
        from skill_rsi.integrations.uni_agent import SuiteExecutionError

        with self.assertRaises(SuiteExecutionError):
            await self.execute(acknowledge=False)
        episode = next((self.root / "episodes").iterdir())
        receipt = json.loads((episode / "receipt.json").read_text())
        intervention = json.loads((episode / "intervention.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertIsNone(receipt["reward"])
        self.assertFalse((episode / "score.json").exists())
        self.assertTrue(
            any(reason.startswith("policy_delivery_unconfirmed:") for reason in intervention["problems"])
        )
        self.assertEqual(
            intervention["returncode"], 0, "successful CLI is insufficient for intervention validity"
        )
        self.assertEqual(intervention["cleanup_status"], "completed")

    @unittest.skipUnless(os.environ.get("SKILL_RSI_TEST_DOCKER_IMAGE"), "enable real Docker")
    async def test_native_training_docker_runs_policy_callbacks_and_cleans_resources(self):
        result = await self.execute(docker=True)
        self.assertEqual(result.reward, 1)
        receipt = json.loads(Path(result.extra_info["skill_rsi"]["receipt"]).read_text())
        self.assertEqual(receipt["intervention"]["model_calls"][0]["status"], "completed")
        self.assertEqual(len(self.policy.calls), 1)
        self.assertEqual(len(self.solver.calls), 1)
        self.assertTrue(self.policy.calls[0]["operation_key"])
        self.assertEqual(self.policy.calls[0]["path"], "/sessions/memory-training/v1/chat/completions")
        environment = receipt["execution"]["environment"]
        self.assertEqual(environment["kind"], "docker")
        self.assertNotEqual(
            subprocess.run(
                ["docker", "inspect", environment["container_id"]], capture_output=True
            ).returncode,
            0,
        )
        episode = Path(result.extra_info["skill_rsi"]["receipt"]).parent
        self.assertFalse((episode / "artifacts/.claude").exists())
        self.assertTrue((episode / "score.json").exists())


if __name__ == "__main__":
    unittest.main()
