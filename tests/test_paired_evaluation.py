import json
import sys

import pytest

from dreaming_agent_train.evaluation import paired_seed
from dreaming_agent_train.reporting import compare


def test_paired_results_match_by_task_and_reject_seed_drift(tmp_path):
    journals = []
    for i, model in enumerate(("base", "tuned")):
        header = {
            "kind": "run",
            "schema_version": 2,
            "plan_digest": "frozen",
            "seed_namespace": "test",
            "cells": {"fixed": {"task_id": "a", "revision": 1, "harness": "a"}},
            "repeats": 3,
            "checkpoint_id": model,
        }
        rows = [header]
        for repeat in (0, 1):
            rows.append(
                {
                    "kind": "episode",
                    "status": "completed",
                    "cell_id": "fixed",
                    "reward": 0.5 * i,
                    "task_id": "a",
                    "revision": 1,
                    "repeat": repeat,
                    "harness": "a",
                    "checkpoint_id": model,
                    "seed": paired_seed("test", "a", repeat),
                }
            )
        path = tmp_path / model
        path.write_text("\n".join(map(json.dumps, rows)) + "\n")
        journals.append(path)
    result = compare(*journals)["by_harness"]["a"]
    assert result["incomplete"] == 1  # Neither journal reached the final repeat.
    assert result["wins"] == 1 and result["paired_episodes"] == 2 and result["mean_task_reward_delta"] == 0.5
    rows[1]["execution_images"] = {"task_image": "changed"}
    path.write_text("\n".join(map(json.dumps, rows)) + "\n")
    with pytest.raises(ValueError, match="images"):
        compare(*journals)
    rows[1]["seed"] += 1
    path.write_text("\n".join(map(json.dumps, rows)) + "\n")
    with pytest.raises(ValueError, match="Invalid paired"):
        compare(*journals)


@pytest.mark.upstream
async def test_regrade_uses_verified_snapshot_and_checkpoint_identity(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    pytest.importorskip("uni_agent")
    from skill_rsi.rollout.suites import FrozenSuite, freeze_suite

    from dreaming_agent_train.evaluate import run_evaluation, run_matrix
    from dreaming_agent_train.integrations.skill_rsi import prepare_suites
    from dreaming_agent_train.training import SKILL_RSI_RUNNER_FQN

    (tmp_path / "public").mkdir()
    (tmp_path / "expected").mkdir()
    suites = {}
    for split in ("train", "eval"):
        (tmp_path / "expected" / f"{split}.json").write_text("true")
    for split in ("train", "eval"):
        manifest = tmp_path / f"{split}.json"
        manifest.write_text(json.dumps([{"id": split, "instruction": "Build.", "public_dir": "public"}]))
        suites[split] = freeze_suite(
            {
                "kind": "manifest",
                "manifest": manifest.name,
                "evaluator": {"kind": "json_exact", "output": "result.json", "expected_dir": "expected"},
            },
            tmp_path,
            tmp_path / split,
        )
    harness = {
        "name": "custom",
        "id": "cpu",
        "version": "cpu-v1",
        "command": [
            sys.executable,
            "-c",
            "from pathlib import Path; Path('result.json').write_text('true')",
        ],
    }
    plan, output = tmp_path / "eval.jsonl", tmp_path / "results.jsonl"
    recipe = {
        "runner_fqn": SKILL_RSI_RUNNER_FQN,
        "output_dir": str(tmp_path),
        "trainer": {},
        "data": {
            "harnesses": [{"name": "demo", "agent": {"name": "skill_rsi_harness", "harness": harness}}],
            "catalog": str(tmp_path / "catalog.sqlite"),
            "validation": str(plan),
            "slots": 1,
        },
    }
    prepared = prepare_suites(recipe, train=suites["train"], evaluation=suites["eval"])
    assert prepared["train"] == prepared["eval"] == prepared["validation_cells"] == 1
    assert prepare_suites(recipe, train=suites["train"], evaluation=suites["eval"])["inserted"] == 0
    options = {
        "base_url": "http://localhost/v1",
        "model_name": "policy",
        "checkpoint_id": "one",
        "concurrency": 1,
        "grading_concurrency": 1,
    }
    original = FrozenSuite.evaluate
    calls = []

    def fail_once(self, *args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError("grading outage")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(FrozenSuite, "evaluate", fail_once)
    assert (await run_evaluation(plan, output, **options))["failed"] == 1
    assert calls == [True]
    assert (await run_evaluation(plan, output, **options, grade_only=True))["completed"] == 1
    last = json.loads(output.read_text().splitlines()[-1])
    assert last["reward"] == 1 and last["regraded"]
    episodes = tmp_path / "results.jsonl.episodes"
    assert not (tmp_path / "episodes").exists()
    for receipt in episodes.glob("*/receipt.json"):
        assert json.loads(receipt.read_text())["capture_owner"] == "standalone_evaluation"
    assert len(list(episodes.glob("*/built.json"))) == 1
    with pytest.raises(ValueError, match="different plan"):
        await run_evaluation(plan, output, **{**options, "checkpoint_id": "two"})
    with pytest.raises(ValueError, match="different plan"):
        await run_evaluation(plan, output, **options, repeats=2)
    fresh = tmp_path / "missing.jsonl"
    assert (await run_evaluation(plan, fresh, **options, grade_only=True))["failed"] == 1
    assert len(calls) == 2

    # Tampering with the cached public output invalidates the handoff.
    (artifact,) = episodes.glob("*/artifacts/result.json")
    artifact.write_text("false")
    output.write_text("\n".join(output.read_text().splitlines()[:2]) + "\n")
    assert (await run_evaluation(plan, output, **options, grade_only=True))["failed"] == 1
    assert len(calls) == 2
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(
        json.dumps(
            {
                "plan": plan.name,
                "output": "paired",
                "repeats": 2,
                "models": [
                    {
                        "id": name,
                        "model_name": "policy",
                        "checkpoint_id": name,
                        "base_url": "http://localhost/v1",
                    }
                    for name in ("baseline", "candidate")
                ],
            }
        )
    )
    result = await run_matrix(matrix)
    group = result["comparisons"]["candidate"]["by_harness"]["demo"]
    assert group["paired_episodes"] == 2 and group["ties"] == 1
