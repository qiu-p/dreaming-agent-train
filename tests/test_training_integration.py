from __future__ import annotations

import json
from pathlib import Path

import pytest

from dreaming_agent_train.data import Catalog, HarnessSpec, TaskRecord
from dreaming_agent_train.data.sampling import SamplingPlan
from dreaming_agent_train.observers.rollout import verify_groups
from dreaming_agent_train.training import build_overrides, load_recipe, validate_recipe

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/librarian"


def _catalog(tmp_path, size=3):
    cat = Catalog(tmp_path / "catalog.sqlite")
    cat.import_records([TaskRecord(task_id=str(i), revision=1, task={"name": "test"}) for i in range(size)])
    return cat


def test_ordered_draws_are_pinned_and_default_history_survives(tmp_path):
    cat = _catalog(tmp_path)
    options = {"seed": 42, "slots": 3, "harnesses": [HarnessSpec(name="a", agent={"name": "react"})]}
    old = cat.sample_slot(run_id="old", slot=0, **options)
    assert cat.sample_slot(run_id="old", slot=0, sampling={"strategy": "weighted_random"}, **options) == old
    for slot in (1, 0, 2):
        row = cat.sample_slot(run_id="seq", slot=slot, sampling={"strategy": "sequential"}, **options)
        assert row["extra_info"]["dreaming"]["task_id"] == str(slot)
    order = tmp_path / "order.json"
    order.write_text('["2", "1", "0"]')
    spec = {"strategy": "fixed_order", "order_file": str(order)}
    plan = SamplingPlan.load(spec)
    first = cat.sample_slot(run_id="fixed", slot=0, sampling=plan, **options)
    assert first["extra_info"]["dreaming"]["task_id"] == "2"
    order.write_text('["0", "1", "2"]')
    with pytest.raises(ValueError, match="configuration"):
        cat.sample_slot(run_id="fixed", slot=1, sampling=spec, **options)
    with pytest.raises(ValueError, match="digest"):
        SamplingPlan.load({**spec, "sha256": plan.sha256})
    with pytest.raises(ValueError, match="exhaust"):
        plan.identity(cat.list_latest("train"), 4)
    order.write_text('["2", "2"]')
    with pytest.raises(ValueError, match="unique"):
        SamplingPlan.load(spec)
    cat.import_records([TaskRecord(task_id="1", revision=2, task={"name": "changed"})])
    with pytest.raises(ValueError, match="configuration"):
        cat.sample_slot(run_id="fixed", slot=1, sampling=plan, **options)


@pytest.mark.parametrize("name,steps", [("pi-smoke", 1), ("pi-30", 30), ("pi-60", 60), ("react-85", 85)])
def test_sync_templates_share_task_bridge(name, steps):
    pytest.importorskip("skill_rsi")
    recipe = load_recipe(CONFIG / f"{name}.yaml")
    args = build_overrides(recipe)
    assert f"trainer.total_training_steps={steps}" in args
    assert 'trainer.v1.trainer_mode="sync"' in args
    assert "actor_rollout_ref.hybrid_engine=true" in args
    assert "actor_rollout_ref.model.lora_rank=32" in args
    assert "actor_rollout_ref.model.lora.merge=true" in args
    assert "++actor_rollout_ref.actor.checkpoint.save_lora_only=true" in args
    assert "trainer.val_before_train=false" in args
    assert "skill_rsi.integrations.uni_agent.run_task" in str(args)
    assert "dsw_runner" not in str(args)
    assert [h["name"] for h in recipe["data"]["harnesses"] if h["train"]] == [name.split("-")[0]]
    if steps == 60:
        assert 'trainer.resume_mode="resume_path"' in args
        assert recipe["run_id"] == load_recipe(CONFIG / "pi-30.yaml")["run_id"]


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("trainer", "gpus_per_node", 1),
        ("async", "warmup_batches", 1),
        ("data", "gen_batch_size", 1),
        ("model", "lora", {"enabled": True, "rank": 0, "alpha": 32}),
        ("rollout", "max_logprobs", 1),
        ("data", "sampling", {"strategy": "sequential", "order_file": "other"}),
        ("trainer", "val_before_train", "true"),
        ("algorithm", "filter_groups", True),
    ],
)
def test_reject_invalid_sync_contract(section, key, value):
    pytest.importorskip("skill_rsi")
    recipe = load_recipe(CONFIG / "pi-30.yaml")
    recipe[section][key] = value
    with pytest.raises(ValueError):
        validate_recipe(recipe)


def test_group_verification_counts_sessions_instead_of_segments():
    keys = ["a_0_0", "a_0_1", "a_1_0", "b_0_0", "b_1_0"]
    verify_groups(["a", "b"], ["b", "a"], keys, 2)
    with pytest.raises(ValueError, match="Incomplete"):
        verify_groups(["a", "b"], ["a", "b"], keys[:-1], 2)
    with pytest.raises(ValueError, match="Incomplete"):
        verify_groups(["a", "b"], ["a", "b"], [*keys[:-1], "b_2_0"], 2)
    with pytest.raises(ValueError, match="UIDs"):
        verify_groups(["a", "b"], ["a", "c"], keys, 2)


@pytest.mark.upstream
def test_pinned_recipe_composition_and_checkpoint_contract(tmp_path):
    pytest.importorskip("verl")
    pytest.importorskip("uni_agent")
    from verl.trainer.ppo.checkpoint_callback import build_checkpoint_callback

    from dreaming_agent_train.observers.checkpoint import contract
    from dreaming_agent_train.observers.verl_callback import CatalogCheckpointCallback
    from dreaming_agent_train.training import compose_recipe

    order = tmp_path / "order.json"
    order.write_text(json.dumps([str(i) for i in range(680)]))
    identities = {}
    for name in ("pi-30", "pi-60", "react-85", "pi-smoke"):
        recipe = load_recipe(CONFIG / f"{name}.yaml")
        recipe["data"]["sampling"]["order_file"] = str(order)
        cfg = compose_recipe(recipe, ROOT / "vendor/uni-agent")
        assert isinstance(build_checkpoint_callback(cfg), CatalogCheckpointCallback)
        identities[name] = contract(cfg)
        assert identities[name]["optimizer"]["lr_scheduler_type"] == "constant"
        assert cfg.actor_rollout_ref.rollout.custom.agent_framework.mask_unfinished_episode
    assert identities["pi-30"] == identities["pi-60"]
    assert identities["pi-30"]["harnesses_sha256"] != identities["react-85"]["harnesses_sha256"]
    for override in (
        "trainer.resume_mode=auto",
        "trainer.checkpoint_callback_class=null",
        "actor_rollout_ref.actor.checkpoint.async_save=true",
        "algorithm.filter_groups.enable=true",
        "data.dreaming.slots=1",
    ):
        with pytest.raises(ValueError):
            compose_recipe(recipe, ROOT / "vendor/uni-agent", extra_overrides=[override])


@pytest.mark.upstream
async def test_native_task_provenance(monkeypatch):
    pytest.importorskip("uni_agent")
    from uni_agent.framework import task_runner
    from uni_agent.tasks import TaskResult

    from dreaming_agent_train.integrations.uni_agent import run_task

    sample = {"task": {"metadata": {"dreaming": {"split": "eval"}}}}

    async def success(**kwargs):
        return TaskResult(reward=1.0, extra_info={"existing": True})

    async def contradictory(**kwargs):
        return TaskResult(reward=1.0, extra_info={"dreaming_split": "train"})

    monkeypatch.setattr(task_runner, "run_task", success)
    info = (await run_task(tools_kwargs=sample)).extra_info
    assert info["existing"] and info["dreaming_split"] == "val"
    monkeypatch.setattr(task_runner, "run_task", contradictory)
    with pytest.raises(ValueError, match="contradictory"):
        await run_task(tools_kwargs=sample)
    with pytest.raises(ValueError, match="trusted"):
        await run_task(tools_kwargs={})
