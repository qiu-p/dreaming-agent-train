import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from dreaming_agent_train.training import build_overrides, load_recipe, validate_recipe

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def recipe():
    return load_recipe(ROOT / "configs/training-h20-fsdp2.yaml")


def test_training_import_does_not_import_gpu_stack():
    code = (
        "import sys; import dreaming_agent_train.training; "
        "assert not ({'torch', 'ray', 'verl', 'uni_agent'} & set(sys.modules))"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_recipe_paths_and_native_async_keys(recipe):
    assert Path(recipe["data"]["catalog"]).is_absolute()
    overrides = build_overrides(recipe)
    assert 'trainer.v1.trainer_mode="separate_async"' in overrides
    assert "trainer.v1.sampler.max_off_policy_threshold=4" in overrides
    assert "trainer.total_epochs=1" in overrides
    assert "actor_rollout_ref.hybrid_engine=false" in overrides
    assert "algorithm.rollout_correction.score_centering=true" in overrides
    assert not any("separate_async.max_off_policy" in value for value in overrides)


@pytest.mark.parametrize(
    ("section", "key", "value", "match"),
    [
        ("trainer", "mini_batch_size", 8, "sync_interval"),
        ("data", "slots", 4, "slots"),
        ("rollout", "topk_log_probs", 0, "topk_log_probs"),
        ("rollout", "temperature", 0, "temperature"),
        ("async", "max_version_span", -1, "max_version_span"),
        ("trainer", "fsdp_size", 3, "divide"),
        ("gateway", "trajectory_selection", "longest", "preserve"),
        ("algorithm", "score_centering", "true", "bool"),
    ],
)
def test_invalid_training_recipe_fails_before_launch(recipe, section, key, value, match):
    recipe[section][key] = value
    with pytest.raises(ValueError, match=match):
        validate_recipe(recipe)


def test_megatron_cannot_silently_enable_score_centering():
    recipe = load_recipe(ROOT / "configs/training-moe-megatron.yaml")
    assert not recipe["algorithm"]["score_centering"]
    recipe["algorithm"]["score_centering"] = True
    recipe["rollout"]["topk_log_probs"] = 32
    with pytest.raises(ValueError, match="Megatron cannot enable"):
        validate_recipe(recipe)


def test_recipe_typo_is_not_silently_ignored(recipe):
    recipe["algorithm"]["score_centerring"] = True
    with pytest.raises(ValueError, match="unknown algorithm"):
        validate_recipe(recipe)


def test_build_does_not_mutate_recipe(recipe):
    before = deepcopy(recipe)
    build_overrides(recipe)
    assert recipe == before


def test_runner_allowlist_is_explicit_and_checks_harness_contract(recipe):
    recipe["runner_fqn"] = "arbitrary.module.run_task"
    with pytest.raises(ValueError, match="runner_fqn"):
        validate_recipe(recipe)
    recipe["runner_fqn"] = "skill_rsi.integrations.uni_agent.run_task"
    with pytest.raises(ValueError, match="skill_rsi_harness"):
        validate_recipe(recipe)


def test_skill_rsi_recipe_keeps_native_capture_and_topk_contract():
    recipe = load_recipe(ROOT / "configs/training-skill-rsi-h20.yaml")
    overrides = build_overrides(recipe)
    assert recipe["runner_fqn"] == "skill_rsi.integrations.uni_agent.run_task"
    assert "algorithm.rollout_correction.score_centering=true" in overrides
    assert "actor_rollout_ref.rollout.topk_log_probs=32" in overrides
    assert 'data.custom_cls.name="LiveTaskDataset"' in overrides
    recipe.pop("runner_fqn")
    with pytest.raises(ValueError, match="explicit Skill_RSI"):
        validate_recipe(recipe)


def test_opt_in_intervention_recipes_pin_artifacts_without_changing_plain_recipe():
    plain = load_recipe(ROOT / "configs/training-skill-rsi-h20.yaml")
    assert all("intervention" not in item["agent"]["harness"] for item in plain["data"]["harnesses"])
    memory = load_recipe(ROOT / "configs/training-skill-rsi-memory-policy-h20.yaml")
    intervention = memory["data"]["harnesses"][0]["agent"]["harness"]["intervention"]
    assert intervention["train_target"] == "memory_policy"
    assert intervention["delivery_requirement"] == "confirmed"
    assert Path(intervention["extensions"][0]["source"]).is_absolute()
    assert len(intervention["extensions"][0]["artifact_digest"]) == 64
    assert "FIXED_SOLVER_API_KEY" in str(build_overrides(memory))
    actor = load_recipe(ROOT / "configs/training-skill-rsi-task-agent-h20.yaml")
    assert actor["data"]["harnesses"][0]["agent"]["harness"]["intervention"]["train_target"] == "task_agent"


def test_default_runner_is_native_and_does_not_accept_removed_wrapper(recipe):
    recipe.pop("runner_fqn", None)
    overrides = build_overrides(recipe)
    assert any('runner_fqn:"uni_agent.framework.task_runner.run_task"' in item for item in overrides)
    recipe["runner_fqn"] = "dreaming_agent_train.runner.run_task"
    with pytest.raises(ValueError, match="runner_fqn"):
        validate_recipe(recipe)
