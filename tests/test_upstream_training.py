"""Real pinned CPU integration; no fake trainer or replacement loss implementation."""

from pathlib import Path

import pytest

pytest.importorskip("verl")
pytest.importorskip("uni_agent")
torch = pytest.importorskip("torch")

from dreaming_agent_train.training import compose_recipe, load_recipe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "vendor/uni-agent"
pytestmark = pytest.mark.upstream


@pytest.mark.parametrize("filename", ["training-h20-fsdp2.yaml", "training-moe-megatron.yaml"])
def test_real_hydra_and_native_verl_and_framework_configuration(filename):
    from uni_agent.framework.framework import GatewayAgentFramework

    config = compose_recipe(load_recipe(ROOT / "configs" / filename), UPSTREAM)
    parsed = GatewayAgentFramework._parse_framework_config(config)
    assert set(parsed["runner_registry"]) == {"dreaming"}
    assert parsed["trajectory_postprocessor"].__module__ == "dreaming_agent_train.trajectory"
    assert parsed["trajectory_postprocessor_kwargs"]["require_topk"] == ("megatron" not in filename)
    assert config.trainer.v1.separate_async.parameter_sync_step == 1
    assert config.actor_rollout_ref.rollout.multi_turn.enable


@pytest.mark.parametrize(
    "override",
    [
        "trainer.total_epochs=2",
        "data.shuffle=true",
        "actor_rollout_ref.rollout.calculate_log_probs=false",
        "actor_rollout_ref.actor.use_fused_kernels=true",
        "actor_rollout_ref.rollout.top_p=0.9",
        "algorithm.rollout_correction.rollout_is_threshold=9.0",
        "++ray_kwargs.ray_init.address=ray://remote:10001",
        "++ray_kwargs.ray_init.runtime_env.env_vars={API_KEY:test-only}",
    ],
)
def test_trailing_hydra_override_cannot_disable_contract(override):
    with pytest.raises(ValueError):
        compose_recipe(
            load_recipe(ROOT / "configs/training-h20-fsdp2.yaml"), UPSTREAM, extra_overrides=[override]
        )


def test_actual_score_centering_loss_has_centering_gradient_and_masks_tool_tokens():
    from verl.trainer.ppo.core_algos import compute_policy_loss_bypass_mode
    from verl.trainer.ppo.score_centering import (
        score_centering_correction,
        score_centering_weight_fn,
        topk_log_probs_from_logits,
    )
    from verl.utils.config import omega_conf_to_dataclass

    composed = compose_recipe(load_recipe(ROOT / "configs/training-h20-fsdp2.yaml"), UPSTREAM)
    actor = omega_conf_to_dataclass(composed.actor_rollout_ref.actor)
    torch.manual_seed(92)
    logits = torch.randn(1, 3, 7, requires_grad=True)
    q = torch.log_softmax(torch.randn(1, 3, 7), -1)
    sampled = torch.tensor([[[2], [3], [4]]])
    p = torch.log_softmax(logits, -1)
    sampled_p, sampled_q = p.gather(-1, sampled).squeeze(-1), q.gather(-1, sampled).squeeze(-1)
    head_ids = torch.topk(q, k=3, dim=-1).indices
    trainer_head = topk_log_probs_from_logits(logits.reshape(-1, 7), head_ids.reshape(-1, 3)).reshape(1, 3, 3)
    correction, _, _ = score_centering_correction(
        trainer_head,
        q.gather(-1, head_ids),
        score_centering_weight_fn("token", 2.0),
    )
    mask, advantages = torch.tensor([[1, 0, 1]]), torch.tensor([[1.0, 99.0, -1.0]])
    common = dict(
        old_log_prob=sampled_q,
        log_prob=sampled_p,
        advantages=advantages,
        response_mask=mask,
        loss_agg_mode="token-mean",
        config=actor,
    )
    centered, metrics = compute_policy_loss_bypass_mode(**common, sc_correction=correction)
    vanilla, _ = compute_policy_loss_bypass_mode(**common)
    grad_sc = torch.autograd.grad(centered, logits, retain_graph=True)[0]
    grad_plain = torch.autograd.grad(vanilla, logits)[0]
    assert torch.isfinite(centered)
    assert "actor/sc_correction" in metrics
    assert torch.count_nonzero(grad_sc[:, 1]) == 0
    assert not torch.allclose(grad_sc, grad_plain)
    # The native loss must use the actual upper-clamped, detached TIS weights
    # and the correction surrogate, rather than merely reporting SC metrics.
    weights = torch.clamp(torch.exp(sampled_p - sampled_q), max=2.0).detach()
    expected = ((-weights * sampled_p + correction) * advantages * mask).sum() / mask.sum()
    torch.testing.assert_close(centered, expected)


def test_control_actor_is_hard_pinned_without_changing_native_actor(monkeypatch):
    from types import SimpleNamespace

    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    from dreaming_agent_train.training_entry import CatalogueNodeRunner

    calls = []

    class Actor:
        def options(self, **options):
            calls.append(options)
            return self

        def remote(self):
            return "native-actor-handle"

    node_id = "ab" * 28
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: node_id))
    actor = Actor()
    factory = CatalogueNodeRunner(actor).options(runtime_env={"nsight": {"trace": "cuda"}})
    assert factory.remote() == "native-actor-handle"
    strategy = calls[0]["scheduling_strategy"]
    assert isinstance(strategy, NodeAffinitySchedulingStrategy)
    assert strategy.node_id == node_id and strategy.soft is False
    assert calls[0]["runtime_env"] == {"nsight": {"trace": "cuda"}}
    assert factory.actor_class is actor


def test_launcher_invokes_original_run_ppo_and_task_runner(monkeypatch):
    import verl.trainer.main_ppo as native

    from dreaming_agent_train.training_entry import CatalogueNodeRunner, run_native

    config = compose_recipe(load_recipe(ROOT / "configs/training-h20-fsdp2.yaml"), UPSTREAM)
    calls = []
    monkeypatch.setattr(
        native, "run_ppo", lambda config, task_runner_class: calls.append((config, task_runner_class))
    )
    run_native(config)
    assert calls[0][0] is config
    assert isinstance(calls[0][1], CatalogueNodeRunner)
    assert calls[0][1].actor_class is native.TaskRunnerV1


def test_default_skill_rsi_recipe_resolves_native_framework_and_runner():
    pytest.importorskip("skill_rsi.integrations.uni_agent")
    from uni_agent.framework.framework import GatewayAgentFramework

    config = compose_recipe(load_recipe(ROOT / "configs/training-skill-rsi-h20.yaml"), UPSTREAM)
    parsed = GatewayAgentFramework._parse_framework_config(config)
    assert set(parsed["runner_registry"]) == {"dreaming"}
    assert config.actor_rollout_ref.rollout.custom.agent_framework.agent_runners.dreaming.runner_fqn == (
        "skill_rsi.integrations.uni_agent.run_task"
    )
    assert parsed["trajectory_postprocessor_kwargs"]["require_topk"]
    with pytest.raises(ValueError, match="runner_fqn"):
        compose_recipe(
            load_recipe(ROOT / "configs/training-skill-rsi-h20.yaml"),
            UPSTREAM,
            extra_overrides=[
                "actor_rollout_ref.rollout.custom.agent_framework.agent_runners.dreaming.runner_fqn=bad.runner"
            ],
        )
