"""Small, validated recipes for the pinned VERL trainer; no replacement trainer.

The supported learning path is GRPO advantages + native REINFORCE/TIS and, on
FSDP2, native score centering. Token-mean aggregation is deliberate: this does
not implement a sequence-length denominator floor or IMPALA V-trace.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

RUNNER_FQN = "uni_agent.framework.task_runner.run_task"
SKILL_RSI_RUNNER_FQN = "skill_rsi.integrations.uni_agent.run_task"
DSW_RUNNER = "dreaming_agent_train.dsw_runner.run_task"
ALLOWED_RUNNERS = frozenset({RUNNER_FQN, SKILL_RSI_RUNNER_FQN, DSW_RUNNER})
POSTPROCESSOR_FQN = "dreaming_agent_train.trajectory.validate_trajectories"
FRAMEWORK_FQN = "uni_agent.framework.entry.AgentFrameworkRolloutAdapter"


def load_recipe(path: str | Path) -> dict[str, Any]:
    """Load a recipe. Filesystem paths are relative to the recipe's directory."""
    path = Path(path).expanduser().resolve()
    recipe = yaml.safe_load(path.read_text())
    if not isinstance(recipe, dict):
        raise ValueError("training recipe must be a mapping")
    for section, key in (("data", "catalog"), ("data", "validation"), (None, "output_dir")):
        mapping = recipe if section is None else recipe.get(section, {})
        value = mapping.get(key)
        if isinstance(value, str) and value:
            candidate = Path(value).expanduser()
            mapping[key] = str((candidate if candidate.is_absolute() else path.parent / candidate).resolve())
    for entry in recipe.get("data", {}).get("harnesses", []):
        agent = entry.get("agent", {}) if isinstance(entry, dict) else {}
        harness = agent.get("harness", {})
        if agent.get("name") == "skill_rsi_harness" and "intervention" in harness:
            from skill_rsi.rollout.harness import normalize_harness

            agent["harness"] = normalize_harness(harness, require_version=True, base=path.parent)
    validate_recipe(recipe)
    return recipe


def _positive(value: Any, name: str, *, integer: bool = True, allow_zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'non-negative' if allow_zero else 'positive'}")


def validate_recipe(recipe: dict[str, Any]) -> None:
    """Validate portable invariants without importing Torch, Ray, or VERL."""
    if recipe.get("version") != 1:
        raise ValueError("recipe version must be 1")
    if str(recipe.get("ray_address") or "").startswith("ray://"):
        raise ValueError("Ray Client is unsupported: launch on the Ray node that owns the local catalogue")
    required = {"model", "data", "trainer", "rollout", "async", "algorithm", "gateway"}
    sections = {
        "model": {"path", "served_name", "tool_parser"},
        "data": {
            "catalog",
            "validation",
            "train_batch_size",
            "gen_batch_size",
            "slots",
            "seed",
            "max_prompt_length",
            "max_response_length",
            "harnesses",
        },
        "trainer": {
            "mode",
            "val_before_train",
            "backend",
            "nnodes",
            "gpus_per_node",
            "total_steps",
            "mini_batch_size",
            "micro_batch_size_per_gpu",
            "max_token_len_per_gpu",
            "lr",
            "save_freq",
            "test_freq",
            "fsdp_size",
            "ulysses_size",
            "param_offload",
            "optimizer_offload",
            "parallel",
        },
        "rollout": {
            "nnodes",
            "gpus_per_node",
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "data_parallel_size",
            "expert_parallel_size",
            "n",
            "temperature",
            "topk_log_probs",
            "max_num_seqs",
            "gpu_memory_utilization",
        },
        "async": {"sync_interval", "warmup_batches", "max_version_span", "stale_strategy"},
        "algorithm": {"score_centering", "is_threshold", "filter_groups"},
        "gateway": {"count", "max_concurrent_sessions", "session_timeout_seconds", "trajectory_selection"},
    }
    unknown = set(recipe) - required - {"version", "run_id", "output_dir", "ray_address", "runner_fqn"}
    if unknown:
        raise ValueError(f"unknown recipe keys: {sorted(unknown)}")
    for name in required:
        if not isinstance(recipe.get(name), dict):
            raise ValueError(f"recipe.{name} must be a mapping")
        unknown = set(recipe[name]) - sections[name]
        if unknown:
            raise ValueError(f"unknown {name} keys: {sorted(unknown)}")
    for name in ("run_id", "output_dir"):
        if not isinstance(recipe.get(name), str) or not recipe[name].strip():
            raise ValueError(f"recipe.{name} must be a non-empty string")
    model, data, trainer, rollout = (recipe[key] for key in ("model", "data", "trainer", "rollout"))
    async_cfg, algorithm, gateway = (recipe[key] for key in ("async", "algorithm", "gateway"))
    for name in ("path", "tool_parser"):
        if not isinstance(model.get(name), str) or not model[name]:
            raise ValueError(f"model.{name} must be a non-empty string")
    for name in ("catalog", "validation"):
        if not isinstance(data.get(name), str) or not data[name]:
            raise ValueError(f"data.{name} must be a non-empty path")
    for mapping, prefix, names in (
        (
            data,
            "data",
            ("train_batch_size", "gen_batch_size", "slots", "max_prompt_length", "max_response_length"),
        ),
        (
            trainer,
            "trainer",
            (
                "nnodes",
                "gpus_per_node",
                "total_steps",
                "mini_batch_size",
                "micro_batch_size_per_gpu",
                "max_token_len_per_gpu",
            ),
        ),
        (
            rollout,
            "rollout",
            (
                "nnodes",
                "gpus_per_node",
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "expert_parallel_size",
                "n",
                "max_num_seqs",
            ),
        ),
        (async_cfg, "async", ("sync_interval", "max_version_span")),
        (gateway, "gateway", ("count", "max_concurrent_sessions", "session_timeout_seconds")),
    ):
        for name in names:
            _positive(mapping.get(name), f"{prefix}.{name}")
    for value, name in (
        (trainer.get("lr"), "trainer.lr"),
        (rollout.get("temperature"), "rollout.temperature"),
        (algorithm.get("is_threshold"), "algorithm.is_threshold"),
    ):
        _positive(value, name, integer=False)
    _positive(async_cfg.get("warmup_batches"), "async.warmup_batches", integer=False, allow_zero=True)
    if not 0 < rollout.get("gpu_memory_utilization", 0) < 1:
        raise ValueError("rollout.gpu_memory_utilization must be between 0 and 1")
    if data["train_batch_size"] != async_cfg["sync_interval"] * trainer["mini_batch_size"]:
        raise ValueError("train_batch_size must equal sync_interval * mini_batch_size")
    if data["train_batch_size"] % data["gen_batch_size"]:
        raise ValueError("train_batch_size must be divisible by gen_batch_size")
    mode = trainer.get("mode", "separate_async")
    if mode not in {"sync", "separate_async"}:
        raise ValueError("unsupported mode")
    if mode == "sync" and (async_cfg["sync_interval"] != 1 or async_cfg["warmup_batches"] != 0):
        raise ValueError("sync requires one update and no speculative warmup")
    if mode != "sync" and data["gen_batch_size"] != 1:
        raise ValueError("pinned separate_async requires gen_batch_size=1 for exact prompt refills")
    if data["slots"] < math.ceil(
        (trainer["total_steps"] + async_cfg["warmup_batches"]) * data["train_batch_size"]
    ):
        raise ValueError(
            "data.slots must cover planned prompt consumption plus warmup; allow refill headroom"
        )
    if rollout["n"] < 2:
        raise ValueError("GRPO requires rollout.n >= 2")
    if async_cfg.get("stale_strategy") not in {"drop", "wait"}:
        raise ValueError("async.stale_strategy must be drop or wait")
    if gateway.get("trajectory_selection", "all") != "all":
        raise ValueError("trajectory_selection must be all to preserve compaction/subagent branches")
    if type(algorithm.get("score_centering")) is not bool:
        raise ValueError("algorithm.score_centering must be an explicit bool")
    backend = trainer.get("backend")
    if backend not in {"fsdp2", "megatron"}:
        raise ValueError("trainer.backend must be fsdp2 or megatron")
    _positive(rollout.get("topk_log_probs"), "rollout.topk_log_probs", allow_zero=True)
    if algorithm["score_centering"]:
        if backend != "fsdp2":
            raise ValueError(
                "pinned VERL score centering supports FSDP/FSDP2 only; Megatron cannot enable it"
            )
        if rollout["topk_log_probs"] < 1:
            raise ValueError("score centering requires rollout.topk_log_probs > 0")
    elif rollout["topk_log_probs"] != 0:
        raise ValueError("set topk_log_probs=0 when score centering is disabled")
    train_gpus = trainer["nnodes"] * trainer["gpus_per_node"]
    if backend == "fsdp2":
        sp = trainer.get("ulysses_size", 1)
        _positive(sp, "trainer.ulysses_size")
        shard = trainer.get("fsdp_size", -1)
        if shard != -1:
            _positive(shard, "trainer.fsdp_size")
            if train_gpus % shard:
                raise ValueError("trainer.fsdp_size must divide trainer GPU count")
        if train_gpus % sp:
            raise ValueError("trainer.ulysses_size must divide trainer GPU count")
    else:
        parallel = trainer.get("parallel", {})
        for name in ("tensor", "pipeline", "context", "expert", "expert_tensor"):
            _positive(parallel.get(name), f"trainer.parallel.{name}")
        model_parallel = parallel["tensor"] * parallel["pipeline"] * parallel["context"]
        expert_parallel = parallel["expert"] * parallel["expert_tensor"] * parallel["pipeline"]
        if train_gpus % model_parallel or train_gpus % expert_parallel:
            raise ValueError("Megatron parallel dimensions must divide trainer GPU count")
    rollout_gpus = rollout["nnodes"] * rollout["gpus_per_node"]
    replica_gpus = (
        rollout["tensor_parallel_size"] * rollout["pipeline_parallel_size"] * rollout["data_parallel_size"]
    )
    if rollout_gpus % replica_gpus:
        raise ValueError("rollout parallel dimensions must divide rollout GPU count")
    if rollout["expert_parallel_size"] != rollout["tensor_parallel_size"] * rollout["data_parallel_size"]:
        if rollout["expert_parallel_size"] != 1:
            raise ValueError("vLLM expert parallel size must be 1 or TP * DP")
    if not isinstance(data.get("harnesses"), list) or not data["harnesses"]:
        raise ValueError("data.harnesses must be a non-empty mixture")
    if not any(h.get("train", True) and h.get("weight", 1) > 0 for h in data["harnesses"]):
        raise ValueError("data.harnesses must contain a positive-weight training harness")
    _validate_runner(recipe.get("runner_fqn", RUNNER_FQN), data["harnesses"])


def _validate_runner(runner, harnesses) -> None:
    if runner not in ALLOWED_RUNNERS:
        raise ValueError("runner_fqn must be the native Uni-Agent or Skill_RSI task runner")
    carriers = [harness.get("agent", {}).get("name") == "skill_rsi_harness" for harness in harnesses]
    if runner == SKILL_RSI_RUNNER_FQN and not all(carriers):
        raise ValueError("Skill_RSI runner requires skill_rsi_harness agent configurations")
    if runner == RUNNER_FQN and any(carriers):
        raise ValueError("skill_rsi_harness requires the explicit Skill_RSI runner_fqn")


def _hydra_value(value: Any) -> str:
    if isinstance(value, dict):
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", str(key)) for key in value):
            raise ValueError("Hydra mapping keys must be identifiers")
        return "{" + ",".join(f"{key}:{_hydra_value(item)}" for key, item in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_hydra_value(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def build_overrides(recipe: dict[str, Any]) -> list[str]:
    """Build arguments for main_ppo. These are argv entries, never shell code."""
    validate_recipe(recipe)
    model, data, trainer, rollout = (recipe[key] for key in ("model", "data", "trainer", "rollout"))
    async_cfg, algorithm, gateway = (recipe[key] for key in ("async", "algorithm", "gateway"))
    backend = trainer["backend"]
    correction = {
        "bypass_mode": True,
        "loss_type": "reinforce",
        "rollout_is": "token",
        "rollout_is_threshold": algorithm["is_threshold"],
        "rollout_is_batch_normalize": False,
        "rollout_rs": None,
        "rollout_rs_threshold": None,
        "score_centering": algorithm["score_centering"],
    }
    framework = {
        "gateway_count": gateway["count"],
        "log_dir": str(Path(recipe["output_dir"]) / "gateway"),
        "agent_runners": {
            "dreaming": {
                "runner_fqn": recipe.get("runner_fqn", RUNNER_FQN),
                "dispatch_mode": "ray_task",
                "max_concurrent_sessions": gateway["max_concurrent_sessions"],
                "session_timeout_seconds": gateway["session_timeout_seconds"],
                "trajectory_selection": "all",
                "runner_kwargs": {"model_name": model.get("served_name", "policy")},
            }
        },
        "trajectory_postprocessor_fqn": POSTPROCESSOR_FQN,
        "trajectory_postprocessor_kwargs": {
            "require_topk": algorithm["score_centering"],
            "topk_width": rollout["topk_log_probs"],
        },
        "mask_unfinished_episode": True,
    }
    values = {
        "model_engine": "megatron" if backend == "megatron" else "dp",
        "actor_rollout_ref.hybrid_engine": trainer.get("mode") == "sync",
        "actor_rollout_ref.model.path": model["path"],
        "actor_rollout_ref.model.trust_remote_code": False,
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.model.use_remove_padding": True,
        "actor_rollout_ref.model.use_fused_kernels": False,
        "actor_rollout_ref.actor.strategy": backend,
        "actor_rollout_ref.actor.use_fused_kernels": False,
        "actor_rollout_ref.actor.use_dynamic_bsz": True,
        "actor_rollout_ref.actor.ppo_mini_batch_size": trainer["mini_batch_size"],
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": trainer["micro_batch_size_per_gpu"],
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": trainer["max_token_len_per_gpu"],
        "actor_rollout_ref.actor.ppo_epochs": 1,
        "actor_rollout_ref.actor.optim.lr": trainer["lr"],
        "actor_rollout_ref.actor.entropy_coeff": 0.0,
        "actor_rollout_ref.actor.use_kl_loss": False,
        "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
        "actor_rollout_ref.actor.policy_loss.loss_mode": "bypass_mode",
        "++actor_rollout_ref.actor.policy_loss.rollout_correction": correction,
        "algorithm.adv_estimator": "grpo",
        "algorithm.norm_adv_by_std_in_grpo": True,
        "algorithm.use_kl_in_reward": False,
        "algorithm.filter_groups.enable": algorithm.get("filter_groups", False),
        "algorithm.filter_groups.metric": "reward",
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.nnodes": rollout["nnodes"],
        "actor_rollout_ref.rollout.n_gpus_per_node": rollout["gpus_per_node"],
        "actor_rollout_ref.rollout.tensor_model_parallel_size": rollout["tensor_parallel_size"],
        "actor_rollout_ref.rollout.pipeline_model_parallel_size": rollout["pipeline_parallel_size"],
        "actor_rollout_ref.rollout.data_parallel_size": rollout["data_parallel_size"],
        "actor_rollout_ref.rollout.expert_parallel_size": rollout["expert_parallel_size"],
        "actor_rollout_ref.rollout.dtype": "bfloat16",
        "actor_rollout_ref.rollout.gpu_memory_utilization": rollout["gpu_memory_utilization"],
        "actor_rollout_ref.rollout.max_num_seqs": rollout["max_num_seqs"],
        "actor_rollout_ref.rollout.n": rollout["n"],
        "actor_rollout_ref.rollout.temperature": rollout["temperature"],
        "actor_rollout_ref.rollout.top_p": 1.0,
        "actor_rollout_ref.rollout.top_k": -1,
        "actor_rollout_ref.rollout.topk_log_probs": rollout["topk_log_probs"],
        "actor_rollout_ref.rollout.calculate_log_probs": True,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": trainer["micro_batch_size_per_gpu"],
        "actor_rollout_ref.rollout.multi_turn.enable": True,
        "actor_rollout_ref.rollout.multi_turn.format": model["tool_parser"],
        "actor_rollout_ref.rollout.checkpoint_engine.backend": "nccl",
        "++actor_rollout_ref.rollout.agent.agent_loop_manager_class": FRAMEWORK_FQN,
        "++actor_rollout_ref.rollout.custom.agent_framework": framework,
        "data.train_files": [f"catalog://{Path(data['catalog']).expanduser().resolve()}?split=train"],
        "data.val_files": [data["validation"]],
        "data.train_batch_size": data["train_batch_size"],
        "data.gen_batch_size": data["gen_batch_size"],
        "data.max_prompt_length": data["max_prompt_length"],
        "data.max_response_length": data["max_response_length"],
        "data.shuffle": False,
        "data.dataloader_num_workers": 0,
        "data.filter_overlong_prompts": False,
        "data.custom_cls.path": "pkg://dreaming_agent_train.data.dataset",
        "data.custom_cls.name": "LiveTaskDataset",
        "++data.dreaming": {
            "run_id": recipe["run_id"],
            "slots": data["slots"],
            "seed": data.get("seed", 0),
            "harnesses": copy.deepcopy(data["harnesses"]),
        },
        "trainer.use_v1": True,
        "trainer.v1.trainer_mode": trainer.get("mode", "separate_async"),
        "trainer.v1.separate_async.parameter_sync_step": async_cfg["sync_interval"],
        "trainer.v1.separate_async.num_warmup_batches": async_cfg["warmup_batches"],
        "trainer.v1.sampler.max_off_policy_threshold": async_cfg["max_version_span"],
        "trainer.v1.sampler.max_off_policy_strategy": async_cfg["stale_strategy"],
        "trainer.nnodes": trainer["nnodes"],
        "trainer.n_gpus_per_node": trainer["gpus_per_node"],
        "trainer.total_epochs": 1,
        "trainer.total_training_steps": trainer["total_steps"],
        "trainer.project_name": "dreaming-agent-train",
        "trainer.experiment_name": recipe["run_id"],
        "trainer.logger": ["console"],
        "trainer.default_local_dir": recipe["output_dir"],
        "trainer.save_freq": trainer.get("save_freq", 20),
        "trainer.test_freq": trainer.get("test_freq", 20),
        "trainer.val_before_train": trainer.get("val_before_train", True),
        "transfer_queue.enable": True,
        # Existing Ray clusters may use a different Python by default. Install
        # this interpreter and the editable source paths identically on every node.
        "ray_kwargs.ray_init.runtime_env.py_executable": sys.executable,
    }
    for key, value in correction.items():
        values[f"algorithm.rollout_correction.{key}"] = value
    if backend == "fsdp2":
        for key, value in {
            "strategy": "fsdp2",
            "fsdp_size": trainer.get("fsdp_size", -1),
            "ulysses_sequence_parallel_size": trainer.get("ulysses_size", 1),
            "param_offload": trainer.get("param_offload", False),
            "optimizer_offload": trainer.get("optimizer_offload", False),
            "model_dtype": "bf16",
            "dtype": "bfloat16",
        }.items():
            values[f"actor_rollout_ref.actor.fsdp_config.{key}"] = value
    else:
        keys = {
            "tensor": "tensor_model_parallel_size",
            "pipeline": "pipeline_model_parallel_size",
            "context": "context_parallel_size",
            "expert": "expert_model_parallel_size",
            "expert_tensor": "expert_tensor_parallel_size",
        }
        for key, value in trainer["parallel"].items():
            values[f"actor_rollout_ref.actor.megatron.{keys[key]}"] = value
        values["actor_rollout_ref.actor.megatron.use_dist_checkpointing"] = True
        values["actor_rollout_ref.actor.megatron.use_distributed_optimizer"] = True
        values["actor_rollout_ref.actor.megatron.sequence_parallel"] = trainer["parallel"]["tensor"] > 1
    if recipe.get("ray_address"):
        values["++ray_kwargs.ray_init.address"] = recipe["ray_address"]
    return [f"{key}={_hydra_value(value)}" for key, value in values.items()]


def compose_recipe(recipe: dict[str, Any], upstream_dir: str | Path, *, extra_overrides=()):
    """Compose and validate the real pinned configuration without starting Ray."""
    from hydra import compose, initialize_config_dir

    upstream_dir = Path(upstream_dir).expanduser().resolve()
    _verify_training_sources(upstream_dir)
    config_dir = upstream_dir / "verl" / "verl" / "trainer" / "config"
    if not config_dir.is_dir():
        raise ValueError(f"missing pinned VERL configuration directory: {config_dir}")
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=[*build_overrides(recipe), *extra_overrides])
    validate_composed_config(config)
    return config


def validate_composed_config(config) -> None:
    """Validate a fully composed native config, including direct entry invocations."""
    from omegaconf import OmegaConf

    _validate_composed(config, OmegaConf)
    # These are the same validators invoked by main_ppo. They instantiate
    # configuration dataclasses; no model download or GPU process is needed.
    from verl.utils.config import omega_conf_to_dataclass, validate_config

    validate_config(config, use_reference_policy=False, use_critic=False)
    omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
    from uni_agent.framework.framework import GatewayAgentFramework

    GatewayAgentFramework._parse_framework_config(config)


def _verify_training_sources(upstream_dir: Path) -> None:
    from .bootstrap import read_lock, source_status

    lock = Path(__file__).resolve().parents[2] / "upstream.lock.json"
    if not lock.is_file():
        raise ValueError("upstream.lock.json must be installed alongside this editable project")
    for source in read_lock(lock):
        if source["name"] not in {"uni-agent", "verl"}:
            continue
        entry = {**source, "destination": "." if source["name"] == "uni-agent" else "verl"}
        if not source_status(upstream_dir, entry)["valid"]:
            raise ValueError(f"{source['name']} does not match upstream.lock.json; bootstrap pinned sources")
    # Config files from one checkout and Python code from another is a subtle
    # failure mode with editable installations. Refuse that combination.
    import uni_agent
    import verl

    if Path(uni_agent.__file__).resolve().parents[1] != upstream_dir:
        raise ValueError("installed uni_agent does not come from the selected upstream_dir")
    if Path(verl.__file__).resolve().parents[1] != upstream_dir / "verl":
        raise ValueError("installed verl does not come from the selected pinned submodule")


def _validate_composed(config, omega_conf) -> None:
    """Prevent arbitrary trailing overrides from bypassing the integration contract."""
    mode = config.trainer.v1.trainer_mode
    if mode not in ("sync", "separate_async"):
        raise ValueError("unsupported mode")
    required = {
        "trainer.use_v1": True,
        "trainer.v1.trainer_mode": mode,
        "trainer.total_epochs": 1,
        "actor_rollout_ref.hybrid_engine": mode == "sync",
        "transfer_queue.enable": True,
        "data.shuffle": False,
        "data.dataloader_num_workers": 0,
        "data.gen_batch_size": config.data.train_batch_size if mode == "sync" else 1,
        "data.custom_cls.path": "pkg://dreaming_agent_train.data.dataset",
        "data.custom_cls.name": "LiveTaskDataset",
        "actor_rollout_ref.rollout.agent.agent_loop_manager_class": FRAMEWORK_FQN,
        "actor_rollout_ref.rollout.custom.agent_framework.trajectory_postprocessor_fqn": POSTPROCESSOR_FQN,
        "actor_rollout_ref.rollout.custom.agent_framework.agent_runners.dreaming.trajectory_selection": "all",
        "actor_rollout_ref.rollout.calculate_log_probs": True,
        "actor_rollout_ref.rollout.multi_turn.enable": True,
        "algorithm.adv_estimator": "grpo",
        "algorithm.use_kl_in_reward": False,
        "actor_rollout_ref.actor.use_kl_loss": False,
        "algorithm.rollout_correction.bypass_mode": True,
        "algorithm.rollout_correction.loss_type": "reinforce",
        "algorithm.rollout_correction.rollout_is": "token",
        "actor_rollout_ref.actor.policy_loss.loss_mode": "bypass_mode",
        "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
    }
    for path, expected in required.items():
        if omega_conf.select(config, path) != expected:
            raise ValueError(f"unsupported override: {path} must remain {expected!r}")
    address = omega_conf.select(config, "ray_kwargs.ray_init.address")
    if str(address or "").startswith("ray://"):
        raise ValueError("Ray Client is unsupported: launch on the Ray node that owns the local catalogue")
    if omega_conf.select(config, "ray_kwargs.ray_init.runtime_env.env_vars"):
        raise ValueError(
            "set node environment before ray start; Hydra runtime_env.env_vars is printed upstream"
        )
    if set(config.actor_rollout_ref.rollout.custom.agent_framework.agent_runners) != {"dreaming"}:
        raise ValueError("use the single dreaming runner; harness selection belongs to the dataset mixture")
    _validate_runner(
        config.actor_rollout_ref.rollout.custom.agent_framework.agent_runners.dreaming.runner_fqn,
        config.data.dreaming.harnesses,
    )
    rc = config.algorithm.rollout_correction
    actor_rc = config.actor_rollout_ref.actor.policy_loss.rollout_correction
    if omega_conf.to_container(rc) != omega_conf.to_container(actor_rc):
        raise ValueError("actor and algorithm rollout correction must match exactly")
    if config.data.train_batch_size != (
        config.trainer.v1.separate_async.parameter_sync_step
        * config.actor_rollout_ref.actor.ppo_mini_batch_size
    ):
        raise ValueError("composed train_batch_size must equal parameter_sync_step * ppo_mini_batch_size")
    post = config.actor_rollout_ref.rollout.custom.agent_framework.trajectory_postprocessor_kwargs
    if (
        post.require_topk != rc.score_centering
        or post.topk_width != config.actor_rollout_ref.rollout.topk_log_probs
    ):
        raise ValueError("trajectory validator must match score centering/topk configuration")
    if rc.score_centering:
        for path, expected in {
            "actor_rollout_ref.model.use_fused_kernels": False,
            "actor_rollout_ref.actor.use_fused_kernels": False,
            "actor_rollout_ref.rollout.top_p": 1.0,
            "actor_rollout_ref.rollout.top_k": -1,
        }.items():
            if omega_conf.select(config, path) != expected:
                raise ValueError(f"score centering requires {path}={expected}")
        if omega_conf.select(
            config, "actor_rollout_ref.rollout.custom.agent_framework.allowed_request_sampling_param_keys"
        ):
            raise ValueError("score centering cannot allow harness sampling-parameter overrides")


def launch(recipe: dict[str, Any], *, upstream_dir: str | Path, extra_overrides=(), dry_run: bool = False):
    """Run native run_ppo with catalogue-node affinity. Does not print environment secrets."""
    upstream_dir = Path(upstream_dir).expanduser().resolve()
    compose_recipe(recipe, upstream_dir, extra_overrides=extra_overrides)
    command = [
        sys.executable,
        "-m",
        "dreaming_agent_train.training_entry",
        "--upstream-dir",
        str(upstream_dir),
        *build_overrides(recipe),
        *extra_overrides,
    ]
    if dry_run:
        return command
    for key in ("catalog", "validation"):
        if not Path(recipe["data"][key]).is_file():
            raise ValueError(f"data.{key} does not exist: {recipe['data'][key]}")
    env = os.environ.copy()
    import_paths = [str(Path(__file__).resolve().parents[1]), str(upstream_dir), str(upstream_dir / "verl")]
    if env.get("PYTHONPATH"):
        import_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(import_paths)
    return subprocess.run(command, cwd=upstream_dir, env=env, check=True)
