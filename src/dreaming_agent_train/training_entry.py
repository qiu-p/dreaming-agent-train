"""Run native VERL while keeping its control actor beside the live SQLite catalogue.

Only actor placement is adapted. Native run_ppo owns Ray initialization, and
native TaskRunnerV1 owns all dataset, replay, trainer and weight-sync behavior.
The driver must run on a cluster node; Ray Client mode is intentionally rejected.
"""

from __future__ import annotations

import argparse
from pathlib import Path


class CatalogueNodeRunner:
    """Factory proxy consumed by native run_ppo after it initializes Ray."""

    def __init__(self, actor_class, actor_options=None):
        self.actor_class = actor_class
        self.actor_options = dict(actor_options or {})

    def options(self, **kwargs):
        # Native run_ppo uses this for Nsight runtime_env settings. Preserve
        # those options while ensuring its control actor cannot migrate nodes.
        return type(self)(self.actor_class, {**self.actor_options, **kwargs})

    def remote(self, *args, **kwargs):
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        node_id = ray.get_runtime_context().get_node_id()
        if not node_id:
            raise RuntimeError("driver must run on the Ray node containing the local SQLite catalogue")
        options = {
            **self.actor_options,
            "scheduling_strategy": NodeAffinitySchedulingStrategy(node_id=node_id, soft=False),
        }
        return self.actor_class.options(**options).remote(*args, **kwargs)


def run_native(config) -> None:
    from verl.trainer.main_ppo import TaskRunnerV1, run_ppo
    from verl.utils.device import auto_set_device

    from .training import validate_composed_config

    auto_set_device(config)
    validate_composed_config(config)
    run_ppo(config, task_runner_class=CatalogueNodeRunner(TaskRunnerV1))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-dir", type=Path, required=True)
    args, overrides = parser.parse_known_args(argv)
    upstream = args.upstream_dir.expanduser().resolve()
    from hydra import compose, initialize_config_dir

    from .integrations.verl import require_integration
    from .training import _verify_training_sources

    _verify_training_sources(upstream)
    with initialize_config_dir(config_dir=str(upstream / "verl/verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=overrides)
    require_integration(config, upstream)
    if config.trainer.resume_mode == "resume_path":
        from .observers.checkpoint import verify_resume

        verify_resume(config, restore=True)
    run_native(config)


if __name__ == "__main__":
    main()
