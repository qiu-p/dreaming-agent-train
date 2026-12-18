"""Native verl v1 checkpoint hook. Load only in the training environment."""

from pathlib import Path

from verl.trainer.ppo.checkpoint_callback import CheckpointCallback

from .checkpoint import save_snapshot


class CatalogCheckpointCallback(CheckpointCallback):
    """Publish a verified receipt after the native checkpoint has finished writing."""

    def on_save(self, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        expected = Path(self.config.trainer.default_local_dir) / f"global_step_{global_step}"
        if async_save or expected.resolve() != Path(checkpoint_dir).resolve():
            raise ValueError("Checkpoint callback requires complete writes in the configured local directory")
        save_snapshot(self.config, int(global_step))
