"""Compare a 30+30 CPU LoRA run with 60 uninterrupted updates and 480 draws."""

import json
import runpy
from pathlib import Path

import pytest

from dreaming_agent_train.data import Catalog, TaskRecord
from dreaming_agent_train.observers.checkpoint import (
    verify_resume,
    verify_snapshot,
    verify_training_state,
)

torch = pytest.importorskip("torch")
OmegaConf = pytest.importorskip("omegaconf").OmegaConf
StatefulDataLoader = pytest.importorskip("torchdata.stateful_dataloader").StatefulDataLoader


@pytest.mark.upstream
def test_resume_at_241_and_reject_incompatible_state(tmp_path):
    pytest.importorskip("verl")
    from verl.trainer.ppo.checkpoint_callback import build_checkpoint_callback

    from dreaming_agent_train.data.dataset import LiveTaskDataset
    from dreaming_agent_train.training import CHECKPOINT_CALLBACK_FQN

    catalog = Catalog(tmp_path / "train.sqlite")
    ids = [str(i) for i in range(680)]
    catalog.import_records([TaskRecord(task_id=key, revision=1, task={"name": "cpu"}) for key in ids])
    order = tmp_path / "order.json"
    order.write_text(json.dumps(ids))
    options = {
        "run_id": "test",
        "slots": 680,
        "seed": 42,
        "harnesses": [{"name": "a", "agent": {"name": "x"}}],
        "sampling": {"strategy": "fixed_order", "order_file": str(order)},
        "observers": {"checkpoint": {"backup_catalog": True, "verify_files": True}},
    }

    def uri(path):
        return path.as_uri().replace("file:", "catalog:") + "?split=train"

    config = OmegaConf.create(
        {
            "trainer": {
                "default_local_dir": str(tmp_path),
                "checkpoint_callback_class": CHECKPOINT_CALLBACK_FQN,
                "nnodes": 1,
                "n_gpus_per_node": 1,
                "total_training_steps": 30,
                "v1": {"trainer_mode": "sync"},
            },
            "data": {
                "train_files": [uri(catalog.path)],
                "train_batch_size": 8,
                "gen_batch_size": 8,
                "dreaming": options,
                "max_prompt_length": 128,
                "max_response_length": 512,
            },
            "actor_rollout_ref": {
                "model": {"path": "cpu", "lora_rank": 2, "lora_alpha": 2, "lora": {"merge": True}},
                "actor": {
                    "strategy": "fsdp2",
                    "ppo_mini_batch_size": 8,
                    "checkpoint": {"save_lora_only": True},
                    "optim": {"lr": 0.01, "lr_scheduler_type": "constant"},
                },
                "rollout": {"n": 4, "topk_log_probs": 2, "temperature": 1.0},
            },
            "algorithm": {"rollout_correction": {"score_centering": True}},
        }
    )

    def loader():
        dataset = LiveTaskDataset(config.data.train_files, None, config.data)
        return StatefulDataLoader(
            dataset,
            batch_size=8,
            collate_fn=lambda rows: [row["index"] for row in rows],
            num_workers=0,
            shuffle=False,
            drop_last=True,
        )

    peft = pytest.importorskip("peft")

    def make_actor():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(127)
            base = torch.nn.Sequential(torch.nn.Linear(2, 3, bias=False))
            actor = peft.get_peft_model(base, peft.LoraConfig(r=2, lora_alpha=2, target_modules=["0"]))
        optim = torch.optim.AdamW((p for p in actor.parameters() if p.requires_grad), lr=0.01)
        return actor, optim, torch.optim.lr_scheduler.LambdaLR(optim, lambda _: 1.0)

    def update(actor, optim, schedule, slots):
        optim.zero_grad()
        inputs = torch.tensor(slots, dtype=torch.float).reshape(4, 2) / 480
        actor(inputs).square().mean().backward()
        optim.step()
        schedule.step()

    model, optimizer, scheduler = make_actor()
    assert all(torch.count_nonzero(v) == 0 for k, v in model.state_dict().items() if "lora_B" in k)
    first = loader()
    iterator = iter(first)
    for step in range(30):
        slots = next(iterator)
        assert slots == list(range(8 * step, 8 * step + 8))
        update(model, optimizer, scheduler, slots)
    folder = tmp_path / "global_step_30"
    (folder / "actor").mkdir(parents=True)
    (folder / "actor/huggingface").mkdir()
    (folder / "actor/huggingface/config.json").write_text('{"model_type":"cpu"}')
    (folder / "actor/fsdp_config.json").write_text('{"FSDP_version":2,"world_size":1}')
    (folder / "actor/lora_train_meta.json").write_text('{"r":2,"lora_alpha":2}')
    torch.save(first.state_dict(), folder / "data.pt")
    files = {
        "model": {key: tensor for key, tensor in model.state_dict().items() if "lora_" in key},
        "optim": optimizer.state_dict(),
        "extra_state": {"lr_scheduler": scheduler.state_dict(), "rng": torch.get_rng_state()},
    }
    for name, value in files.items():
        torch.save(value, folder / "actor" / f"{name}_world_size_1_rank_0.pt")
    callback = build_checkpoint_callback(config)
    with pytest.raises(ValueError, match="complete writes"):
        callback.on_save(trainer=None, global_step=30, checkpoint_dir=folder, async_save=True)
    callback.on_save(trainer=None, global_step=30, checkpoint_dir=folder)
    report = verify_snapshot(folder)
    assert report["optimizer_step"] == report["scheduler_epoch"] == 30
    assert report["nonzero_lora_b"] is True
    archive = runpy.run_path(str(Path(__file__).resolve().parents[1] / "dsw/archive.py"))["archive"]
    destination = tmp_path / "archive"
    copy = archive(folder, destination)
    assert verify_snapshot(copy) == report
    assert (copy / "actor/huggingface/config.json").is_file()
    assert (copy / "actor/lora_train_meta.json").is_file()
    with pytest.raises(ValueError, match="new archive"):
        archive(folder, destination)
    (copy / "actor/lora_train_meta.json").write_text('{"r":3,"lora_alpha":2}')
    with pytest.raises(ValueError, match="LoRA checkpoint metadata"):
        verify_snapshot(copy)
    config.trainer.total_training_steps = 60
    config.trainer.resume_from_path = str(folder)
    config.data.train_files = [uri(tmp_path / "restored.sqlite")]
    assert verify_resume(config, restore=True)["next_slot"] == 240
    assert not list(folder.glob("catalog.sqlite-*"))
    second = loader()
    second.load_state_dict(torch.load(folder / "data.pt", weights_only=False))
    restored = iter(second)
    other, adam, schedule = make_actor()
    state = torch.load(folder / "actor/model_world_size_1_rank_0.pt", weights_only=True)
    loaded = other.load_state_dict(state, strict=False)
    assert not loaded.unexpected_keys and not any("lora_" in k for k in loaded.missing_keys)
    adam.load_state_dict(torch.load(folder / "actor/optim_world_size_1_rank_0.pt", weights_only=False))
    extra = torch.load(folder / "actor/extra_state_world_size_1_rank_0.pt", weights_only=False)
    schedule.load_state_dict(extra["lr_scheduler"])
    assert schedule.last_epoch == 30 and all(state["step"] == 30 for state in adam.state.values())
    for step in range(30, 60):
        slots = next(restored)
        assert slots == list(range(8 * step, 8 * step + 8))
        update(other, adam, schedule, slots)
        update(model, optimizer, scheduler, slots)
    assert schedule.last_epoch == scheduler.last_epoch == 60
    for key, value in model.state_dict().items():
        torch.testing.assert_close(other.state_dict()[key], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match="Existing live"):
        verify_resume(config, restore=True)
    config.actor_rollout_ref.model.lora_rank = 3
    with pytest.raises(ValueError, match="configuration"):
        verify_resume(config)
    config.actor_rollout_ref.model.lora_rank = 2
    torch.save(
        {"adapter.lora_B.weight": torch.tensor(float("nan"))}, folder / "actor/model_world_size_1_rank_0.pt"
    )
    with pytest.raises(ValueError, match="nonfinite"):
        verify_training_state(folder, report["identity"], 30, 240)
    (folder / "data.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_resume(config)
