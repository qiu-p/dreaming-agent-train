"""Exercise global mask agreement with two real CPU distributed workers."""

import shutil
from pathlib import Path

import pytest

from dreaming_agent_train.integrations.verl import (
    aggregate_metrics,
    guarded_loss,
    patch_status,
    valid_batches,
)


@pytest.fixture
def patch_checkout(tmp_path):
    source = Path(__file__).resolve().parents[1] / "vendor/uni-agent/verl"
    if not (source / ".dreaming-source.json").exists() or not shutil.which("git"):
        pytest.skip("Requires bootstrapped verl and git")
    import json

    manifest = json.loads((Path(__file__).resolve().parents[1] / "patches/verl/manifest.json").read_text())
    for name in [".dreaming-source.json", *manifest["files"]]:
        dest = tmp_path / "verl" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, dest)
    return tmp_path, dest


def test_verified_patch_round_trip(patch_checkout):
    tmp_path, dest = patch_checkout
    assert patch_status(tmp_path, "apply")["status"] == "patched"
    assert patch_status(tmp_path, "apply")["status"] == "patched"
    assert patch_status(tmp_path, "revert")["status"] == "original"
    dest.write_text("different")
    with pytest.raises(ValueError, match="hash"):
        patch_status(tmp_path, "apply")


@pytest.mark.upstream
def test_patched_loss_reads_guard_from_real_tensor_dict(patch_checkout):
    import runpy
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("verl")
    from verl.utils import tensordict_utils as tu

    root, _ = patch_checkout
    patch_status(root, "apply")
    module = runpy.run_path(str(root / "verl/verl/trainer/ppo/score_centering.py"))
    data = tu.get_tensordict({"response_mask": torch.zeros(2, 1, dtype=torch.bool)})
    tu.assign_non_tensor(data, dreaming_guard_empty=True, batch_num_tokens=3)
    output = {k: torch.randn((2, 1), requires_grad=True) for k in ("log_probs", "sc_correction")}
    config = SimpleNamespace(policy_loss={"rollout_correction": {"score_centering": True}})
    loss, stats = module["score_centering_ppo_loss"](config, output, data)
    loss.backward()
    assert loss.item() == 0 and stats["actor/empty_microbatch"].values == [1.0]
    assert all(value.grad is not None and not value.grad.any() for value in output.values())


def _rank(rank, rendezvous):
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        masks = [torch.tensor([False]), torch.tensor([rank == 1]), torch.tensor([True])]
        batches = [{"response_mask": m} for m in masks]
        batches[1] = {"loss_mask": masks[1]}
        kept, skipped = valid_batches(iter(batches), None, "cpu")
        assert skipped == 1 and kept[0] is batches[1] and kept[1] is batches[2]
        with pytest.raises(RuntimeError, match="globally valid"):
            valid_batches(batches[:1], None, "cpu")
    finally:
        dist.destroy_process_group()


def test_distributed_mask_agreement(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    torch.multiprocessing.spawn(_rank, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


def test_empty_shard_preserves_backward_and_diagnostic_means():
    torch = pytest.importorskip("torch")
    pytest.importorskip("verl")
    from verl.utils.metric.utils import AggregationType, Metric

    output = {
        name: torch.tensor([float("-inf"), 0.4], requires_grad=True)
        for name in ("log_probs", "sc_correction")
    }
    data = {"response_mask": torch.zeros(2, dtype=torch.bool), "batch_num_tokens": 2}
    loss, metrics = guarded_loss(None, None, output, data, None)
    loss.backward()
    assert loss.item() == 0 and all(torch.equal(v.grad, torch.zeros_like(v)) for v in output.values())
    assert metrics["actor/empty_microbatch"].values == [1.0]
    data["batch_num_tokens"] = 0
    with pytest.raises(RuntimeError, match="globally valid"):
        guarded_loss(None, None, output, data, None)
    a = Metric(value=1.0, aggregation=AggregationType.MEAN)
    b = Metric(value=2.0, aggregation=AggregationType.MEAN)
    b.append(3.0)
    assert aggregate_metrics([a, b]) == 2.0
