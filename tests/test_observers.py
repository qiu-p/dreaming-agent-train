"""Verify the pinned replay and metric call signatures on an isolated trainer."""

import json
from types import SimpleNamespace

import pytest

from dreaming_agent_train.observers.rollout import completed, install


def test_only_training_metadata_is_recorded(tmp_path):
    info = {
        "dreaming_split": "val",
        "dreaming": {"slot": 0, "task_id": "test", "harness": "pi", "group_id": "group"},
        "private": "never_record",
    }
    result = SimpleNamespace(extra_info=info, finished=True, reward=0.5, accuracy=0.5)
    trajectories = [SimpleNamespace(response_mask=[1, 0, 1]), SimpleNamespace(response_mask=[1])]
    completed(tmp_path, result, trajectories)
    assert not list(tmp_path.iterdir())
    info["dreaming_split"] = "train"
    completed(tmp_path, result, trajectories)
    (path,) = (tmp_path / "rollouts").glob("*.json")
    metadata = json.loads(path.read_text())
    assert "never_record" not in path.read_text()
    assert metadata["trajectories"] == 2 and metadata["sampled_tokens"] == 3


@pytest.mark.upstream
def test_observe_one_step_with_real_tensordict(tmp_path):
    pytest.importorskip("verl")
    import numpy as np
    from omegaconf import OmegaConf
    from verl.utils import tensordict_utils as tu

    config = OmegaConf.create(
        {
            "data": {
                "train_batch_size": 2,
                "dreaming": {
                    "observers": {
                        "rollout": {"enabled": True, "verify_groups": True},
                    }
                },
            },
            "trainer": {"default_local_dir": str(tmp_path)},
            "actor_rollout_ref": {"rollout": {"n": 2}},
        }
    )
    keys = ["a_0_0", "a_0_1", "a_1_0", "b_0_0", "b_1_0"]
    tags = [{"min_global_steps": 1, "max_global_steps": 1}] * len(keys)
    selection = SimpleNamespace(keys=keys, tags=tags)
    replay = SimpleNamespace(_materialize_batch=lambda *args: selection)
    trainer = SimpleNamespace(
        config=config,
        global_steps=1,
        replay_buffer=replay,
        _submit_batch_to_rollout=lambda batch: len(batch),
        _compute_metrics=lambda batch, metrics, *args: metrics.update({"reward": 0.75, "NaN": float("nan")}),
    )
    install(trainer)
    install(trainer)
    batch = tu.get_tensordict(
        {"uid": np.array(["a", "b"], dtype=object), "index": np.array([0, 1], dtype=object)}
    )
    assert trainer._submit_batch_to_rollout(batch) == 2
    assert replay._materialize_batch("train", ["b", "a"], {}) is selection
    trainer._compute_metrics(selection, {}, {}, 1, 0)
    folder = tmp_path / "observations/step_1"
    events = [json.loads(p.read_text()) for p in folder.glob("*.json")]
    assert len(events) == 3
    by_event = {event["event"]: event for event in events}
    assert by_event["submitted"]["slots"] == [0, 1]
    assert by_event["selected"]["slots"] == [1, 0]
    assert by_event["selected"]["keys"] == keys
    assert by_event["completed"]["metrics"] == {"reward": 0.75}
    trainer.global_steps = 2
    with pytest.raises(ValueError, match="slots"):
        trainer._submit_batch_to_rollout(batch)
