from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from dreaming_agent_train.trajectory import TrajectoryContractError, validate_trajectories


@pytest.fixture
def trajectory():
    return SimpleNamespace(
        prompt_ids=[1, 2],
        response_ids=[3, 9, 4],
        response_mask=[1, 0, 1],
        response_logprobs=[np.log(0.6), 0.0, np.log(0.5)],
        finished=True,
        reward_score=0.8,
        reward_metrics={"accuracy": 1.0},
        num_turns=2,
        routed_experts={"kept": True},
        extra_fields={"min_global_steps": 5, "max_global_steps": 7, "audit": "keep"},
        response_topk_ids=np.array([[3, 6], [0, 1], [4, 7]], dtype=np.int32),
        response_topk_log_probs=np.log(np.array([[0.6, 0.2], [0.5, 0.5], [0.5, 0.3]], dtype=np.float32)),
        response_support_complete=np.array([False, True, False]),
    )


def run(trajectory, split="train", **kwargs):
    return validate_trajectories(
        (trajectory,),
        task_result=SimpleNamespace(extra_info={"dreaming_split": split}),
        require_topk=True,
        topk_width=2,
        **kwargs,
    )


def test_validation_preserves_objects_arrays_masks_and_reward(trajectory):
    before = deepcopy(trajectory)
    actual = run(trajectory)
    assert actual[0] is trajectory
    for key, value in vars(before).items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(getattr(actual[0], key), value)
        else:
            assert getattr(actual[0], key) == value


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("response_ids", [3.0, 9.0, 4.0], "integer token"),
        ("response_mask", [1, 2, 1], "binary"),
        ("response_mask", [1, 0], "binary"),
        ("response_logprobs", None, "missing sampled"),
        ("response_logprobs", [-0.2, 0.0, float("nan")], "invalid sampled"),
        ("response_logprobs", [-0.2, -0.8, -0.3], "context-token"),
        ("response_topk_ids", None, "only one top-k"),
        ("response_topk_ids", [[3, 3], [0, 1], [4, 7]], "duplicate"),
        ("response_topk_log_probs", [[-0.1, -0.1], [-0.69, -0.69], [-0.1, -0.1]], "mass exceeds"),
        ("response_support_complete", [1, 1, 0], "bool vector"),
        ("extra_fields", {"min_global_steps": 7, "max_global_steps": 5}, "version span"),
        ("response_logprobs", [-0.9, 0.0, np.log(0.5)], "disagrees"),
    ],
)
def test_corrupt_token_trace_is_rejected(trajectory, field, value, match):
    setattr(trajectory, field, value)
    with pytest.raises(TrajectoryContractError, match=match):
        run(trajectory)


def test_validation_exception_requires_explicit_split_provenance(trajectory):
    trajectory.response_topk_ids = trajectory.response_topk_log_probs = None
    trajectory.response_support_complete = None
    with pytest.raises(TrajectoryContractError, match="missing sampler"):
        run(trajectory)
    with pytest.raises(TrajectoryContractError, match="dreaming_split"):
        run(trajectory, split=None)
    assert run(trajectory, split="val")[0] is trajectory


def test_sampled_tail_token_does_not_have_to_appear_in_topk(trajectory):
    trajectory.response_ids[0] = 99
    trajectory.response_logprobs[0] = np.log(0.01)
    assert run(trajectory)[0] is trajectory
