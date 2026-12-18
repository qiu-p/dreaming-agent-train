"""Fail-closed, non-mutating checks at the Gateway -> learner boundary.

All token IDs/log probabilities originate in Gateway's continuous-token path.
This hook never tokenizes text, synthesizes sampled scores, or rewrites masks.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class TrajectoryContractError(ValueError):
    """A trajectory cannot safely enter the learner."""


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _ids(value: Any, name: str) -> np.ndarray:
    array = _array(value)
    if array.ndim != 1 or array.dtype.kind not in "iu" or np.any(array < 0):
        raise TrajectoryContractError(f"{name} must be a vector of non-negative integer token IDs")
    return array


def validate_trajectories(
    trajectories, *, task_result, require_topk: bool = False, topk_width: int = 0, observation_dir=None
):
    """Validate real uni-agent Trajectories and return the same object instances.

    Validation sampling intentionally omits top-k in upstream. The runner must
    attest the dataset split in TaskResult.extra_info; missing provenance never
    silently grants the validation exception. Partial top-k support receipts
    remain optional and are preserved for upstream's head/tail estimator.
    """
    split = (getattr(task_result, "extra_info", None) or {}).get("dreaming_split")
    if split not in {"train", "val", "eval"}:
        raise TrajectoryContractError("TaskResult.extra_info.dreaming_split must be train, val, or eval")
    needs_topk = require_topk and split == "train"
    if needs_topk and (type(topk_width) is not int or topk_width <= 0):
        raise TrajectoryContractError("score centering requires a positive topk_width")
    result = list(trajectories)
    for index, trajectory in enumerate(result):
        prefix = f"trajectory[{index}]"
        prompt = _ids(trajectory.prompt_ids, f"{prefix}.prompt_ids")
        response = _ids(trajectory.response_ids, f"{prefix}.response_ids")
        if not len(prompt) or not len(response):
            raise TrajectoryContractError(f"{prefix} must contain prompt and response tokens")
        mask = _array(trajectory.response_mask)
        if (
            mask.shape != response.shape
            or mask.dtype.kind not in "biu"
            or not np.all((mask == 0) | (mask == 1))
        ):
            raise TrajectoryContractError(f"{prefix}.response_mask must be an aligned binary vector")
        active = mask.astype(bool)
        if not active.any():
            raise TrajectoryContractError(f"{prefix} has no sampled tokens")
        if trajectory.response_logprobs is None:
            raise TrajectoryContractError(f"{prefix} is missing sampled-token log probabilities")
        logprobs = _array(trajectory.response_logprobs)
        if logprobs.shape != response.shape or logprobs.dtype.kind not in "fi":
            raise TrajectoryContractError(f"{prefix}.response_logprobs must align with response_ids")
        if not np.isfinite(logprobs).all() or np.any(logprobs[active] > 1e-5):
            raise TrajectoryContractError(f"{prefix} contains invalid sampled-token log probabilities")
        if np.any(logprobs[~active] != 0):
            raise TrajectoryContractError(f"{prefix} context-token log probabilities must be zero")
        if trajectory.reward_score is not None and not np.isfinite(trajectory.reward_score):
            raise TrajectoryContractError(f"{prefix} reward must be finite")
        raw_ids = trajectory.response_topk_ids
        raw_lps = trajectory.response_topk_log_probs
        if (raw_ids is None) != (raw_lps is None):
            raise TrajectoryContractError(f"{prefix} has only one top-k field")
        if needs_topk and raw_ids is None:
            raise TrajectoryContractError(f"{prefix} is missing sampler top-k for score centering")
        if raw_ids is not None:
            ids, lps = _array(raw_ids), _array(raw_lps)
            if ids.ndim != 2 or ids.shape[0] != len(response) or ids.shape[1] <= 0 or ids.shape != lps.shape:
                raise TrajectoryContractError(f"{prefix} top-k arrays must have shape [response_length, k]")
            if needs_topk and ids.shape[1] != topk_width:
                raise TrajectoryContractError(f"{prefix} top-k width does not match requested width")
            if ids.dtype.kind not in "iu" or np.any(ids < 0):
                raise TrajectoryContractError(f"{prefix} top-k IDs must be non-negative integers")
            if (
                lps.dtype.kind not in "fi"
                or np.isnan(lps).any()
                or np.isposinf(lps).any()
                or np.any(lps > 1e-5)
            ):
                raise TrajectoryContractError(f"{prefix} top-k log probabilities are invalid")
            if not np.isfinite(lps).any(axis=1).all():
                raise TrajectoryContractError(f"{prefix} top-k has a row with no probability mass")
            if np.any(np.exp(lps.astype(np.float64)).sum(axis=1) > 1 + 1e-4):
                raise TrajectoryContractError(f"{prefix} top-k head probability mass exceeds one")
            for row_ids, row_lps in zip(ids, lps, strict=True):
                finite_ids = row_ids[np.isfinite(row_lps)]
                if len(np.unique(finite_ids)) != len(finite_ids):
                    raise TrajectoryContractError(f"{prefix} top-k has duplicate finite-probability IDs")
            for row in np.flatnonzero(active):
                sampled = np.flatnonzero(ids[row] == response[row])
                if len(sampled) and not np.allclose(lps[row, sampled], logprobs[row], atol=1e-4, rtol=1e-4):
                    raise TrajectoryContractError(
                        f"{prefix} sampled-token log probability disagrees with top-k"
                    )
        complete = trajectory.response_support_complete
        if complete is not None:
            complete = _array(complete)
            if raw_ids is None or complete.shape != response.shape or complete.dtype.kind != "b":
                raise TrajectoryContractError(
                    f"{prefix} support receipts must be an aligned bool vector with top-k"
                )
        extra = trajectory.extra_fields or {}
        low, high = extra.get("min_global_steps"), extra.get("max_global_steps")
        if low is not None or high is not None:
            if type(low) is not int or type(high) is not int or low < 0 or low > high:
                raise TrajectoryContractError(f"{prefix} has an invalid model-version span")
    if observation_dir:
        from .observers.rollout import completed

        completed(observation_dir, task_result, result)
    return result
