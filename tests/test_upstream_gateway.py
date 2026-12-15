"""Exercise the real Gateway's continuous-token path with a deterministic backend."""

import math

import numpy as np
import pytest

pytest.importorskip("uni_agent")
pytest.importorskip("verl")

from uni_agent.gateway.adapters.openai_chat import openai_to_internal  # noqa: E402
from uni_agent.gateway.session import GatewaySession, MessageCodec, SessionHandle  # noqa: E402
from uni_agent.tasks import TaskResult  # noqa: E402
from verl.workers.rollout.replica import TokenOutput  # noqa: E402

from dreaming_agent_train.trajectory import validate_trajectories  # noqa: E402

pytestmark = pytest.mark.upstream


class NonRoundtrippingTokenizer:
    """Backend IDs 1000/1001 decode to A/B, but re-encoding gives 65/66."""

    eos_token_id = 10

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join({1000: "A", 1001: "B"}.get(int(i), chr(int(i))) for i in ids)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kwargs):
        rendered = "".join(f"{m['role']}:{m.get('content', '')}\n" for m in messages)
        rendered += "assistant:" if add_generation_prompt else ""
        return self.encode(rendered) if tokenize else rendered


class Backend:
    def __init__(self):
        self.prompts = []

    async def generate(self, *, prompt_ids, **kwargs):
        token = 1000 + len(self.prompts)
        self.prompts.append(list(prompt_ids))
        return TokenOutput(
            token_ids=[token],
            log_probs=[math.log(0.6)],
            stop_reason="completed",
            extra_fields={
                "response_topk_ids": np.array([[token, token + 10]], dtype=np.int32),
                "response_topk_log_probs": np.log(np.array([[0.6, 0.2]], dtype=np.float32)),
                "response_support_complete": np.array([False]),
                "min_global_steps": len(self.prompts),
                "max_global_steps": len(self.prompts),
            },
        )


@pytest.mark.asyncio
async def test_gateway_does_not_retokenize_sampled_ids_across_tool_turns():
    tokenizer = NonRoundtrippingTokenizer()
    session = GatewaySession(
        SessionHandle("sample"),
        MessageCodec(tokenizer),
        sampling_params={"logprobs": True, "topk_log_probs": 2},
    )
    backend = Backend()
    messages = [{"role": "user", "content": "question"}]
    for turn in (
        messages,
        [*messages, {"role": "assistant", "content": "A"}, {"role": "tool", "content": "observation"}],
    ):
        internal = openai_to_internal(
            {"model": "policy", "messages": turn},
            base_sampling_params=dict(session.sampling_params),
            allowed_sampling_keys=frozenset({"max_tokens", "stop"}),
        )
        await session.run_generation(internal, backend)
    trajectories = await session.finalize()
    result = TaskResult(reward=1.0, finished=True, extra_info={"dreaming_split": "train"})
    for trajectory in trajectories:
        trajectory.reward_score = result.reward
        trajectory.finished = result.finished
    validated = validate_trajectories(trajectories, task_result=result, require_topk=True, topk_width=2)
    assert len(validated) == 1
    trajectory = validated[0]
    active = np.array(trajectory.response_mask, dtype=bool)
    assert np.array(trajectory.response_ids)[active].tolist() == [1000, 1001]
    assert not active.all()  # Interstitial tool observation is masked.
    assert 1000 in backend.prompts[1]
    assert tokenizer.encode(tokenizer.decode([1000])) != [1000]
    assert trajectory.response_topk_ids[active, 0].tolist() == [1000, 1001]
    assert trajectory.extra_fields["min_global_steps"] == 1
    assert trajectory.extra_fields["max_global_steps"] == 2
    # Continue through the actual trainer adapter: logits row P-1 predicts the
    # first response token; all sampled sidecars and stale-version tags survive.
    from uni_agent.framework.framework import GatewayAgentFramework

    framework = GatewayAgentFramework(gateway_manager=object(), runner_registry={}, processor=None)
    fields, tags = framework._trajectory_to_tq_field_and_tag(
        trajectory=trajectory,
        sample_fields={},
        session_index=0,
        global_steps=2,
        uid="test-prompt",
    )
    prompt_length = len(trajectory.prompt_ids)
    assert fields["responses"].tolist() == trajectory.response_ids
    assert fields["loss_mask"].tolist() == trajectory.response_mask
    np.testing.assert_allclose(fields["rollout_log_probs"].numpy(), trajectory.response_logprobs)
    assert fields["rollout_topk_ids"][prompt_length - 1, 0].item() == 1000
    assert tags["min_global_steps"] == 1 and tags["max_global_steps"] == 2
    assert fields["rm_scores"].sum().item() == 1.0


def test_gateway_training_topk_and_validation_exception_use_actual_partition_logic():
    from omegaconf import OmegaConf
    from uni_agent.framework.framework import GatewayAgentFramework

    config = OmegaConf.create(
        {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "calculate_log_probs": True,
            "topk_log_probs": 32,
            "val_kwargs": {"temperature": 0.0, "top_p": 1.0, "top_k": -1},
        }
    )
    train = GatewayAgentFramework._build_sampling_params_from_config(
        config=config, partition_id="train", sample_fields={}
    )
    val = GatewayAgentFramework._build_sampling_params_from_config(
        config=config, partition_id="val", sample_fields={}
    )
    assert train["topk_log_probs"] == 32
    assert "topk_log_probs" not in val
    assert val["logprobs"] is True
