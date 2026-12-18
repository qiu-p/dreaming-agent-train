"""Run the pinned Uni-Agent ReAct loop inside the public task environment."""

import argparse
import asyncio
import json
import math
import os
import re
from pathlib import Path


async def run_structured(config, session, prompt, *, seed=None, compaction=None):
    """Use Uni-Agent's real ReAct loop and dispatch through the task interpreter."""
    from uni_agent.agents.react.agent import ReActAgent
    from uni_agent.tools.base import TOOL_REGISTRY, Tool, ToolResult, register_tool

    from skill_rsi.rollout.compaction import compact

    class BoundTool(Tool):
        def schema(self):
            return self.function_schema

        async def run(self, args, *, timeout=None):
            result = await self.sandbox.call(self.name, args, timeout)
            return ToolResult(text=result.text, status=result.status)

    class SeededModel:
        def __init__(self, model, step):
            self.model = model
            self.step = step

        async def query(self, messages, *, sampling_params):
            return await self.model.query(messages, sampling_params={
                **sampling_params, "temperature": 1.0, "top_p": 1.0, "top_k": -1,
                "seed": (seed + self.step - 1) % 2147483647,
                "chat_template_kwargs": {"enable_thinking": False},
            })

    class StructuredReAct(ReActAgent):
        async def step(self, cfg, model, toolbox, transcript, info):
            if await compact(transcript, info["total_tokens"], compaction):
                info["compactions"] = info.get("compactions", 0) + 1
            if seed is not None:
                model = SeededModel(model, info["steps"])
            reason = await super().step(cfg, model, toolbox, transcript, info)
            if session.failed:
                raise RuntimeError("Task tool worker failed")
            if (reason == "finished" and transcript[-1]["role"] == "assistant"
                    and re.search(r"</?tool_call(?:[>\s]|$)", transcript[-1].get("content") or "", re.I)):
                reason = "unparsed_tool_call"
            info["termination_reason"] = "max_steps" if reason == "completed" else reason
            return reason

    # Uni-Agent's registry is process-wide. Scope each binding to this run.
    registered = []
    try:
        for schema in session.schemas:
            name = schema["function"]["name"]
            key = f"skill_rsi_{id(session)}_{name}"
            cls = type("TaskTool", (BoundTool,), {"name": name, "function_schema": schema})
            register_tool(key)(cls)
            registered.append(key)
        config.tools = [{"name": key} for key in registered]
        outcome = await StructuredReAct(config).run(
            sandbox=session, messages=[{"role": "user", "content": prompt}],
        )
        outcome.info.setdefault("compactions", 0)
        return outcome
    finally:
        for key in registered:
            TOOL_REGISTRY.pop(key)


async def run(args):
    from uni_agent.agents.react.agent import ReActAgent, ReActConfig
    from uni_agent.sandbox import LocalSandbox

    workspace = Path(os.environ["SKILL_RSI_WORKSPACE"]).resolve(strict=True)
    prompt = Path(os.environ["SKILL_RSI_PROMPT_FILE"]).read_text(encoding="utf-8")
    config = ReActConfig(
        model={
            "base_url": os.environ["OPENAI_BASE_URL"],
            "api_key": os.environ["OPENAI_API_KEY"],
            "model_name": os.environ["SKILL_RSI_MODEL"],
        },
        tools=[{"name": "stateful_shell", "command_timeout": args.action_timeout}],
        max_steps=args.max_steps,
        action_timeout=args.action_timeout,
        timeout_budget=args.timeout_budget,
    )
    if os.environ.get("SKILL_RSI_TASK_TOOLS"):
        from skill_rsi.rollout.compaction import from_environment
        from skill_rsi.rollout.tools import ToolSession

        config.sampling_params_override.max_tokens_per_turn = args.max_tokens
        seed = os.environ.get("SKILL_RSI_ROLLOUT_SEED")
        async with ToolSession(workspace) as session:
            return await run_structured(
                config, session, prompt, seed=int(seed) if seed is not None else None,
                compaction=from_environment(),
            )
    async with LocalSandbox() as sandbox:
        return await ReActAgent(config).run(
            sandbox=sandbox, messages=[{"role": "user", "content": prompt}], workdir=str(workspace),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--action-timeout", type=float, default=120)
    parser.add_argument("--timeout-budget", type=int, default=3)
    args = parser.parse_args(argv)
    if (args.max_steps <= 0 or args.max_tokens <= 0 or not math.isfinite(args.action_timeout)
            or args.action_timeout <= 0 or args.timeout_budget < 0):
        raise ValueError("step/action budgets must be positive and timeout budget nonnegative")
    outcome = asyncio.run(run(args))
    result = json.dumps(
        {"schema": "skill-rsi.harness-result.v1", "finished": outcome.finished, "info": outcome.info},
        ensure_ascii=False, allow_nan=False,
    )
    line = "SKILL_RSI_HARNESS_RESULT " + result
    if len(line.encode("utf-8")) + 1 > 64 * 1024:
        raise ValueError("harness result exceeds 64 KiB")
    print(line)
    # Step/timeout budget exhaustion is a valid unfinished attempt. Actual loop
    # failures carry info.error; never publish them as known-reward rollouts.
    return 1 if "error" in outcome.info else 0


if __name__ == "__main__":
    raise SystemExit(main())
