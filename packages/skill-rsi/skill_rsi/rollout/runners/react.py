"""Run the pinned Uni-Agent ReAct loop inside the public task environment."""

import argparse
import asyncio
import json
import math
import os
from pathlib import Path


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
    async with LocalSandbox() as sandbox:
        return await ReActAgent(config).run(
            sandbox=sandbox, messages=[{"role": "user", "content": prompt}], workdir=str(workspace),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=32)
    parser.add_argument("--action-timeout", type=float, default=120)
    parser.add_argument("--timeout-budget", type=int, default=3)
    args = parser.parse_args(argv)
    if (args.max_steps <= 0 or not math.isfinite(args.action_timeout)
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
