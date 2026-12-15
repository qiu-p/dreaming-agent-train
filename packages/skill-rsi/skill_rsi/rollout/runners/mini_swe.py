"""Run native Mini SWE against a Capture session; the agent owns its loop."""

import argparse
import json
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-limit", type=int, default=32)
    parser.add_argument("--action-timeout", type=float, default=120)
    args = parser.parse_args(argv)
    if args.step_limit <= 0 or args.action_timeout <= 0:
        raise ValueError("step limit and action timeout must be positive")
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.litellm_model import LitellmModel

    workspace = Path(os.environ["SKILL_RSI_WORKSPACE"]).resolve(strict=True)
    prompt = Path(os.environ["SKILL_RSI_PROMPT_FILE"]).read_text(encoding="utf-8")
    model = LitellmModel(
        model_name="openai/" + os.environ["SKILL_RSI_MODEL"],
        model_kwargs={
            "api_base": os.environ.get("OPENAI_BASE_URL")
            or os.environ["SKILL_RSI_CAPTURE_URL"].rstrip("/") + "/v1",
            "api_key": os.environ.get("OPENAI_API_KEY")
            or os.environ["SKILL_RSI_CAPTURE_SESSION"],
            "drop_params": True,
        },
        cost_tracking="ignore_errors",
    )
    environment = LocalEnvironment(
        cwd=str(workspace),
        timeout=args.action_timeout,
        env={"PAGER": "cat", "GIT_PAGER": "cat"},
    )
    agent = DefaultAgent(
        model,
        environment,
        step_limit=args.step_limit,
        cost_limit=0,
        system_template="You complete the provided task using a computer shell. Follow the task's constraints.",
        instance_template=(
            "{{task}}\n\nExplain the next action briefly, then use the native bash tool with a command argument. "
            "Commands run in fresh subshells; retain the initial workspace path when changing directories. "
            "Once the task is complete, invoke bash with exactly: echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT. "
            "This ends the episode."
        ),
    )
    outcome = agent.run(task=prompt)
    print(
        json.dumps(
            {
                "exit_status": outcome.get("exit_status"),
                "submission": outcome.get("submission", ""),
            }
        )
    )
    status = outcome.get("exit_status")
    print("SKILL_RSI_HARNESS_RESULT " + json.dumps({
        "schema": "skill-rsi.harness-result.v1", "finished": status == "Submitted",
        "info": {"exit_status": status},
    }, allow_nan=False))
    return 0 if status in {"Submitted", "LimitsExceeded"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
