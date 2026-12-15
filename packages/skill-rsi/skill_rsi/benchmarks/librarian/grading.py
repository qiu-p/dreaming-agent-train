"""Host-side, frozen answerer grading through the original Librarian reward.

The builder never receives this module's request (questions and gold answers).
A killable subprocess bounds upstream blocking HTTP retries as well as async work.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from .runtime import upstream
from .schema import (
    EvaluationConfig,
    EvaluationQuestion,
    SourceDocument,
    validate_snapshot_paths,
)


async def score_snapshot(request: dict[str, Any]) -> dict[str, Any]:
    state_cls, _ = upstream()
    from environments.synthetic_fs.common import ANSWER_PREFIX, STOP_MESSAGE
    from environments.synthetic_fs.reward import SyntheticFilesystemReward
    from environments.synthetic_fs.workspace import ReadOnlyAnswererWorkspaceTools

    config = EvaluationConfig.model_validate(request["evaluation"])
    documents = [SourceDocument.model_validate(item) for item in request["documents"]]
    questions = [
        EvaluationQuestion.model_validate(item) for item in request["questions"]
    ]
    if not questions:
        raise ValueError("at least one host-only evaluation question is required")

    class SmokeReward(SyntheticFilesystemReward):
        """Offline plumbing fixture: answer a fact key by reading synthetic text.

        This is explicitly not a language-model evaluation. It cannot read the
        raw documents or gold answer to manufacture a successful answer.
        """

        async def _run_answerer(self):
            with tempfile.TemporaryDirectory(
                prefix="dream-smoke-answerer-"
            ) as temporary:
                root = self.state.materialize_final_workspace(
                    Path(temporary), mode="synthetic_only"
                )
                tools = ReadOnlyAnswererWorkspaceTools(root)
                paths = sorted(self.state.workspace_path_to_node_id())
                read_paths, texts = [], []
                for path in paths:
                    payload = tools.read_file(path, num_lines=100)
                    read_paths.append(path)
                    texts.append(str(payload["content"]))
                candidate = "Unknown"
                key = self.question.strip().casefold()
                for text in texts:
                    for line in text.splitlines():
                        left, separator, right = line.partition(":")
                        if separator and left.strip().casefold() == key:
                            candidate = right.strip()
                return {
                    "answer_text": f"{ANSWER_PREFIX} {candidate}",
                    "steps": 1,
                    "read_paths": read_paths,
                    "synthetic_chars_read": sum(map(len, texts)),
                    "raw_chars_read": 0,
                    "readme_chars_read": 0,
                    "used_raw_docs": False,
                    "used_readme": False,
                    "prefixed_final_answer": True,
                    "freeform_final_answer": False,
                }

    reward_cls = SmokeReward if config.mode == "smoke" else SyntheticFilesystemReward
    with tempfile.TemporaryDirectory(prefix="dream-grader-") as temporary:
        raw_root = Path(temporary) / "raw_docs"
        for document in documents:
            path = raw_root / document.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(document.content, encoding="utf-8")
        validate_snapshot_paths(request["snapshot"])
        state = state_cls.from_snapshot(request["snapshot"], raw_doc_root=raw_root)
        if state.question_id != request["corpus_id"]:
            raise ValueError("returned snapshot has a different corpus identity")
        if set(state.visible_raw_doc_paths) != {
            document.path for document in documents
        }:
            raise ValueError("returned snapshot has changed the visible document set")
        scores, accuracies, reads = [], [], []
        for question in questions:
            reward = reward_cls(
                state=state,
                question=question.question,
                gold_answer=question.answer,
                reward_mode=config.reward_mode,
                answerer_backend=config.answerer.backend,
                answerer_model=config.answerer.model,
                answerer_base_url=config.answerer.base_url,
                answerer_api_key_env=config.answerer.api_key_env,
                judge_backend=config.judge.backend,
                judge_model=config.judge.model,
                judge_base_url=config.judge.base_url,
                judge_api_key_env=config.judge.api_key_env,
                terminal_answerer_repeats=config.repeats,
                answerer_max_turns=config.max_turns,
                answerer_max_output_tokens=config.answerer.max_output_tokens,
                judge_max_output_tokens=config.judge.max_output_tokens,
                answerer_temperature=0,
                answerer_workspace_mode="synthetic_only",
                # Deliberately terminal-only: no imitation of per-turn rewards.
                step_penalty=0,
                termination_penalty=0,
                raw_docs_penalty=0,
                empty_synthetic_penalty=0,
                filesystem_maturity_scale=0,
                mature_stop_bonus=0,
                synthetic_success_bonus=0,
                synthetic_usage_bonus=0,
                raw_usage_ratio_penalty=0,
                answerability_delta_reward_scale=0,
                terminal_reward_clip_min=0,
                terminal_reward_clip_max=1,
            )
            # Explicit terminal-state scoring; this is not the builder's transcript.
            value, metrics = await reward(
                [{"role": "assistant", "content": STOP_MESSAGE}]
            )
            if metrics.get("answerer_error_rate", 0) or metrics.get(
                "judge_error_rate", 0
            ):
                raise RuntimeError(
                    "fixed answerer/judge failed; do not train on an infrastructure-error reward"
                )
            scores.append(value)
            accuracies.append(metrics["correct"])
            reads.append(metrics["synthetic_read_count"])
        return {
            "reward": sum(scores) / len(scores),
            "accuracy": sum(accuracies) / len(accuracies),
            "questions": len(scores),
            "synthetic_reads": sum(reads),
            "evaluation_mode": config.mode,
            "active_files": len(state.active_records()),
        }


async def grade_in_subprocess(
    request: dict[str, Any], timeout: float
) -> dict[str, Any]:
    config = EvaluationConfig.model_validate(request["evaluation"])
    executable = (
        config.python_executable
        or os.environ.get("SKILL_RSI_LIBRARIAN_PYTHON")
        or sys.executable
    )
    with tempfile.TemporaryDirectory(prefix="dream-private-grade-") as temporary:
        path = Path(temporary) / "request.json"
        path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
        path.chmod(0o600)
        process = await asyncio.create_subprocess_exec(
            executable,
            "-m",
            "skill_rsi.benchmarks.librarian.grading",
            str(path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _stderr = await asyncio.wait_for(
                process.communicate(), timeout=timeout
            )
        except BaseException:
            if process.returncode is None:
                process.kill()
            await process.communicate()
            raise
        if process.returncode != 0:
            # Upstream exceptions may embed hidden answers or credentials. Never
            # propagate their stderr into public rollout receipts or transcripts.
            raise RuntimeError(
                f"Librarian grading process failed (exit {process.returncode})"
            )
        return json.loads(stdout)


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(asyncio.run(score_snapshot(request)), ensure_ascii=False))


if __name__ == "__main__":
    main()
