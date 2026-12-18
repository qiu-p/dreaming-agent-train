"""Read-only checks on the GPU node that will own the training catalogue."""

import argparse
import json
import subprocess
from pathlib import Path

from dreaming_agent_train.data import Catalog
from dreaming_agent_train.data.sampling import SamplingPlan
from dreaming_agent_train.integrations.verl import require_integration
from dreaming_agent_train.observers.checkpoint import verify_resume
from dreaming_agent_train.training import compose_recipe, load_recipe


def check(recipe, upstream):
    import torch
    from skill_rsi.rollout.suites import load_frozen_suite

    config = compose_recipe(recipe, upstream)
    require_integration(config, upstream)
    data = recipe["data"]
    if not Path(data["validation"]).is_file():
        raise ValueError("Missing frozen evaluation plan")
    path = Path(data["catalog"])
    restoring = config.trainer.resume_mode == "resume_path"
    if restoring:
        verify_resume(config)
        path = Path(config.trainer.resume_from_path) / "catalog.sqlite"
    if not path.is_file():
        raise ValueError("Missing training catalogue")
    # Read the checkpoint catalogue without opening a writable WAL connection.
    import sqlite3

    flags = "?mode=ro&immutable=1" if restoring else "?mode=ro"
    db = sqlite3.connect(path.resolve().as_uri() + flags, uri=True)
    try:
        records = Catalog._latest(db, "train", True)
    finally:
        db.close()
    if not records:
        raise ValueError("Empty training catalogue")
    SamplingPlan.load(data.get("sampling")).identity(records, data["slots"])
    images = set()
    suites = {}
    for record in records:
        task = record.task
        if task["name"] != "skill_rsi_suite":
            continue
        manifest = task["suite_manifest"]
        if manifest not in suites:
            suites[manifest] = load_frozen_suite(manifest)
        suite = suites[manifest]
        if suite.digest != task["suite_sha256"]:
            raise ValueError("Frozen suite identity changed")
        row = suite.task_record(task["task_id"])
        if row["execution"]["kind"] == "docker":
            images.add(row["execution"]["image"])
    for item in data["harnesses"]:
        runtime = item["agent"].get("harness", {}).get("runtime")
        if runtime:
            images.add(runtime["image"])
    resolved = {
        name: subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", name], timeout=30, text=True
        ).strip()
        for name in sorted(images)
    }
    required = recipe["trainer"]["gpus_per_node"]
    if torch.cuda.device_count() < required:
        raise ValueError(f"Training requires {required} visible GPUs per trainer node")
    return {
        "run": recipe["run_id"],
        "training_tasks": len(records),
        "images": resolved,
        "visible_gpus": torch.cuda.device_count(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(check(load_recipe(args.config), Path(__file__).resolve().parents[1] / "vendor/uni-agent"))
    )
