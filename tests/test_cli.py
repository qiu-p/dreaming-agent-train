import json
from pathlib import Path

import yaml

from dreaming_agent_train.cli import main


def test_cli_import_plan_and_backup(tmp_path, capsys):
    root = Path(__file__).resolve().parents[1]
    catalog = tmp_path / "catalog.sqlite"
    source = tmp_path / "tasks.jsonl"
    source.write_text(
        json.dumps(
            {
                "task_id": "heldout",
                "revision": 1,
                "split": "eval",
                "task": {"name": "test", "prompt": [{"role": "user", "content": "build"}]},
            }
        )
        + "\n"
    )
    prefix = ["--project", str(root)]
    assert main([*prefix, "import-tasks", str(source), "--catalog", str(catalog)]) == 0
    assert json.loads(capsys.readouterr().out)["inserted"] == 1
    recipe = yaml.safe_load((root / "configs/training-h20-fsdp2.yaml").read_text())
    recipe["data"]["catalog"] = str(catalog)
    recipe["data"]["validation"] = str(tmp_path / "eval.jsonl")
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    assert main([*prefix, "eval-plan", "--config", str(path)]) == 0
    plan = [json.loads(line) for line in (tmp_path / "eval.jsonl").read_text().splitlines()]
    assert len(plan) == len([h for h in recipe["data"]["harnesses"] if h.get("evaluate", True)])
    assert (
        main(
            [
                *prefix,
                "backup-catalog",
                "--catalog",
                str(catalog),
                "--output",
                str(tmp_path / "backup.sqlite"),
            ]
        )
        == 0
    )
    assert (tmp_path / "backup.sqlite").is_file()
