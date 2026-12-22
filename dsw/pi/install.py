"""Install one DSW experiment into an unpacked, unmodified source archive."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = ROOT / "configs/experiments/librarian"


def configure(mode):
    for name in ("benchmark", "heldout"):
        path = CONFIG / f"{name}.json"
        data = json.loads(path.read_text())
        benchmark = data["benchmark"]
        for key in ("image", "network"):
            benchmark.pop(key, None)
        benchmark["grader_python"] = str(ROOT / "grade-local.sh")
        path.write_text(json.dumps(data, indent=2) + "\n")
    for name in ("pi-smoke", "pi-30", "pi-60"):
        path = CONFIG / f"{name}.yaml"
        data = yaml.safe_load(path.read_text())
        data["model"]["path"] = str(ROOT / "models/Qwen3-14B")
        (pi,) = [h for h in data["data"]["harnesses"] if h["name"] == "pi"]
        data["data"]["harnesses"] = [pi]
        harness = pi["agent"]["harness"]
        harness.pop("runtime")
        harness.update(command=[str(ROOT / "pi-local.sh")], version="pi-sdk@1.10.0+dsw-local-v1")
        path.write_text(yaml.safe_dump(data, sort_keys=False))

    path = CONFIG / "evaluation.yaml"
    data = yaml.safe_load(path.read_text())
    by_id = {m["id"]: m for m in data["models"]}
    models = [by_id["base"]] if mode == "native" else []
    for step in (30, 60):
        m = by_id[f"pi-{step}"]
        m["model_name"] = f"pi_rl{step}" if mode == "native" else f"{mode.upper()}{step}"
        if mode != "native":
            m["id"] = m["model_name"]
        m["checkpoint_id"] = f"{ROOT.name}@global_step_{step}"
        models.append(m)
    by_id["base"]["model_name"] = "base"
    for m in models:
        m["base_url"] = "http://127.0.0.1:18450/v1"
    data["models"] = models
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def install(mode):
    if Path.cwd().resolve() != ROOT or any((p / ".git").exists() for p in (ROOT, *ROOT.parents)):
        raise RuntimeError("Run only from an isolated git archive outside any checkout")
    if any((ROOT / name).exists() for name in (".pi-mode", "state", "runs", "pi-local.sh", "grade-local.sh")):
        raise RuntimeError("Use a fresh deployment per experiment")
    patches = ["native"]
    copies = {HERE / name: ROOT / name for name in ("pi-local.sh", "grade-local.sh")}
    if mode != "native":
        patches.extend(["credit", mode])
        src = ROOT / "src/dreaming_agent_train"
        copies.update(
            {
                HERE / "credit_common.py": src / "credit_common.py",
                HERE / mode / "ca_backend.py": src / "ca_backend.py",
                HERE / mode / "ca_turns.py": ROOT / "packages/skill-rsi/skill_rsi/rollout/ca_turns.py",
            }
        )
    for target in copies.values():
        if target.exists() or target.resolve() != target:
            raise RuntimeError(f"Unexpected deployment path: {target}")
    cmd = ["git", "-c", "core.autocrlf=false", "apply", "--no-index", "--whitespace=error"]
    for name in patches:
        patch = str(HERE / "patches" / f"{name}.patch")
        for args in (["--check"], []):
            subprocess.run([*cmd, *args, patch], check=True)
    for source, target in copies.items():
        shutil.copyfile(source, target)
        if target.suffix == ".sh":
            target.chmod(0o700)
    configure(mode)
    (ROOT / ".pi-mode").write_text(mode + "\n")
    print(f"Installed {mode} in {ROOT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["native", "ca", "sc"])
    install(parser.parse_args().mode)
