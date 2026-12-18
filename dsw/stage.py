"""Assemble the original DSW layout in a new directory. No network or training."""

import argparse
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def stage(profile: str, target: Path) -> None:
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    code = target / "dreaming-agent-train"
    code.mkdir()
    for name in ("pyproject.toml", "upstream.lock.json"):
        copyfile(PROJECT / name, code / name)
    trees = ["src", "configs", "tests", "packages/skill-rsi/skill_rsi"]
    if profile == "pi":
        trees.append("harnesses/pi")
    for tree in trees:
        for src in (PROJECT / tree).rglob("*"):
            rel = src.relative_to(PROJECT)
            if {"__pycache__", "node_modules", ".pytest_cache"} & set(rel.parts):
                continue
            if not src.is_file() or src.suffix not in {".py", ".json", ".yaml", ".ts", ".jinja", ".txt"}:
                continue
            if profile == "react" and src.name in {"pi_runner.py", "test_pi_gateway.py", "test_pi_dsw.py"}:
                continue
            dst = code / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            copyfile(src, dst)
    for name in ("pyproject.toml", "README.md", "LICENSE", "MANIFEST.in"):
        rel = Path("packages/skill-rsi") / name
        copyfile(PROJECT / rel, code / rel)
    for src in (HERE / profile).iterdir():
        if src.is_file() and src.suffix in {".py", ".sh", ".html", ".md"}:
            copyfile(src, target / src.name)
    (target / "runs").mkdir()
    if profile == "react":
        for name in ("dsw_observe.py", "dsw_runner.py"):
            copyfile(HERE / profile / "overrides" / name, code / "src/dreaming_agent_train" / name)
        # archive85.py publishes these two source bundles alongside the first checkpoint.
        bundles = {
            "formal85.zip": ["paired.py", "helper.py", "formal_observe.py", "train85.py", "launch85.sh",
                             "dreaming-agent-train/src/dreaming_agent_train/dsw_observe.py"],
            "monitor85.zip": ["archive85.py", "status85.py", "snapshot.py"],
        }
        for archive, names in bundles.items():
            with ZipFile(target / archive, "x", ZIP_DEFLATED) as bundle:
                for name in names:
                    bundle.write(target / name, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("pi", "react"))
    parser.add_argument("target", type=Path, help="New experiment directory outside the repository")
    args = parser.parse_args()
    dest = args.target.resolve()
    if dest.is_relative_to(PROJECT):
        parser.error("Choose a new directory outside the repository")
    stage(args.profile, dest)
    print(f"Staged {args.profile} source at {dest}")
