import collections
import json
import math
import statistics
import sys
from pathlib import Path

from dreaming_agent_train.observers.checkpoint import verify_snapshot


def read(p):
    return json.loads(Path(p).read_text())


def audit(name):
    d = Path("runs/librarian") / name
    begin, last = {"pi-smoke": (0, 1), "pi-30": (0, 30), "pi-60": (30, 60)}[name]
    report = verify_snapshot(d / f"global_step_{last}")
    assert (
        report["nonzero_lora_b"]
        and report["optimizer_step"] >= last
        and report["journal"]["next_slot"] == 8 * last
    )
    assert (
        report["identity"]["mode"] == "sync"
        and report["identity"]["n"] == 4
        and report["identity"]["world_size"] == 2
    )
    order = read("state/librarian/inputs/order.json")
    obs = d / "observations"
    slots = collections.defaultdict(list)
    for p in (obs / "rollouts").glob("*.json"):
        x = read(p)
        assert x["task_id"] == order[x["slot"]] and x["harness"] == "pi"
        assert x["reward"] in (0, 0.25, 0.5, 0.75, 1) and x["sampled_tokens"] > 0
        r = read(x["receipt"])
        assert r["status"] == "completed" and r["reward"] == x["reward"]
        slots[x["slot"]].append(x)
    records = []
    for step in range(begin + 1, last + 1):
        events = {read(p)["event"]: read(p) for p in (obs / f"step_{step}").glob("*.json")}
        batch = list(range((step - 1) * 8, step * 8))
        assert events["submitted"]["slots"] == sorted(events["selected"]["slots"]) == batch
        assert all(len(slots[j]) == 4 for j in batch)
        group = [x for j in batch for x in slots[j]]
        segments = sum(x["trajectories"] for x in group)
        assert segments == len(events["selected"]["keys"])
        metrics = events["completed"]["metrics"]
        grad = metrics["actor/grad_norm"]
        assert math.isfinite(grad)
        spread = sum(len({x["reward"] for x in slots[j]}) > 1 for j in batch)
        records.append(
            dict(
                step=step,
                episodes=len(group),
                mean_reward=statistics.mean(x["reward"] for x in group),
                finished=sum(x["finished"] for x in group),
                variable_groups=spread,
                segments=segments,
                tokens=sum(x["sampled_tokens"] for x in group),
                grad=grad,
            )
        )
    if name == "pi-smoke":
        assert grad > 0 and spread > 0 and len(slots) == 8
        import torch

        for rank in range(2):
            weights = torch.load(
                d / f"global_step_1/actor/model_world_size_2_rank_{rank}.pt",
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )
            assert any(t.to_local().count_nonzero().item() for k, t in weights.items() if "lora_B" in k)
    result = dict(
        run=name,
        optimizer_step=report["optimizer_step"],
        cursor=report["journal"]["next_slot"],
        steps=records,
    )
    (d / "audit.json").write_text(json.dumps(result, indent=2))
    print(name, report["optimizer_step"], records[-1], flush=True)


if __name__ == "__main__":
    audit(sys.argv[1])
