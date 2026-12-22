import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import torch
import yaml

from dreaming_agent_train import ca_backend as sc

with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    os.environ["PI_CA_DIR"] = str(root)
    shutil.copyfile("dsw/pi/sc/sc.yaml", root / "sc.yaml")
    suite = Mock()
    task = Obj(id="id")
    suite._original = {"id": task}
    suite.suite.evaluate.return_value = {"metrics": dict(active_files=1, questions=1, accuracy=0.75)}

    def terminal(*a, **kw):
        path, n, v, mode = sc.cached_terminal.get()
        return dict(reward=v, metrics=dict(active_files=n, accuracy=v, questions=1))

    suite.evaluate.side_effect = terminal

    def state(t):
        return {"files": [{"active": bool(t)}]}

    ca = root / "ca"
    turns = [dict(turn_idx=i + 1, writes=1, compact_after=i < 2, probe=i < 2) for i in range(3)]
    sc.write(ca / "turns.json", turns)
    for path in [root / "workspace", ca / "probe-1", ca / "probe-2"]:
        sc.write(path / "state.json", state(1))

    def score():
        sc.score(suite, task, root / "workspace", None, root)
        assert sc.cached_terminal.get() is None
        return sc.load(ca / "scored.json")

    a = score()
    assert a["terminal_mode"] == "unchanged" and a["probes"][1]["mode"] == "unchanged"
    assert [x["r"] for x in a["segments"]] == [0.75, 0.0, 0.0]
    assert suite.suite.evaluate.call_count == 1
    sc.write(root / "workspace/state.json", state(0))
    turns[-1]["writes"] = 2
    sc.write(ca / "turns.json", turns)
    d = score()
    assert d["terminal_mode"] == "empty" and d["segments"][-1]["r"] == -0.75
    assert [s["A_local"] for s in sc.decompose([{"score": 0.25}, {"score": 1}], 0.75)] == [0.0, 0.5, -0.5]
    keys = []
    for sid in range(4):
        x = a if sid == 0 else d
        x.update(task_id="q", slot=0, sid=sid, uid="q_1", finished=sid < 3)
        for s in x["segments"]:
            s["source_length"] = 4
            keys.append(f"q_1_{sid}_{s['idx']}")
        sc.write(sc.ledger(root, "q_1", sid), x)
    mask = torch.tensor([[1, 0, 1, 0]] * 9 + [[0, 0, 0, 0]] * 3)
    data = Obj(batch=dict(response_mask=mask))
    baseline = mask * 0.5
    try:
        sc.advantages(Obj(batch=dict(response_mask=mask[:-1])), keys[:-1], 4, baseline[:-1])
    except ValueError as e:
        assert "segment mismatch" in str(e)
    else:
        raise AssertionError("missing row accepted")
    for i, k in enumerate([0.0, 0.3, 0.5, 1.0, 2.0]):
        cfg = sc.settings()[1]
        cfg["lambda"] = k
        (root / "sc.yaml").write_text(yaml.safe_dump(cfg))
        sc.advantages(data, keys, 4, baseline)
        target = (
            baseline + mask * torch.tensor([0.5, -0.25, -0.25] + [0.75, 0.0, -0.75] * 3).reshape(-1, 1) * k
        )
        torch.testing.assert_close(data.batch["advantages"], target)
        (root / "batch-0").rename(root / f"result-{i}")
print("PASS: empty, unchanged, negative, masked, missing segment, lambda=0/0.3/0.5/1/2")
