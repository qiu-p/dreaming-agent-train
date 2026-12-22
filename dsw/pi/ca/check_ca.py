import os
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from skill_rsi.rollout.ca_turns import Recorder
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories as compute

from dreaming_agent_train import ca_backend as b


def apply(keys, masks):
    x = NS(batch={"response_mask": torch.tensor(masks)})
    return compute(x, keys, core_algos.AdvantageEstimator.GRPO, num_repeat=4).batch


def test():
    with tempfile.TemporaryDirectory() as d:
        r = Path(d)
        os.environ["PI_CA_DIR"] = d
        (r / "ca.json").write_text(Path("dsw/pi/ca/ca.json").read_text())
        root, cfg = b.settings()
        w = r / "workspace"
        w.mkdir()
        os.environ["PI_CA_TURNS"] = "4,4"
        rec = Recorder(w)
        for n in range(1, 22):
            if n == 5:
                rec.action("create", "ok")
            if n == 12:
                rec.action("merge", "error")
            if n == 13:
                rec.action("delete", "ok")
            b.write(w / "state.json", dict(files=[{"active": 5 <= n <= 12}]))
            rec.turn(dict(step=n, reason="completed" if n < 21 else "finished", usage={"output": 1}))
        rec.finish(dict(steps=21, compactions=0))

        def probe(task, work, exec):
            return dict(metrics={"accuracy": 0.75, "active_files": 1, "questions": 1})

        suite = NS(
            evaluate=lambda *a, **kw: dict(reward=0.25, metrics=dict(accuracy=0.25, questions=1)),
            suite=NS(evaluate=probe),
            _original={"1": None},
        )
        b.score(suite, NS(id="1"), w, None, r)
        obj = b.load(r / "ca/scored.json")
        assert [p["mode"] for p in obj["probes"]] == ["empty", "graded", "unchanged", "empty"]
        assert [x["r"] for x in obj["turns"] if x["r"]] == [0.75, -0.75, 0.25]
        assert all(
            abs(t["G"] - sum(0.9 ** (j - i) * x["r"] for j, x in enumerate(obj["turns"]) if j >= i)) < 1e-9
            for i, t in enumerate(obj["turns"])
        )
        print("PASS empty, unchanged, no maturity gate, capped schedule, telescoping, negative reward, gamma")
        uid = "test_uid_0"
        keys = []
        masks = []
        for s in range(4):
            for j, m in enumerate(([1, 1, 0, 1, 1], [1, 0, 1, 1, 1])):
                keys.append(f"{uid}_{s}_{j}")
                masks.append(m[:4] if s != 3 else [0] * 4)
            turns = [
                dict(turn_idx=i + 1, segment_idx=i // 2, begin=a, end=z)
                for i, (a, z) in enumerate([(0, 2), (3, 5), (0, 1), (2, 5)])
            ]
            b.attach_returns(turns, [], s / 4, cfg)
            assert turns[-1]["r"] == s / 4
            b.write(
                b.ledger(root, uid, s),
                dict(
                    uid=uid,
                    sid=s,
                    finished=s != 3,
                    task_id="1",
                    slot=0,
                    turns=turns,
                    segments=[
                        dict(idx=i, source_length=5, spans=sp)
                        for i, sp in enumerate([[[0, 2], [3, 5]], [[0, 1], [2, 5]]])
                    ],
                ),
            )
        pad = "pad" + "a" * 32 + "_0_0"
        try:
            apply([pad] + keys, [[1, 0, 0, 0]] + masks)
            raise AssertionError("active pad accepted")
        except ValueError as e:
            assert "synthetic" in str(e)
        x = apply([pad] + keys[::-1], [[0] * 4] + masks[::-1])
        assert not x["advantages"][0].any()
        a = x["advantages"][1:].flip(0)
        g = x["returns"][1:].flip(0)
        assert (a[torch.tensor(masks) == 0] == 0).all()
        assert (g[6:] == 0).all()
        values = torch.tensor([s / 4 * 0.9 ** (3 - i) for s in range(3) for i in range(4)])
        expected = (values - values.mean()) / (values.std() + 1e-6)
        for i in range(3):
            assert torch.allclose(
                torch.stack([a[2 * i, 0], a[2 * i, 3], a[2 * i + 1, 0], a[2 * i + 1, 2]]),
                expected[4 * i : 4 * i + 4],
                atol=1e-6,
            )
        try:
            apply(keys, [[1, 0, 0, 1]] + masks[1:])
            raise AssertionError("misaligned span accepted")
        except ValueError as e:
            assert "truncation" in str(e)
        print("PASS true verl dispatch, reverse segments, padding, clipping and masks")
        for s in range(4):
            path = b.ledger(root, uid, s)
            t = b.load(path)
            t["slot"] = 1
            for turn in t["turns"]:
                turn["G"] = 0.5
            b.write(path, t)
        assert not apply(keys, masks)["advantages"].count_nonzero()
        print("PASS zero variance")
        os.environ.pop("PI_CA_DIR")
        with patch("verl.trainer.ppo.v1.utils.compute_advantage") as f:

            class Batch(NS):
                def __len__(self):
                    return 4

            f.return_value = Batch(
                batch={"advantages": torch.ones((4, 4)), "response_mask": torch.ones((4, 4))}
            )
            data = NS(batch={"response_mask": torch.tensor(masks)}, select_idxs=lambda ix: ix)
            y = compute(data, keys, core_algos.AdvantageEstimator.GRPO, num_repeat=4)
            assert f.call_count == 1 and torch.equal(y.batch["advantages"], torch.tensor(masks))
        print("PASS switch off delegates to original broadcast")


test()
