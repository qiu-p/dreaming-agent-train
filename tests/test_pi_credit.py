"""Exercise the opt-in DSW algorithms with synthetic scores and CPU masks."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PI = Path(__file__).resolve().parents[1] / "dsw/pi"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def methods(monkeypatch):
    common = load_module("credit_common", PI / "credit_common.py")
    monkeypatch.setitem(sys.modules, "dreaming_agent_train.credit_common", common)
    return (load_module("ca", PI / "ca/ca_backend.py"), load_module("sc", PI / "sc/ca_backend.py"))


def test_turn_returns_include_negative_delta(methods):
    ca, _ = methods
    turns = [{"turn_idx": i} for i in range(1, 5)]
    ca.attach_returns(turns, [{"turn_idx": 2, "score": 0.75}], 0.5, {"gamma": 0.9, "min_abs": 0.25})
    assert [t["r"] for t in turns] == [0, 0.75, 0, -0.25]
    assert [t["G"] for t in turns] == pytest.approx([0.49275, 0.5475, -0.225, -0.25])
    assert ca.spans([0, 1, 1, 0, 1]) == [[1, 3], [4, 5]]


def test_local_centering_and_rollback(methods):
    _, sc = methods
    assert sc.decompose([], 0.75)[0]["A_local"] == 0
    rows = sc.decompose([{"score": 0.25}, {"score": 1}], 0.75)
    assert [r["A_local"] for r in rows] == [0, 0.5, -0.5]
    extra = {"rollback_count": 1, "ca_generations": 2, "rollback_dropped_trainable_tokens_total": 3}
    lengths = [{"output_tokens": n} for n in (1, 3, 2)]
    assert sc.check_rollback(lengths, [1, 0, 1, 1], extra)["retained_tokens"] == 3
    with pytest.raises(ValueError, match="order"):
        sc.check_rollback(lengths, [1, 1, 0, 1], extra)


@pytest.mark.parametrize("mode", ["ca", "sc"])
def test_assignment_preserves_masks_and_segment_order(methods, mode, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    ca, sc = methods
    backend = ca if mode == "ca" else sc
    monkeypatch.setenv("PI_CA_DIR", str(tmp_path))
    recipe = "ca.json" if mode == "ca" else "sc.yaml"
    (tmp_path / recipe).write_bytes((PI / mode / recipe).read_bytes())
    keys = []
    masks = []
    for sid in range(4):
        turns = [
            {"turn_idx": i + 1, "compact_after": i == 0, "segment_idx": i, "begin": 0, "end": 1}
            for i in range(2)
        ]
        probes = [{"score": 0.75, "turn_idx": 1}]
        ca.attach_returns(turns, probes, 0.5, {"gamma": 0.9, "min_abs": 0.25})
        segments = sc.decompose(probes, 0.5)
        for seg in segments:
            seg.update(source_length=2, spans=[[0, 1]])
            keys.append(f"task_uid_{sid}_{seg['idx']}")
            masks.append([int(sid != 3), 0])
        backend.write(
            backend.ledger(tmp_path, "task_uid", sid),
            dict(
                uid="task_uid",
                slot=0,
                task_id="example",
                sid=sid,
                finished=sid != 3,
                turns=turns,
                probes=probes,
                terminal=0.5,
                segments=segments,
            ),
        )
    mask = torch.tensor(masks[::-1])
    data = SimpleNamespace(batch={"response_mask": mask})
    args = [mask * 0.25] if mode == "sc" else []
    backend.advantages(data, keys[::-1], 4, *args)
    result = data.batch["advantages"]
    assert not result[mask == 0].count_nonzero()
    if mode == "ca":
        values = torch.tensor([-0.25, 0.525] * 3)
        expected = (values - values.mean()) / (values.std() + 1e-6)
    else:
        expected = torch.tensor([-0.25, 0.75] * 3)
    torch.testing.assert_close(result[mask.bool()], expected)
    with pytest.raises(ValueError, match="invalid batch keys"):
        backend.advantages(data, keys[:-1], 4, *args)
