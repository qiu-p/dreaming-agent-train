import json
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file, save_file

from dreaming_agent_train.observers.checkpoint import verify_snapshot

root = Path.cwd()
models = yaml.safe_load(Path("configs/experiments/librarian/evaluation.yaml").read_text())["models"][-2:]

for step, entry in zip((30, 60), models, strict=True):
    before = root / f"runs/librarian/pi-{step}/global_step_{step}"
    assert verify_snapshot(before)["step"] == step
    before = before / "actor"
    meta = json.loads((before / "lora_train_meta.json").read_text())
    assert meta["r"] == meta["lora_alpha"] == 32
    shards = [
        torch.load(
            before / f"model_world_size_2_rank_{rank}.pt", map_location="cpu", weights_only=False, mmap=True
        )
        for rank in (0, 1)
    ]
    assert shards[0].keys() == shards[1].keys() and len(shards[0]) == 560
    tensors = {}
    targets = set()
    for k, a in shards[0].items():
        b = shards[1][k]
        assert (
            k.endswith(".default.weight")
            and ".lora_" in k
            and len(a.placements) == 1
            and a.placements == b.placements
        )
        placement = a.placements[0]
        assert placement.is_shard() and a.device_mesh.mesh.flatten().tolist() == [0, 1]
        value = torch.cat([a.to_local(), b.to_local()], dim=placement.dim).contiguous()
        assert value.shape == a.shape and torch.isfinite(value).all()
        targets.add(k.split(".lora_")[0].split(".")[-1])
        tensors[k.replace(".default.weight", ".weight")] = value
    out = root / "adapters" / entry["model_name"]
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, out / "adapter_model.safetensors")
    check = load_file(out / "adapter_model.safetensors")
    assert all(torch.equal(x, check[k]) for k, x in tensors.items())
    config = dict(
        meta,
        peft_type="LORA",
        bias="none",
        inference_mode=True,
        lora_dropout=0.0,
        target_modules=sorted(targets),
        base_model_name_or_path=str(root / "models/Qwen3-14B"),
    )
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2))
    print(step, len(tensors))
