"""Export the three LoRA adapters from their verified two-rank training checkpoints."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

root = Path(__file__).resolve().parent
run = root / "runs/builder85"
from eval_settings import OUT as out, PI30, PI60
archive = Path("/mnt/data/dreaming-agent/builder85")
if PI30:
    run = root/"runs/pi30"
    archive = archive.parent/"pi30"
if PI60:
    run = root/"runs/pi60"
    archive = archive.parent/"pi60"

def export(step):
    manifest = json.loads((archive / f"steps/{step:03d}/complete.json").read_text())
    prefix = f"checkpoint/global_step_{step}/actor"
    before = run / prefix
    meta = json.loads((before / "lora_train_meta.json").read_text())
    assert meta["r"] == meta["lora_alpha"] == 32
    shards = []
    for rank in (0, 1):
        name = f"{prefix}/model_world_size_2_rank_{rank}.pt"
        with (run / name).open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == manifest[name]["sha256"]
        shards.append(torch.load(run / name, map_location="cpu", weights_only=False, mmap=True))
    assert len(shards[0]) == 560 and shards[0].keys() == shards[1].keys()
    weights = {}
    targets = set()
    for key, left in shards[0].items():
        right = shards[1][key]
        assert ".lora_" in key and key.endswith(".default.weight")
        assert left.placements == right.placements and len(left.placements) == 1
        placement = left.placements[0]
        assert placement.is_shard() and left.device_mesh.mesh.flatten().tolist() == [0, 1]
        full = torch.cat([left.to_local(), right.to_local()], dim=placement.dim).contiguous()
        assert full.shape == left.shape and torch.isfinite(full).all()
        targets.add(key.split(".lora_")[0].split(".")[-1])
        weights[key.replace(".default.weight", ".weight")] = full
    dest = out / "adapters" / (f"pi_rl{step}" if PI30 or PI60 else f"rl{step}")
    dest.mkdir(parents=True, exist_ok=True)
    save_file(weights, dest / "adapter_model.safetensors")
    restored = load_file(dest / "adapter_model.safetensors")
    assert all(torch.equal(t, restored[k]) for k, t in weights.items())
    config = dict(meta, peft_type="LORA", bias="none", inference_mode=True, lora_dropout=0.0,
                  target_modules=sorted(targets), base_model_name_or_path=str(root/"models/Qwen3-14B"))
    (dest / "adapter_config.json").write_text(json.dumps(config, indent=2))
    print("verified adapter", step, len(weights), sorted(targets), flush=True)

if __name__ == "__main__":
    for step in ((60,) if PI60 else (30,) if PI30 else (30,60,85)):
        export(step)
