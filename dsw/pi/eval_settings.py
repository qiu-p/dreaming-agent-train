"""Keep each heldout harness/helper/scale in its own cache."""
import os
from pathlib import Path

HARNESS = os.getenv("DSW_HARNESS", "react")
if HARNESS not in ("react","pi"):
    raise ValueError(HARNESS)
SMOKE = os.getenv("PI_EVAL_SMOKE") == "1"
PI30 = os.getenv("PI30_EVAL") == "1"
PI60 = os.getenv("PI60_EVAL") == "1"
LOCAL = os.getenv("PI_LOCAL_HELPER") == "1"
if (LOCAL or SMOKE) and HARNESS != "pi":
    raise ValueError("Pi smoke settings require DSW_HARNESS=pi")
HELPER = "Qwen3.5-4B" if LOCAL else "deepseek-v4-1-flash-261017"
MODELS = ("base","rl85") if SMOKE else ("base","rl30","rl60","rl85")
GPUS = (0,) if SMOKE else (0,1)
QCOUNT, REPEATS = (2,1) if SMOKE else (50,4)
CELLS = QCOUNT * REPEATS * len(MODELS)
name = "builder-heldout50" if HARNESS=="react" else ("pi-eval2" if SMOKE else "pi-heldout50")
OUT = Path(__file__).resolve().parent/"runs"/(name + ("-local" if LOCAL else ""))
if PI30:
    assert HARNESS=="pi" and not LOCAL and not SMOKE
    MODELS=("base","pi_rl30")
    CELLS=QCOUNT*REPEATS*len(MODELS)
    OUT=OUT.parent/"pi30-heldout50"
if PI60:
    assert HARNESS=="pi" and not LOCAL and not SMOKE and not PI30
    MODELS=("pi_rl60",)
    CELLS=QCOUNT*REPEATS
    OUT=OUT.parent/"pi60-heldout50"
