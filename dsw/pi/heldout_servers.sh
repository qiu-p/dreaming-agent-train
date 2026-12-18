#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source paths.sh
umask 077
d=$(python -c 'from eval_settings import OUT;print(OUT)')
mkdir -p "$d"
exec 9>"$d/servers.lock"
flock -n 9
echo $$ > "$d/servers.pid"
python heldout_models.py
adapters=("rl30=$d/adapters/rl30" "rl60=$d/adapters/rl60" "rl85=$d/adapters/rl85")
if [[ ${PI30_EVAL:-0} == 1 ]]; then adapters=("pi_rl30=$d/adapters/pi_rl30"); fi
if [[ ${PI60_EVAL:-0} == 1 ]]; then adapters=("pi_rl60=$d/adapters/pi_rl60"); fi
pids=()
finish() {
  for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  wait || true
}
trap finish EXIT
trap 'exit 0' TERM INT
for i in 0 1; do
  CUDA_VISIBLE_DEVICES="$i" VLLM_WORKER_MULTIPROC_METHOD=spawn python -m vllm.entrypoints.openai.api_server \
    --host 127.0.0.1 --port "$((18450+i))" --model "$EXP/models/Qwen3-14B" --served-model-name base \
    --enable-lora --max-lora-rank 32 --max-loras 3 --max-cpu-loras 3 \
    --lora-modules "${adapters[@]}" \
    --enable-auto-tool-choice --tool-call-parser hermes --default-chat-template-kwargs '{"enable_thinking":false}' \
    --generation-config vllm --max-model-len 16384 --max-num-seqs 64 --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.87 --disable-uvicorn-access-log 9>&- >"$d/vllm-$i.log" 2>&1 &
  pids+=("$!")
done
wait -n "${pids[@]}"
