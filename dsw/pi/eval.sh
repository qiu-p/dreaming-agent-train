#!/bin/bash
set -euo pipefail
umask 077
source dsw/pi/paths.sh
unset PI_CA_DIR
case "$mode" in
  native) prefix=pi_rl ;;
  ca) prefix=CA ;;
  sc) prefix=SC ;;
esac
export prefix
python dsw/pi/export_lora.py
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server --host 127.0.0.1 --port 18450 --model "$N/models/Qwen3-14B" --served-model-name base \
  --enable-lora --max-lora-rank 32 --max-loras 2 --max-cpu-loras 2 --lora-modules "${prefix}30"="$N/adapters/${prefix}30" "${prefix}60"="$N/adapters/${prefix}60" \
  --enable-auto-tool-choice --tool-call-parser hermes --default-chat-template-kwargs '{"enable_thinking":false}' --generation-config vllm --max-model-len 16384 --max-num-seqs 64 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.87 --disable-uvicorn-access-log >eval-server.log 2>&1 &
srv=$!
trap 'kill -TERM "$srv" 2>/dev/null || true; wait "$srv" || true' EXIT
for i in $(seq 1 240); do
 kill -0 "$srv"
 if curl -fs http://127.0.0.1:18450/v1/models >served.json; then break; fi
 sleep 3
done
python -c 'import json,os; prefix=os.environ["prefix"]; assert {x["id"] for x in json.load(open("served.json"))["data"]}=={"base",prefix+"30",prefix+"60"}'
for attempt in 1 2 3; do
 python -m dreaming_agent_train.cli evaluate-matrix --config "$C/evaluation.yaml" >matrix-$attempt.log 2>&1
 rc=0
 python dsw/pi/compare.py || rc=$?
 if [ "$rc" = 0 ]; then exit 0; fi
 if [ "$rc" != 2 ]; then exit "$rc"; fi
done
exit 1
