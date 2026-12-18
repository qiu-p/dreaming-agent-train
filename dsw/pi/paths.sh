export EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH=$EXP/node/bin:$EXP/env/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONPATH=$EXP/dreaming-agent-train/src:$EXP/dreaming-agent-train/vendor/uni-agent:$EXP/dreaming-agent-train/vendor/uni-agent/verl:$EXP/dreaming-agent-train/packages/skill-rsi:$EXP
export LD_LIBRARY_PATH=$(find /usr/local/lib/python3.12/site-packages/nvidia -type d -name lib | paste -sd:):/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
