set -e
cd /var/tmp/dream-smoke-1211
source paths.sh
python -c 'import torch, transformers, vllm, peft, tensordict, transfer_queue, verl;from verl.trainer.main_ppo import TaskRunnerV1;print("training imports OK");from uni_agent.framework.framework import GatewayAgentFramework;print("Uni-Agent import OK");print(torch.ones(8,device="cuda:0").sum(),torch.ones(8,device="cuda:1").sum())'
PYTHONPATH=$EXP/dreaming-agent-train/vendor/librarian-agents:$EXP/dreaming-agent-train/packages/skill-rsi /var/tmp/librarian/run55/env/bin/python -c 'from skill_rsi.benchmarks.librarian.runtime import upstream;print(upstream());from environments.synthetic_fs.reward import SyntheticFilesystemReward; print("grader OK")'
