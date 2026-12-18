# LibrarianAgents 在 DSW 上的训练快照

此目录保存 Pi 30/60 步和 ReAct 85 步实验的启动、验证、归档和评测代码。两套程序使用同名脚本，运行时要放在不同目录。项目根目录的 `src/` 对应 Pi 服务器版本，`react/overrides/` 保留旧版 ReAct 的两个不同文件。三个实验实际使用的配置见 [recipes](recipes)，其中路径指向原 DSW 实例。

| 入口 | 用途 |
| --- | --- |
| [Pi 单步](pi/one.sh) | 8 个训练题包，每包采样 4 次 |
| [Pi30](pi/pi30_launch.sh) | 从 Qwen3-14B 底模开始，训练后评测 Base 和 Pi RL30 |
| [Pi60](pi/pi60_launch.sh) | 从第 30 步恢复，评测 Pi RL60，并与此前两组结果配对 |
| [ReAct](react/launch85.sh) | 85 步同步训练，另有独立的归档和评测脚本 |
| [Pi Agent Loop](../harnesses/pi/runner.ts) | 使用 Pi Agent Core 1.10.0 调用六个 Librarian 工具 |

## 还原源码

在 Linux 上从仓库根目录运行。目标目录必须尚不存在。若原机已有实验，使用独立环境，避免脚本访问旧任务的固定路径。以下步骤不启动训练。

```bash
set -euo pipefail
repo="$PWD"
exp=/var/tmp/pi-dsw-1217
python3.12 dsw/stage.py pi "$exp"
cd "$exp/dreaming-agent-train"
PYTHONPATH=src python3.12 -m dreaming_agent_train.cli bootstrap
git -C vendor/uni-agent/verl apply "$repo/dsw/patches/verl-empty-batches.patch"
echo '8f4808a7538616b3199b76a58024f9b1ccbfc179f41759ce50972c24d3e7a601  vendor/uni-agent/verl/verl/workers/engine_workers.py' | sha256sum -c -
npm ci --prefix harnesses/pi
```

ReAct 使用 `python3.12 dsw/stage.py react /var/tmp/dream-smoke-1211`。在对应的 `dreaming-agent-train` 下同样执行 bootstrap、补丁和校验，略过 npm。还原程序会为 `archive85.py` 重建所需的两个源码 ZIP。

[上游锁文件](../upstream.lock.json) 固定 Uni-Agent、verl 和 Librarian Agents。本次比对发现服务器的 verl 额外修改了 `engine_workers.py`。补丁让数据并行的各个 rank 一致跳过全局无有效 token 的批次。原始文件 SHA-256 为 `781e4384762cc26c264e0baefddc6e9126472cac690d184660a37ba1200ef2c2`，仅在干净上游副本应用一次。

## 环境与验证

还原程序只组装源码。训练环境需要独立准备，bootstrap 只获取上游代码。原机使用 Python 3.12.13、PyTorch 2.13.0、vLLM 0.27.1、Transformers 5.12.1、Ray 2.58.0、PEFT 0.21.2、TensorDict 0.10.0 和 Node 22.22.0。训练 Python 和 Node 应分别位于 `$exp/env/bin/python` 和 `$exp/node/bin/node`。评分进程使用独立的 `/var/tmp/librarian/run55/env/bin/python`，并从项目导入 Librarian 和 Skill_RSI。

以下 Pi 测试使用脚本化响应，不需要模型权重或 API 密钥。

```bash
cd /var/tmp/pi-dsw-1217
source paths.sh
export PI_NODE="$EXP/node/bin/node"
CUDA_VISIBLE_DEVICES="" python -m pytest -q dreaming-agent-train/tests/test_{pi_dsw,pi_gateway,upstream_gateway,trajectory,training,data_catalog,data_dataset,upstream_training}.py
```

## 正式运行的前置条件

- 需要两张 GPU、已验证的 `models/Qwen3-14B` 和 `model_verified.json`。可参考 [权重校验](react/preflight.py) 的 `weights` 入口，它需要对应的 ModelScope `downloads/model.json` 文件清单。
- 数据根目录为 `/var/tmp/librarian/data/BrowseComp-Plus/browsecomp_plus`，包含 `train` 和 `heldout50`。Pi 还会读取 `runs/builder85/order.json`。从原 ReAct 实验复制该顺序文件，或按 [launch85.sh](react/launch85.sh) 中的逻辑对同一训练索引的 680 个字符串 ID 用种子 42 打乱。
- 正式实验使用方舟 DeepSeek 辅助模型。通过受控方式在实验目录提供权限为 0600 的临时 `ark.key`，部分启动脚本退出时会移除临时密钥。启动前检查 `/mnt/data` 挂载点和 `/mnt/data/dreaming-agent` 下的实验名。训练与评测会调用付费服务，归档程序会写入轨迹和检查点。
- 训练数据、评测题、参考答案、运行回执、密钥、环境、模型和检查点均需在仓库外管理。

## Pi 运行顺序

在满足以上条件的新实验目录内执行。单步测试完成且校验通过后，Pi30 使用新的底模初始化。Pi60 依赖本地和共享存储中完整的第 30 步状态。

```bash
set -euo pipefail
cd /var/tmp/pi-dsw-1217
source paths.sh
export DSW_HARNESS=pi PI_NODE="$EXP/node/bin/node"
unset PI_LOCAL_HELPER PI_EVAL_SMOKE PI30_EVAL PI60_EVAL PI_CONTINUE_60
bash one.sh sync pi-ark-smoke01
printf '0\n' > pi-ark-smoke01.exit
python pi30_verify.py pi-ark-smoke01
bash pi30_launch.sh new
python pi60_train.py prepare
bash pi60_launch.sh resume
```

[早期兼容性测试](pi/README-pi.md) 中的本地 4B helper 只用于试跑。正式训练采用终局评分。当前快照保留服务器的截断处理逻辑，部分未解析的工具调用可能被判为正常结束。评测直接调用 vLLM，训练经过 Gateway，两条路径的截断表现可能不同。
