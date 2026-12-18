# Dreaming Agent Train

动态任务目录、多 harness 配置、配对评估与 Uni-Agent/verl 同步和异步训练入口。默认使用普通 Uni-Agent 任务与 agent。需要记忆注入、工具结果修改等宿主干预时，再显式配置 Skill_RSI intervention。

**运行 Pi 或 ReAct 的 Librarian 训练**可以从[通用训练接入指南](docs/agent-training-integration.md)开始。四份[实验配方](configs/experiments/librarian/)覆盖单步验证、Pi 30 步、Pi 续训到 60 步和 ReAct 85 步。模型通过六个结构化工具操作知识库，工具在任务 Docker 容器内运行，私有评分在容器外执行。

## 从简单到复杂

1. **通用任务**：原生 Uni-Agent TaskConfig + agent，使用 `configs/training-h20-fsdp2.yaml` 或 `configs/training-moe-megatron.yaml`。不需要 Skill_RSI 任务插件或宿主干预。
2. **复用任务插件**：Librarian 的唯一实现位于 `packages/skill-rsi/skill_rsi/benchmarks/librarian`。它负责公开输入、工作区操作与私有评分，经 Skill_RSI Task 桥接交给 Uni-Agent；`configs/training-skill-rsi-h20.yaml` 不启用任何宿主干预。
3. **按需宿主干预**：在 harness 下增加 `intervention`，才加载 hook、MCP、记忆策略与回执校验。任务插件和宿主干预是两个独立能力。

根 `src/dreaming_agent_train` 只负责通用数据、训练配置和评估，不再保存第二份 Librarian 业务实现，也不另写 agent loop、learner 或 rollout queue。

- [Skill_RSI 使用文档](packages/skill-rsi/doc/user/)的第 07 至 10 篇分别介绍 Uni-Agent 任务桥接、任务插件与运行时、独立 Harness 工具镜像、可选宿主干预与策略训练。
- [Librarian 数据准备与独立 grader](packages/skill-rsi/examples/librarian/README.md)
- [实际验证记录](VALIDATION.md)

## 通用开发与训练入口

需要 Python 3.12、uv；容器任务另外需要 Docker。命令在项目根目录运行：

```bash
bash scripts/setup-cpu.sh
.venv/bin/dream-train doctor
.venv/bin/pytest -q
.venv/bin/dream-train import-tasks YOUR_TASKS.jsonl --catalog state/tasks.sqlite
.venv/bin/dream-train eval-plan --config configs/training-h20-fsdp2.yaml
.venv/bin/dream-train train --config configs/training-h20-fsdp2.yaml --dry-run
```

任务 JSONL 每行是 `task_id/revision/split/weight/enabled/task`，`task` 是对应已注册任务的 Uni-Agent TaskConfig。
根包的 Skill_RSI 依赖在可选 `tasks` extra 中；开发安装脚本显式安装本地插件，便于验证 Librarian 示例，安装本身不启用宿主干预。

普通任务模板通过 `dreaming_agent_train.integrations.uni_agent.run_task` 调用原生 Uni-Agent runner，并核对训练和验证集标记。冻结 suite 使用 `skill_rsi.integrations.uni_agent.run_task`。已自行提供 `dreaming_split` 的旧任务可继续直接使用原生 runner。
一个训练配方选择一种 runner 与匹配的 harness 类型；不能把不兼容的 native agent 和 suite carrier 混到同一训练配方。
同一类型内可按权重混合多个 harness，且每个 GRPO prompt group 内保持同一个 task/harness。

## Librarian：只维护一份任务实现

Librarian 的 `extractive`、`builder`、`model` 三种 executor、初始 snapshot、create/merge/delete 和固定 answerer/judge 都在 Skill_RSI 插件中。
未来问题、参考答案与 grader 凭据只进入宿主私有评分，不进入 builder 的公开 workspace。

本机准备独立 grader 和 smoke 输入：

```bash
python3.12 packages/skill-rsi/examples/librarian/bootstrap_runtime.py --venv .venv-librarian
.venv-librarian/bin/python -m skill_rsi.benchmarks.librarian.prepare \
  --source packages/skill-rsi/examples/librarian/source-smoke.json --output state/librarian-inputs
bash packages/skill-rsi/examples/librarian/build-split-images.sh
.venv/bin/python -m skill_rsi rollout freeze --config configs/skill-rsi-librarian.json \
  --output state/skill-rsi-suite
.venv/bin/python -m skill_rsi rollout export-tasks --suite state/skill-rsi-suite/suite.json \
  --harness packages/skill-rsi/examples/librarian/harness-runtime.json \
  --split train --output state/skill-rsi-train.jsonl --output-root runs/task-output
.venv/bin/dream-train import-tasks state/skill-rsi-train.jsonl --catalog state/skill-rsi-tasks.sqlite
```

以上 smoke 输入只验证链路。真实训练另外准备 corpus 不重叠、task ID 不冲突的 eval 输入，冻结后用 `--split eval` 导出、导入同一 catalog，再生成评估计划：

```bash
.venv/bin/dream-train eval-plan --config configs/training-skill-rsi-h20.yaml
.venv/bin/dream-train train --config configs/training-skill-rsi-h20.yaml --dry-run
```

独立任务镜像为 `skill-rsi-librarian-task:dev`。Mini SWE、ReAct 与 Pi 各自使用独立的工具镜像。保留 CLI 模式，结构化工具模式支持 Pi 和 ReAct。
ReAct wrapper 只调用上游原生 ReAct loop，Mini wrapper 只调用上游 Mini SWE loop，两者共用同一 Librarian 任务与 grader。
harness 在任务容器里执行，工具目录只读挂载；系统架构、基础系统依赖须兼容。默认 `volume` 为每次执行建立独立临时卷，也可选择 Docker 原生 `image` 挂载。

Docker Hub 不可达时，可只为本次构建设置：

```bash
PYTHON_BASE=mirror.gcr.io/library/python:3.11-slim \
  bash packages/skill-rsi/examples/librarian/build-split-images.sh
```

生产部署将 `:dev` 换成发布 digest，在每个 worker 准备对应架构的镜像。Skill_RSI 包内的一体镜像示例与拆分镜像使用同一份任务源码。
旧根目录的 Librarian CLI、任务生成脚本和专用镜像构建链路已移除；新任务统一扩展已有 Task/benchmark 接口。

## 可选的宿主干预

不配置 `harness.intervention` 就不会安装 Skill_RSI hook/MCP 或运行记忆策略。

- `training-skill-rsi-task-agent-h20.yaml`：解题模型走训练 Gateway；Skill_RSI 策略作为固定干预。
- `training-skill-rsi-memory-policy-h20.yaml`：记忆决策模型走训练 Gateway；solver 使用单独的固定 endpoint。

新 harness 可以先通过 `custom` argv 接入普通任务；需要宿主干预时，再实现相应事件、动作投影和回执适配。
CLI 版本、镜像和固定模型 endpoint 需按部署填写。严格记忆策略训练要求实际交付证据；桥仅报告 submitted 时不能自动视为模型已使用干预。

## H20 与更大模型

```bash
bash scripts/setup-gpu.sh fsdp
runtime_python="$PWD/vendor/uni-agent/.venv/bin/python"
"$runtime_python" -m dreaming_agent_train.cli doctor
"$runtime_python" -m dreaming_agent_train.cli train --config configs/training-h20-fsdp2.yaml --dry-run
"$runtime_python" -m dreaming_agent_train.cli train --config configs/training-h20-fsdp2.yaml
```

Librarian 任务改选 `configs/training-skill-rsi-h20.yaml`，先完成前述镜像、train/eval suite、catalog 与评估计划准备。
GPU 安装另建 `.venv-librarian`，其路径通过 benchmark 的 `grader_python` 指定；评分依赖与 learner 分离。

配置以 Qwen3-14B 为可替换示例。通用 H20 异步模板初始为 8 learner GPU 加 4 rollout GPU，两个池相加。Librarian 同步实验模板由 learner 和 rollout 共用两张卡。按实际卡数修改节点数、TP、batch 与 token budget。
Megatron 模板提供 TP/PP/CP/EP 配置，但几百 B 模型的显存、通信和吞吐必须在目标集群验证，不能只改模型名。

上游固定到 `upstream.lock.json` 的 commit 和归档 SHA256，安装器拒绝覆盖未知 vendor 内容。
GPU 依赖遵守上游 uv lock；当前 FSDP2 支持原生 score centering，固定版本的 Megatron 不支持，模板明确关闭。
训练沿用原生 sync 或 separate_async、TransferQueue、权重同步、版本滞后处理及 REINFORCE/TIS。开启空批次检查或 rollout 观测的配方需要先[安装与锁定版本匹配的补丁](docs/agent-training-integration.md#准备运行环境)。
原始 token IDs、logprobs、loss mask、policy version 和 top-k 由 Gateway 捕获，不从日志文本重新 tokenize。

## 动态数据、恢复与评估

默认 `weighted_random` 运行中可再次执行 `import-tasks` 新增任务版本。已预取或进入 draw journal 的槽保持原样，后续槽读取最新任务。停用任务使用更高 revision 和 `enabled: false`。`sequential` 和 `fixed_order` 会锁定训练集，重复实验请保留同一份任务及顺序。
`data.slots` 是固定虚拟 epoch 长度，要覆盖 warmup、训练和 stale/refill 消耗；耗尽会报错，不会悄悄重放。
修改采样混合、扩充槽位或更换任务/策略身份时使用新 `run_id`。

```bash
.venv/bin/dream-train backup-catalog --catalog state/tasks.sqlite --output checkpoints/tasks.sqlite
.venv/bin/dream-train evaluate --plan state/eval.jsonl --output runs/eval-results.jsonl \
  --model-base-url http://policy-server:8000/v1 --model-name policy --concurrency 4 --repeats 3
```

Librarian 评估选 `state/skill-rsi-eval.jsonl`。独立评估按每行任务选择原生或 suite runner；失败可重试，成功项可恢复，并汇总 reward、accuracy、finished。
正常步数预算耗尽保留可评分的 unfinished rollout；进程故障、超时、无效评分仍是失败，不冒充 reward=0。
原生 Uni-Agent `mini_swe_agent` 的独立评估仍受上游固定 `default` 模型别名和占位 key 限制；Skill_RSI 的工具 runner 显式绑定模型/endpoint，不受该原生启动器限制。

每个 checkpoint 使用独立评估结果文件。相同 endpoint/model alias 背后换权重时，journal 无法自动识别。
多节点中源码、镜像、模型和 grader 路径须在 worker 可用，helper 凭据在启动 Ray 前配置；driver 临时 export 不会自动传到已有远程 worker。
SQLite catalog 与 draw journal 固定在 driver 数据节点，禁止多机共享不可靠 WAL 文件系统，不支持 `ray://` Client 模式。
数据库备份不是和模型 checkpoint 的分布式原子快照；严格恢复应在训练 checkpoint 边界一起备份。

H20 模型加载、CUDA kernel、真实 CLI、跨机同步、吞吐和学习收敛尚需部署验证。CPU、Docker 与脚本化模型测试的范围见 [VALIDATION.md](VALIDATION.md)。
