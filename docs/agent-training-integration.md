# Pi 和 ReAct 共用的 Agent 训练流程

本指南对应从 `main` 的 `911dd76` 引入 `dxy` 的 `5c80b26` 实验能力。标准入口为 `dream-train train`。同一份冻结任务可以交给两种 Harness。实验只需选择配方，训练节点可以是普通 Linux 服务器或 PAI-DSW。

## 代码分工

| 原实验中的职责 | 现在的位置 | 行为 |
| --- | --- | --- |
| `dsw_runner.py` 组织一次任务 | [Task Bridge](../packages/skill-rsi/skill_rsi/integrations/uni_agent.py) | 复用 Uni-Agent 的任务生命周期，校验冻结指令、启动容器、收回产物和评分 |
| Pi 通信与循环 | [Pi Python Runner](../packages/skill-rsi/skill_rsi/rollout/runners/pi.py)、[TypeScript 入口](../harnesses/pi/runner.ts) | CustomDriver 启动 Python，Python 经标准输入输出连接 Pi Agent Core 1.10.0 |
| ReAct 循环 | [ReAct Runner](../packages/skill-rsi/skill_rsi/rollout/runners/react.py) | 复用锁定的 Uni-Agent ReActAgent，按任务装配工具，保留旧 CLI 路径 |
| helper 的工作区操作 | [Librarian 工具](../packages/skill-rsi/skill_rsi/benchmarks/librarian/tools.py)、[任务运行时](../packages/skill-rsi/skill_rsi/benchmarks/librarian/runtime.py) | 校验参数，调用原有 Librarian 文件系统，持锁更新公开快照 |
| 工具调用与压缩 | [ToolSession](../packages/skill-rsi/skill_rsi/rollout/tools.py)、[compaction](../packages/skill-rsi/skill_rsi/rollout/compaction.py) | 一个 episode 一个容器内工具进程，两个 Runner 共用工具定义和压缩规则 |
| 数据准备与取样 | [BrowseComp 转换](../packages/skill-rsi/skill_rsi/benchmarks/librarian/browsecomp.py)、[采样](../src/dreaming_agent_train/data/sampling.py) | 分离公开文档和私有问答，冻结工具摘要，按任务 ID 分配训练槽 |
| `dsw_observe.py`、`mask_guard.py` 和恢复脚本 | [观测与恢复](../src/dreaming_agent_train/observers/)、[verl 集成](../src/dreaming_agent_train/integrations/verl.py) | 按配方启用，观测当前 trainer 实例，检查采样组和 checkpoint |
| 独立评测与服务器脚本 | [评估](../src/dreaming_agent_train/evaluate.py)、[比较](../src/dreaming_agent_train/reporting.py)、[dsw](../dsw/) | 统一评估日志，DSW 只做部署检查、启动和本地归档 |

### 一个训练任务怎样运行

```text
dream-train train
  └─ verl v1 + LiveTaskDataset + Uni-Agent Gateway
      └─ skill_rsi.integrations.uni_agent.run_task
          ├─ 主机加载任务，核对 suite、工具定义和公开输入
          ├─ Docker 任务容器
          │   ├─ 只读 Harness 卷  /opt/pi 或 /opt/react
          │   ├─ Runner 访问当前策略的 Gateway 会话
          │   ├─ ToolSession → 任务镜像里的 Python → Librarian 文件系统
          │   └─ 公开工作区 /workspace，按需访问固定写作与压缩服务
          └─ 停止容器，导出工作区，宿主独立 grader 读取私有题目和参考答案
```

Librarian 的 `interface` 默认为 `cli`。新转换器写入 `tools`，配方的 `harness.task_tools` 同时设为 `true`。两边不一致、缺少 Docker、传入 `pass_env` 或容器工具摘要变化都会报错。结构化模式只公开 `list`、`read`、`create`、`merge`、`delete` 和 `finish`。模型不获得 shell、私有题目、参考答案或评分调用权限。工作区提交后由宿主用可信原始文档和提交的 `state.json` 评分。

任务镜像提供 Python 和 Librarian 依赖。Runner 通过管道调用容器内的任务进程，任务进程只继承必要环境与固定写作服务地址。其他 benchmark 可以通过 `task_tools(task)` 提供工具清单，在任务镜像注册 `skill_rsi.task_tools` 入口点，实现 `manifest()` 和 `call()`。不提供此方法的旧插件保留原有流程。

策略的训练 token、行为 logprob、掩码与 top-k 来自 Gateway。固定写作、压缩、答题和裁判服务独立配置。压缩默认关闭。示例在历史超过 6,000 token 或 21,000 字符且有足够完整轮次时摘要旧历史，保留任务指令和最近一轮工具结果。压缩不启用记忆干预。Pi 的记忆 Adapter 属于后续扩展。已有严格记忆策略训练会检查 solver 请求可见性和回执引用，宿主仅收到动作的回执不足以证明模型读到了它。

## 准备运行环境

以下命令在仓库根目录的 Linux Bash 中运行。训练环境需要 uv、Python 3.12、Git、可用的 Docker 和匹配的 GPU 运行时。GPU 安装脚本会创建训练环境和独立的 CPU 评分环境。在每个训练节点使用相同的源码和绝对路径。

```bash
umask 077
bash scripts/setup-gpu.sh fsdp
export DREAM_TRAIN_PYTHON="$PWD/vendor/uni-agent/.venv/bin/python"
export PATH="$PWD/vendor/uni-agent/.venv/bin:$PATH"
cfg=configs/experiments/librarian
dream-train doctor
dream-train verl-patch
dream-train verl-patch --apply
bash packages/skill-rsi/examples/librarian/build-split-images.sh task react pi
dream-train train --config "$cfg/pi-smoke.yaml" --dry-run
```

`verl-patch` 默认只检查。`--apply` 核对 [上游锁](../upstream.lock.json) 和[三个源文件的摘要](../patches/verl/manifest.json)，通过后才应用补丁。已应用时可重复执行。未知文件内容或部分应用会被拒绝，保留现有工作区，用干净的锁定源码解决。停机后可用 `dream-train verl-patch --revert` 恢复原文件。只有 rollout 观测和空批次保护需要补丁。单独启用 catalog 备份时通过 verl 原生 `trainer.checkpoint_callback_class` 回调完成。

`--dry-run` 验证真实 Hydra 配置和上游约束，不加载模型、不读取训练目录、不启动 Ray。实际开跑前把示例里的模型路径换成节点可用的固定模型版本，镜像标签换成固定 digest。在每个 Ray 节点预置相同镜像。`runtime.pull_policy` 为 `never`。

### 需要预先部署的模型服务

[固定模型配置](../configs/experiments/librarian/fixed-models.json)中的端口与模型名是示例。请在转换和冻结前按部署修改，写作地址变更时也要核对各 YAML 中的压缩地址。服务需支持 OpenAI 格式的 Chat Completions。外部模型服务可能计费。

| 用途 | 示例端口 | 调用方 |
| --- | --- | --- |
| 固定内容写作、历史摘要 | 8101 | 任务容器中的工具进程和 Runner |
| 答题和裁判 | 8102、8103 | 宿主独立 grader |
| 基线、Pi30、Pi60、ReAct85 | 8200 至 8203 | 独立评估的 Runner |

在 bridge 网络中，宿主回环地址会映射到 `host.docker.internal`。Linux 上仅监听 `127.0.0.1` 的服务可能无法从容器访问。使用可从任务网络到达的受控地址，限制容器能访问的服务。写作和摘要使用无凭据的内网服务或代管密钥的代理。私有评分使用宿主环境变量。不要把供应商密钥写入配方、命令行或公开工作区。

## 准备任务和顺序

使用已获授权的 BrowseComp-Plus 输入，将 `BROWSECOMP_ROOT` 设为含 `train` 和 `heldout50` 的目录。每个 split 应有 `index.jsonl`，其 `question_id`、`files[].relative_path`、`agent_query_dir` 和 `privileged_query_dir` 分别指向该 split 的 `agent_data/<id>` 及 `privileged_data/<id>`。后者包含 `query.txt` 与 `answer.txt`。迁移数据时需同步更新索引中的绝对路径。

```bash
.venv-librarian/bin/python -m skill_rsi.benchmarks.librarian.browsecomp \
  --train "$BROWSECOMP_ROOT/train" --heldout "$BROWSECOMP_ROOT/heldout50" \
  --settings "$cfg/fixed-models.json" --output state/librarian/inputs --seed 42
"$DREAM_TRAIN_PYTHON" -m skill_rsi rollout freeze \
  --config "$cfg/benchmark.json" --output state/librarian/train-suite
"$DREAM_TRAIN_PYTHON" -m skill_rsi rollout freeze \
  --config "$cfg/heldout.json" --output state/librarian/eval-suite

for recipe in pi-smoke pi-30 react-85
do
  dream-train prepare-suites --config "$cfg/$recipe.yaml" \
    --train-suite state/librarian/train-suite/suite.json \
    --eval-suite state/librarian/eval-suite/suite.json
done
```

转换和冻结要求全新的输出目录，避免覆盖现有实验。转换器逐题生成私有记录，仅在索引保存摘要和公开执行配置。冻结时校验每个任务，运行时按 ID 读取并校验对应的私有记录。原有单文件私有清单仍可使用。原始输入、转换目录、两套 suite、训练 catalog、日志和 checkpoint 都应留在受限存储。

`prepare-suites` 校验训练和留出 ID 不重叠，生成 SQLite catalog 与所有启用评估的任务 × Harness 的 JSONL 计划。Pi60 直接恢复 Pi30 的目录快照，沿用 Pi30 的验证计划，无需再次导入。只有少量试跑数据时，只准备 `pi-smoke`，训练集至少需要 8 个任务。

- `weighted_random` 为默认策略，允许动态追加任务版本。
- `sequential` 按任务 ID 排序，`fixed_order` 使用 JSON 字符串数组指定顺序。两者都固定训练集和版本，每个槽只使用一次。
- 新数据的 `order.json` 采用原训练索引中的字符串 ID 顺序，再由 `random.Random(42)` 打乱。已有实验可指定原顺序文件和 `sampling.sha256`。固定顺序文件必须恰好覆盖所有启用的训练 ID。恢复时同时核对文件摘要与抽样记录。

## 运行训练和恢复

| 配方 | 起点 | 目标 | 训练任务槽 |
| --- | --- | --- | --- |
| [pi-smoke](../configs/experiments/librarian/pi-smoke.yaml) | 基座 | 1 步 | 0 至 7 |
| [pi-30](../configs/experiments/librarian/pi-30.yaml) | 独立从基座开始 | 30 步 | 0 至 239 |
| [pi-60](../configs/experiments/librarian/pi-60.yaml) | Pi30 的 `global_step_30` | 总计 60 步 | 240 至 479 |
| [react-85](../configs/experiments/librarian/react-85.yaml) | 独立从基座开始 | 85 步 | 0 至 679 |

四份模板使用 FSDP2 同步训练，learner 和 rollout 共用两张卡。每步 8 个 prompt，每个 prompt 4 个会话，每个会话最多 32 轮。LoRA 的 rank 和 alpha 均为 32。保留上游 GRPO、score centering 和 token 级重要性采样。模型显存、上下文长度和服务吞吐仍需在目标机器实测。

先跑单步。DSW 启动器会做预检，在其他 Linux 节点也可选择直接执行 `dream-train train --config "$cfg/pi-smoke.yaml"`。两条命令只选其一。

```bash
bash dsw/launch.sh "$cfg/pi-smoke.yaml"
dream-train verify-checkpoint runs/librarian/pi-smoke/global_step_1
```

在 `runs/librarian/pi-smoke/observations` 查看 `step_1` 下的 submitted、selected、completed 事件和 `rollouts`。应看到槽 0 至 7、8 个 prompt UID、每组 4 个会话。压缩可以让一个会话产生多段轨迹。检查 reward、掩码、梯度和 LoRA 状态后再进入正式训练。训练中的未完成会话由 Gateway 掩码处理，跨数据并行进程一致跳过全空的 mini-batch。若整步没有有效响应 token 则停止并报错，避免无效更新。

```bash
dream-train train --config "$cfg/pi-30.yaml"
dream-train verify-checkpoint runs/librarian/pi-30/global_step_30
dream-train train --config "$cfg/pi-60.yaml"
dream-train train --config "$cfg/react-85.yaml"
```

每个 `global_step_N` 的 `dreaming.json` 记录原生模型、优化器、调度器与随机数状态所在的文件、数据游标、SQLite 备份和摘要。`verify_files` 在保存时还会检查 Adam 状态和 LoRA 张量，记录 `optimizer_step`、`scheduler_epoch`、`nonzero_lora_b`。后者为假时应结合有效 token、组内奖励差异与梯度检查这次训练是否发生了更新。

`verify-checkpoint` 只校验文件及抽样记录，不反序列化权重。它能发现不一致，不能证明文件来源可信。只恢复可信训练进程生成的 checkpoint。Pi60 沿用相同 `run_id`，使用独立输出目录。恢复时若新的 catalog 缺失，程序从快照复制，已有目录和快照不一致时会拒绝覆盖。扩展步数要求恒定学习率且不能使用按总步数比例定义的 warmup。旧 `dxy` 目录缺少新清单，不能直接作为本流程的已验证 checkpoint。

## 独立评估和配对比较

将待评估权重各自部署成固定的推理服务。LoRA 分片需先按上游工具和基座转换为推理端支持的模型或适配器格式。根据实际部署填写 [evaluation.yaml](../configs/experiments/librarian/evaluation.yaml)，`checkpoint_id` 需唯一且不可变。程序无法从同一服务别名判断后台权重是否更换。

```bash
dream-train evaluate-matrix --config "$cfg/evaluation.yaml"
dream-train compare --baseline runs/librarian/paired/base.jsonl \
  --candidate runs/librarian/paired/pi-30.jsonl
```

矩阵使用同一份冻结计划。以 50 道留出题、两个 Harness、4 次 builder 重复为例，每个模型共 400 个 episode。`fixed-models.json` 中的答题重复数另外计入评分成本。模型服务必须支持请求中的 seed，配对种子由命名空间、任务 ID 和重复序号生成。相同种子无法保证不同推理引擎逐 token 一致。`held_out_harness` 是生成该计划时配方中的标记，跨模型解释时请结合各自的训练配方。

重新执行同一命令会跳过已完成项，失败项仍留在日志中。若仅评分服务失败，保留日志旁的 `.builders` 指针和 `.episodes` 目录中的回执及公开产物，再执行以下命令。

```bash
dream-train evaluate-matrix --config "$cfg/evaluation.yaml" --grade-only
```

缺少完整产物或校验失败时，`--grade-only` 会记为失败，不会重新调用策略。单模型可用 `dream-train evaluate` 并提供 `--checkpoint-id`、`--seed-namespace`、`--repeats` 和 `--grading-concurrency`。有版本标识的日志锁定计划、重复数、服务和模型身份。`compare` 核对配对种子、任务与 Harness 摘要，按完整计划统计未完成项，按任务平均奖励差统计胜平负。

## 范围和复验

这里复用了 `dxy` 的实验参数和主要行为，保留了 `main` 的通用 Task、Runner 和评分边界。原服务器路径、源码覆盖、供应商密钥文件、自动部署模型及云端上传均不在运行链路内。为减少错计完成，截断和未解析的工具调用显式标为未完成。结构化参数拒绝多余字段。模型地址和镜像可以替换，实验结果应使用同一组固定版本重新测量。

CPU 回归需要安装仓库测试依赖。Pi 测试另需支持 TypeScript 的 Node 和锁定的 SDK。若安装环境缺少可选依赖，相应测试会明确跳过。

```bash
npm ci --prefix harnesses/pi --ignore-scripts --no-audit --no-fund
python -m pytest -q -rs tests packages/skill-rsi/tests
```

在已构建镜像、有本机 Docker 权限和独立 grader 的 Linux 节点，可以用合成题和脚本化响应走完整 DockerExecutor。将 `SKILL_RSI_TEST_DOCKER_BRIDGE` 设置为容器可达、允许测试进程绑定的本机 Docker 网桥 IPv4 地址。服务只在测试期间监听这个接口。

```bash
export SKILL_RSI_TEST_LIBRARIAN_TASK_IMAGE=skill-rsi-librarian-task:dev
export SKILL_RSI_TEST_PI_TOOL_IMAGE=skill-rsi-pi-tool:dev
export SKILL_RSI_TEST_REACT_TOOL_IMAGE=skill-rsi-react-tool:dev
export SKILL_RSI_LIBRARIAN_PYTHON="$PWD/.venv-librarian/bin/python"
export SKILL_RSI_TEST_DOCKER_BRIDGE="$(docker network inspect bridge --format '{{(index .IPAM.Config 0).Gateway}}')"
python -m pytest -q -rs packages/skill-rsi/tests/rollout/test_structured_runners.py -k split_image
```

已执行的检查及环境限制见[验证记录](../VALIDATION.md)。
