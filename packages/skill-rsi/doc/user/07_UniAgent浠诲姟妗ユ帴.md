# Skill_RSI 任务接入 Uni-Agent

桥接现在也支持 `agent.harness.runtime` 独立工具镜像，见 [配置与迁移](09_独立Harness工具镜像.md)。
使用独立工具镜像时，将下文导出命令的 `harness.json` 换成 `harness-runtime.json`，并冻结使用任务环境镜像的新 suite。

这个可选集成让 Skill_RSI 继续负责 suite、冻结输入、harness 执行、原生 verifier 和产物证据，
Uni-Agent Gateway 负责训练策略的模型调用与精确 token 捕获，VERL 负责分组采样和学习。
它是 **task bridge**：每次调用都会重新运行任务，不读取 OpenEnv 已完成的训练轨迹。

实现入口是 `skill_rsi.integrations.uni_agent.run_task`，注册的 Task 名为 `skill_rsi_suite`。
仅在安装了选定的 Uni-Agent/VERL 运行环境时导入这个模块；Skill_RSI 核心没有新增 GPU 依赖。
已核对的接口版本为 Uni-Agent `77591814f1412450ed65bfa9c757a2acd576fc08` 及其 VERL 子模块
`2bc6ac46043e31855cea194236ff7548c91817c8`。

## 准备任务

先通过 Skill_RSI 的 suite 冻结入口产生 `suite.json`，再导出原生任务配置：

```python
from pathlib import Path
from skill_rsi.integrations.uni_agent import export_task_configs

tasks = export_task_configs(
    Path("/data/frozen-suite/suite.json"),
    harness={
        "name": "custom",
        "id": "builder-v1",
        "version": "your-harness-commit",
        "command": ["python", "/workspace/builder.py"],
    },
    output_root=Path("/data/rollout-evidence"),
)
rows = [{"raw_prompt": task["prompt"], "tools_kwargs": {"task": task}} for task in tasks]
```

把 `task` 放入训练数据的 `tools_kwargs.task`，把 `task.prompt` 放入 `raw_prompt`。
完整数据集还需符合所用 VERL Dataset 的字段与批处理契约；上例仅展示桥接字段。
每个配置固定 `suite_sha256`，worker 会核对该摘要和 suite 的任务指令。
数据集不得以另一份 `raw_prompt` 悄悄改写原任务。

`agent.name=skill_rsi_harness` 是此 Task 专用的运行时配置，不是另一个原生 Agent 实现。
真正执行的 harness 位于 `agent.harness`，其字段与 Skill_RSI rollout 的 harness 配置一致。
不同 harness 可形成不同训练组；组内 replica 数量由原生 trainer 控制，本集成不再建立第二套调度器。

在原生 Gateway 框架配置中使用：

```yaml
actor_rollout_ref:
  rollout:
    agent:
      agent_loop_manager_class: uni_agent.framework.entry.AgentFrameworkRolloutAdapter
    custom:
      agent_framework:
        agent_runners:
          skill_rsi:
            runner_fqn: skill_rsi.integrations.uni_agent.run_task
            dispatch_mode: ray_task
            max_concurrent_sessions: 16
            trajectory_selection: all
            runner_kwargs:
              model_name: policy
```

这段配置仅展示 integration 入口，不是完整训练 recipe。配套 dreaming-agent-train 提供
`configs/training-skill-rsi-h20.yaml`，以显式 `runner_fqn` 选择本模块；校验器仅允许原 runner 和
本模块这两个入口，仍检查原生 Gateway、数据集、top-k、mask 与异步训练配置。
其初始硬件配比为 8 张 learner GPU 加 4 张 rollout GPU，容量和吞吐仍需在 H20 上实测。

把两个源项目安装进**同一个已配置 Uni-Agent/VERL 的训练 Python**，并在每个 Ray 节点保持相同
绝对路径。此处不需要安装 OpenEnv capture 依赖：

```bash
/path/to/uni-agent/.venv/bin/python -m pip install --no-deps \
  -e /path/to/Skill_RSI -e /path/to/dreaming-agent-train
```

CLI 的 `export-tasks` 直接生成配套 catalogue 接受的 TaskRecord JSONL，字段为
`task_id`、`revision`、`split`、`task`；它不是前面展示的底层 Dataset row。
下面使用已经配置好的、任务 ID 互不重叠的 train/eval suite；配置中的 benchmark、verifier 和
execution 决定任务及运行镜像。路径均为部署示例，训练 Python 必须同时装有两个项目：

```bash
TRAIN_PYTHON=/path/to/uni-agent/.venv/bin/python
COMPANION=/path/to/dreaming-agent-train

"$TRAIN_PYTHON" -m skill_rsi rollout freeze --config /data/config/train.json \
  --output /data/frozen-train
"$TRAIN_PYTHON" -m skill_rsi rollout freeze --config /data/config/eval.json \
  --output /data/frozen-eval
"$TRAIN_PYTHON" -m skill_rsi rollout export-tasks --suite /data/frozen-train/suite.json \
  --harness /path/to/Skill_RSI/examples/librarian/harness.json \
  --split train --output /data/train-tasks.jsonl --output-root /data/task_output
"$TRAIN_PYTHON" -m skill_rsi rollout export-tasks --suite /data/frozen-eval/suite.json \
  --harness /path/to/Skill_RSI/examples/librarian/harness.json \
  --split eval --output /data/eval-tasks.jsonl --output-root /data/task_output

"$TRAIN_PYTHON" -m dreaming_agent_train.cli --project "$COMPANION" import-tasks \
  /data/train-tasks.jsonl --catalog "$COMPANION/state/skill-rsi-tasks.sqlite"
"$TRAIN_PYTHON" -m dreaming_agent_train.cli --project "$COMPANION" import-tasks \
  /data/eval-tasks.jsonl --catalog "$COMPANION/state/skill-rsi-tasks.sqlite"
"$TRAIN_PYTHON" -m dreaming_agent_train.cli --project "$COMPANION" eval-plan \
  --config "$COMPANION/configs/training-skill-rsi-h20.yaml"
"$TRAIN_PYTHON" -m dreaming_agent_train.cli --project "$COMPANION" train \
  --config "$COMPANION/configs/training-skill-rsi-h20.yaml" --dry-run
```

`--output` 是待导入的任务 JSONL，`--output-root` 是 worker 写入每次执行证据的 `task_output`
目录，两者用途不同。训练时配套 recipe 的 harness 配置会替换导出时的初始 carrier，生成指定训练
混合与固定评估矩阵。确认配置后去掉 `--dry-run` 才会启动原生训练；该步骤需要 GPU。
suite 和私有 evaluator 依赖也必须部署到执行 Task 的节点；仅复制训练 YAML 不足以搬迁任务。

## 运行和证据

runner 只把当前策略的 base URL/key 绑定为原生 Gateway session，完整保留
`/sessions/<id>/v1` 路径。此链路不创建 OpenEnv capture session，也不叠加第二层 capture proxy。
Docker 执行使用冻结 suite 的环境配置；任务公开输入进入工作区，私有 verifier 在 host 侧运行。
所有 worker 必须能访问配置中绝对路径对应的 suite、受信任 verifier 依赖及输出目录。

父进程的 helper/judge 模型环境不会被 builder 的 Gateway URL/key 覆盖。
显式传递给 builder 的额外环境变量仍需通过 execution 的 `pass_env` 配置。
训练策略必须使用传入的 session endpoint；外部辅助模型不得误接入该训练 capture。

每条执行写入独立目录，包含 `receipt.json`、stdout/stderr、评分结果和评分前的 public artifact
快照。已知有限奖励返回原生 `TaskResult`；harness 崩溃、超时或 verifier 无有效奖励会使 session
失败，保留证据，不伪装成 `reward=0`。取消执行会停止所属进程／容器并等待清理。

TaskResult 保留 suite、task、harness 版本和 receipt 路径。若数据集附带
`metadata.dreaming.split`，也会输出 `dreaming_split`，供已有训练轨迹验证器区分 train/eval。

SC 仍由原生训练 recipe、推理后端的 top-k 捕获和 learner 决定。导入此 Task 不意味着启用了 SC，
也不把操作者填写的 policy version 当作引擎实际版本。已经导出的 OpenEnv `rollouts.jsonl` 属于另一条
尚需独立 trajectory adapter 的数据路径。

## 复验

在安装上述原生依赖的 Python 环境、Skill_RSI 仓库根目录运行：

```bash
python -m unittest discover -s tests/integrations -p 'test_uni_agent*.py' -v
```

测试执行真实原生 TaskConfig/runner、脚本 HTTP harness 和 Skill_RSI 私有评分接口，检查完整 session
URL、失败与取消行为。HTTP 引擎为合成实现，不能替代 H20/GPU 端到端学习验证。
设置 `SKILL_RSI_TEST_DOCKER_IMAGE` 为已安装的 Python 镜像可同时运行真实 Docker 桥接测试；测试不会
自动拉取镜像，且会确认评分前已删除本次执行的容器。


## 完成状态与评估指标

从 0.6.0.dev4 起，通用 Mini SWE / ReAct runner 显式报告是否完成。正常步数预算耗尽仍进入私有评分，
返回 `finished=false`，其 reward 不因未完成而伪造为零；真实进程故障、超时或无效评分仍保留失败。
桥接返回 verifier 的 `metrics.accuracy`，完整 metrics 保存在 `extra_info.skill_rsi.metrics`。
这些结果元数据不参与 token 重建；训练轨迹仍完全由 Gateway 捕获。

配套训练仓库的默认入口是原生 Uni-Agent runner，普通任务无需 Skill_RSI。只有使用此冻结 suite 时
才选择本桥接；`intervention` 是更进一步的可选宿主能力，不会因使用任务插件或工具镜像自动加载。
