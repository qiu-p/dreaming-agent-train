# 独立的任务环境与 harness 工具镜像

任务环境和 harness 分别构建、分别选版本。Skill_RSI 在一次执行中组合两者：创建任务容器，把工具镜像
的指定目录只读挂载进去，然后在任务容器中启动 harness。harness 的 shell、文件工具和任务依赖都在
同一个容器中；模型请求继续使用当前 OpenEnv 或 Uni-Agent Gateway session。

```mermaid
flowchart LR
  E[任务环境镜像<br/>Librarian / Python / 项目依赖] --> C
  H[选中的工具镜像<br/>Mini SWE / Codex / 自定义入口] -->|只读目录| C
  D[本次公开任务输入] -->|复制到 /workspace| C
  subgraph C[每次执行一个任务容器]
    R[harness 进程] --> T[shell / 文件工具]
    T --> W[/workspace]
  end
  R --> G[当前模型 session]
  W --> A[公开产物快照]
  A --> V[容器外私有 verifier]
```

例如 100 种不同环境、4 个兼容的 harness，可以维护约 100 + 4 份镜像，而无需维护 400 个组合镜像。
100 类任务也不必对应 100 份环境镜像：依赖一致的任务可以共享环境。任务与 harness 的兼容组合仍需测试，
不同 CPU 架构或 ABI 可能需要各自的工具构建。

## 构建并使用已有 Mini SWE 实现

从 dreaming-agent-train 根目录执行：

```bash
PYTHON_BASE=mirror.gcr.io/library/python:3.11-slim \
  bash packages/skill-rsi/examples/librarian/build-split-images.sh
```

生成 `skill-rsi-librarian-task:dev` 和 `skill-rsi-mini-swe-tool:dev`。前者只含 Librarian 公开运行工具与任务依赖；
后者含 Python 运行时、Mini SWE 2.2.8、LiteLLM 1.81.7 和通用 runner，不含任何任务数据或 grader。
它们沿用明确文件清单与 plaintext tar 构建，不把整个仓库作为构建上下文。

根目录 `configs/skill-rsi-librarian.json` 与 `configs/training-skill-rsi-h20.yaml` 已使用这套组合。
单独导出原生训练任务时使用 `packages/skill-rsi/examples/librarian/harness-runtime.json`。
新旧镜像方式可并存：不配置 `harness.runtime` 时，执行已有任务镜像中的命令，保持原行为。

## 配置归属

任务的 benchmark / ExecutionSpec 选择环境镜像，例如 `image: skill-rsi-librarian-task:dev`。
工具制品放在 harness 内，因而训练和评估混合矩阵可以为每个 harness 选择不同版本：

```yaml
name: skill_rsi_harness
harness:
  name: custom
  id: mini-swe
  version: mini-swe-agent@2.2.8+litellm@1.81.7
  command: [/opt/mini-swe/bin/python, /opt/mini-swe/runner.py]
  args: [--step-limit, '16']
  runtime:
    image: skill-rsi-mini-swe-tool:dev
    source_path: /opt/mini-swe
    mount_path: /opt/mini-swe
    mode: volume
    pull_policy: missing
```

`image` 是工具制品引用；`source_path` 是镜像内的目录，默认与 `mount_path` 相同。
`mount_path` 是任务容器内的只读工具目录，必须使用独立的 `/opt/<工具名>` 路径。
命令使用容器内的绝对路径。`version` 是配置声明的版本；实际内容以 receipt 中解析后的 image ID 为准，
不会运行宿主的 CLI 来冒充容器内版本。生产运行用 `repository@sha256:...` 锁定任务和工具两份制品，
防止同一可变 tag 在不同 worker 或不同时间解析为不同内容。

`mode: volume` 从停止的工具容器读取目录，填入每次执行独立的 Docker volume，随后只读挂到任务容器。
无需宿主目录 bind mount，也不需要工具镜像能单独启动。当前版本每次复制工具内容，会有启动 I/O 开销；
没有跨 episode 的可写工具缓存。任务结束或启动失败时清理本次容器与临时 volume。

`mode: image` 使用 Docker 原生只读 image mount，由 daemon 直接挂工具镜像；要求 daemon 支持该能力。
不支持时明确失败，可将配置切换到 `volume`；框架不会更改 Docker daemon 设置或在失败后偷偷安装依赖。
两种模式都没有长期运行的独立 harness 容器。高并发训练若 daemon 支持，优先使用 `image`，避免每次复制工具内容。

`pull_policy` 可选 `missing`、`never`、`always`。离线 H20 节点先准备两份制品，再设 `never`；
setup 有独立超时和工具归档大小上限，可通过 `setup_timeout`、`max_archive_bytes` 调整。
公开输入和输出仍受 ExecutionSpec 的独立 artifact 限制。local executor 不接受 Docker 工具镜像配置。

## 接入其他 harness

现有 `codex`、`claude_code` launcher 可配置同一个 `runtime` 字段，并把 `command` 指向挂载目录内的 CLI。
工具镜像应自行包含所需可执行文件及运行库。仓库中固定的 Uni-Agent 版本还带有对应工具镜像配方，
具体布局与这里的 `source_path` / `mount_path` 必须匹配。

Hermes、pi 目前通过 `name: custom` 的 argv 入口接入；它们不是本次新增并验证的专用 launcher。
custom 入口需读取 `SKILL_RSI_PROMPT_FILE`、`SKILL_RSI_MODEL`、`OPENAI_BASE_URL`、`OPENAI_API_KEY` 等会话绑定，
并保留完整 session URL。需要 CLI 配置文件的 harness，应由自己的入口写入本次 HOME，再调用原始 agent loop。
提供一个工具镜像只解决运行时分发，不等于它自动遵守模型路由、工具调用或训练 capture 契约。

工具与环境需匹配 CPU 架构、libc 及系统库。Mini SWE 示例携带自己的 Python，但不修改任务容器的默认
`python` / PATH，因此 agent 发出的 `python -m skill_rsi.benchmarks.librarian.cli` 使用任务环境的依赖。
HOME、临时文件和会话数据保存在本次任务容器可写目录，不能写入共享的只读工具目录。

## 版本、证据与迁移

ExecutionSpec / frozen suite 继续描述任务环境；harness runtime 不混入任务定义。
同一份 suite 可以切换多个 harness，动态任务目录会把整个 `agent` 配置作为一次采样的选择保存下来。
改变工具版本会改变 harness digest；恢复已有 run 时修改混合配置会被拒绝，应使用新 `run_id`。
改变任务环境镜像则需重新冻结 suite，以更高 task revision 导出并重新导入 catalog。

每次执行的 receipt 记录 requested image、resolved image ID、工具源路径、挂载路径、模式与只读属性。
失败执行也保留可获取的环境证据。OpenEnv group 导出会检查两份镜像的实际 ID，避免把不同运行制品的
replica 混为同一个组。Uni-Agent 在线训练保持 Gateway 为唯一 capture owner，不修改 vendor/verl loss。

本机 Docker 管线测试使用合成文档与脚本化模型，验证执行和隔离；H20 模型训练、吞吐和收敛需要在服务器验证。

## 本机复验入口

在 `packages/skill-rsi` 目录使用带 OpenEnv 的 Python，且独立 grader 已按 Librarian 说明准备：

```bash
SKILL_RSI_TEST_DOCKER_IMAGE=mirror.gcr.io/library/python:3.11-slim \
  .venv/bin/python -m pytest -q tests/rollout/test_runtime.py

SKILL_RSI_TEST_LIBRARIAN_TASK_IMAGE=skill-rsi-librarian-task:dev \
SKILL_RSI_TEST_MINI_SWE_TOOL_IMAGE=skill-rsi-mini-swe-tool:dev \
SKILL_RSI_LIBRARIAN_PYTHON="$PWD/.venv-librarian/bin/python" \
  .venv/bin/python -m pytest -q tests/benchmarks/test_librarian_split_docker.py
```

原生桥接测试需要在安装固定 Uni-Agent/VERL 的 Python 中运行：

```bash
SKILL_RSI_TEST_DOCKER_IMAGE=mirror.gcr.io/library/python:3.11-slim \
  /path/to/training-python -m pytest -q tests/integrations/test_uni_agent.py
```

本次开发已执行：根目录 CPU 回归 91 项；原生桥接 12 项；真实两种挂载模式及失败清理测试；
拆分 Mini SWE 的两个并发 rollout、原版 Librarian 评分、OpenEnv 完整组导出；旧一体镜像回归；
`0.6.0.dev2` wheel 独立环境安装和实际工具镜像执行。模型响应为脚本夹具，不代表 H20 训练收敛验证。
