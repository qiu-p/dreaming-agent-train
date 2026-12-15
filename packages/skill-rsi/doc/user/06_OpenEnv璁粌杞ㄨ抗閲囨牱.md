# OpenEnv 训练轨迹采样

`skill-rsi rollout` 将黑盒 harness 的模型请求路由到 OpenEnv capture proxy，
保留推理引擎返回的真实 prompt/completion token IDs、采样 logprobs 和 loss mask，
并关联独立评分、工作区产物和行为策略版本。产物可以是 Skill、wiki、文件整理结果或代码。

本次是共享数据生产入口，涉及共享 CLI、依赖、采样和导出模块；集成负责人范围为 hzh。
原有 `collect`、`gateway`、日常会话录制、memory 状态导出仍使用各自原有契约。

## 安装和启动

Python 3.11+，本地进程采样使用 POSIX。在仓库根目录执行：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[rollout]'
```

OpenEnv 固定在已核对的提交
[`f7a6430`](https://github.com/huggingface/OpenEnv/tree/f7a643069b745f9f40824f2408f8f23ce18e4180)。
通过 Python 依赖调用其原实现，不复制协议转换或重写 tokenizer。
`httpx[socks]` 支持配置了 SOCKS 代理的运行环境。

先提供已部署的 OpenAI-compatible 推理服务，例如 vLLM。引擎必须返回
`prompt_token_ids`、sampled `token_ids` 和逐 token logprobs；vLLM 需启用
`--return-tokens-as-token-ids --logprobs-mode processed_logprobs`。
工具调用 parser 和 chat template 也应匹配模型。是否可训练以 OpenEnv 的实际探测为准。

```bash
skill-rsi rollout serve \
  --llm-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3.5-4B \
  --port 8100
```

采样和导出在另一个终端运行：

```bash
skill-rsi rollout collect --config examples/rollout/config.json
skill-rsi rollout export \
  --batch runs/dreaming-sample \
  --output runs/dreaming-training-data
```

示例任务是合成项目笔记整理，评分器只用于验证接线，不代表文档整理质量评测。
修改示例的 `model`、`policy_version` 和 endpoint 以匹配实际部署。输出目录必须不存在，
再次运行请选择新目录，避免覆盖前一次实验。

## 数据经过哪里

```mermaid
flowchart TD
  T[任务与冻结输入] --> H[独立 harness 进程]
  H <--> P[OpenEnv capture proxy]
  P <--> M[训练模型推理服务]
  H --> W[工作区产物快照]
  W --> V[私有 verifier]
  P --> C[token 轨迹与调用图]
  V --> E[完整分组导出]
  C --> E
```

每个 task × harness 构成一个 group。组内初始文件、指令、harness、采样分布和
声明的权重版本相同，各 replica 使用独立目录和 capture session，允许并发。
模型本身的采样是随机的；环境重置由同一份冻结输入保证，当前没有额外环境 RNG 接口。

## 配置

示例完整配置见 [`examples/rollout/config.json`](../../examples/rollout/config.json)。
路径相对于配置文件；任务的 `public_dir` 相对于 tasks 文件。

| 配置 | 作用 |
|---|---|
| `proxy_url` | capture proxy 地址，不能加 `/v1` |
| `llm_url`, `model` | 本批次模型服务，每个 session 创建时会检查 token 捕获能力 |
| `provider`, `auth_header` | 上游协议：默认 `openai`，可选 `vllm`、`hf`、`anthropic`；后者默认使用 `x-api-key`，其他默认 `Authorization` |
| `policy_version` | 本批次实际 checkpoint 的不可变 ID，推荐权重摘要或提交号 |
| `purpose` | 默认 `train`；`eval` 仅评测；`auto` 探测后选择 train 或 eval |
| `harnesses` | `codex`、`claude_code` 或 `custom`；用 `id` 区分同类的不同配置 |
| `group_size`, `concurrency` | 每组独立采样数、全批次并发进程数 |
| `sampling` | 正温度，`top_p=1`、`top_k=-1`；保存实际生效参数并核对 |
| `max_model_calls` | proxy 执行的调用预算；预算耗尽的控制文字不作为模型训练目标 |
| `timeout_seconds` | 单条 harness 进程的总时限 |
| `api_key_env`, `admin_key_env` | 上游、proxy 管理凭据的环境变量名；值不写入配置或传给 harness |
| `verifier` | `argv` 和可选 `timeout_seconds`，在 harness 退出后单独运行 |
| `require_call_audit` | 是否强制要求独立的全调用长度核对，默认 false |

权重版本是操作者声明，记录为 `policy_version_source=operator_assertion`。
采样期间必须冻结该服务的权重；当前不会核验引擎内存中的权重摘要，也不支持边采样边热更新。
这是一套训练数据生产框架，不含 learner 或权重广播。

`purpose=auto` 时，proxy 先探测，再在任何 harness 调用之前固定 session 的用途。
`tokens` 级使用全词表训练采样；`logprobs`/`text` 级保留完整评测记录和奖励，但不创建
训练 trace，也无法通过训练导出。`purpose=eval` 即使引擎有 token 能力也不用于训练。
评测模式不强制覆盖 harness 的采样分布。仅 token 级执行独立 token 长度审计。
连接 Anthropic 原生服务时，启动命令也使用 `--provider anthropic`，配置设为
`provider: anthropic`、`purpose: eval`（或 `auto`）；此类服务只有评测级捕获。
上游 `provider` 与 harness 使用的 API 格式是两个设置：例如 Claude Code 的 Messages
请求仍可经 proxy 转给 OpenAI-compatible 自托管训练引擎。
引擎 probe 还会检测 raw/processed logprobs；测得 raw 时降为评测级。
本入口拒绝继承 `OPENENV_ALLOW_RAW_LOGPROBS=1` 的强制放行设置。

任务只包含 `id`、`instruction`、`public_dir`。答案和 grader 文件不要放入
`public_dir`。verifier 从 stdin 接收：

```json
{"task_id": "project-notes", "workspace": "/absolute/rollout/workspace"}
```

stdout 必须是单个 JSON 对象，如 `{"reward": 0.75, "metrics": {"accuracy": 0.75}}`。
允许连续奖励和负奖励。任务做错应由 verifier 返回 `reward: 0`；verifier 崩溃或无有效
评分则记 `reward: null`，隔离该训练组。模型调用凭据只在 harness 子进程中覆写，
verifier 使用父进程自己的环境，不会误用 capture session 作为评审模型 API key。

## Codex、Claude Code 与自定义 harness

Codex 使用 invocation 级 custom provider 配置，指定 Responses HTTP、显式关闭
WebSocket provider 能力并使用 session key。不会改写现有 `.codex/config.toml`。
默认 `workspace-write`、非交互模式；可以在 `args` 中提供额外 CLI 参数。

Claude Code 设置进程级 `ANTHROPIC_BASE_URL` 和 session key，使用 stream-json 输出。
工具权限需要按实际任务配置，例如 `args: ["--permission-mode", "acceptEdits"]`。
外部账号模型不提供精确 token 数据时不能用于这条训练链路。

这是本机进程执行器，独立工作目录不等于容器安全隔离。需要原生 Docker/Harbor
或远程 sandbox 的任务应通过 custom harness 启动其既有环境。当前未实现 Harbor
调度器，也不会自动安装 Codex/Claude Code。

自定义 harness 配置：

```json
{
  "name": "custom",
  "id": "librarian-builder",
  "version": "your-harness-commit",
  "command": ["python", "your_builder.py"],
  "args": []
}
```

进程会获得 `SKILL_RSI_CAPTURE_URL`、`SKILL_RSI_CAPTURE_SESSION`、`SKILL_RSI_MODEL`、
`SKILL_RSI_WORKSPACE` 和 `SKILL_RSI_PROMPT_FILE`，也提供 OpenAI/Anthropic base URL/key。
仅把**正在训练的策略**的模型请求送入该 session。例如 librarian 的 Builder 走 proxy，
冻结 executor、Answerer 和 judge 使用各自独立客户端；下游 Answerer 可放在 verifier
中执行并返回奖励。这里提供接入契约，并未内置 librarian 的文件系统工具和两阶段环境。

## 完整性边界与验收

OpenEnv 负责协议转换、精确 token、按 token 前缀构建调用图以及 mask。
导出使用其 per-call trace，保留每次真实 prompt，避免把 harness 重写后的历史当成
早先的采样输出；共享调用只出现一次。归类为辅助调用或丢弃分支的数据仍保存在
`capture.json` 中，但不进入训练 trace。其角色/重试判断使用上游图结构规则，
不代表业务级的因果归因。

路由成功不证明没有任何旁路调用。默认写入 `coverage.independent_check=not_provided`。
自定义 harness 可把独立记录的全部模型调用（含重试和辅助调用，不含 count_tokens/
proxy 预算控制响应）写入 `SKILL_RSI_CALL_AUDIT` 指定路径：

```json
[
  {"prompt_tokens": 120, "completion_tokens": 32},
  {"prompt_tokens": 165, "completion_tokens": 19}
]
```

按请求顺序比较数量与 token 长度，不匹配即拒绝训练；`require_call_audit=true`
要求该文件存在。原生 CLI 默认未实现该独立审计文件，不能声称已证明其全部调用采齐。
并行子调用的审计需由 harness 串行化或实现稳定对账后接入。

缺失或错位概率的 turn 留在图和后续 prompt 中，其目标位置 mask 为 0；不伪造概率。
同一轨迹仍有合格 turn 时可以训练它们；逐调用 trace 不再把坏 turn 单独列为训练目标。
原始 prompt token 缺失、结构损坏、无效 mask、模型/采样分布不匹配均拒绝导出。
如果整条轨迹没有有效训练信号也拒绝导出。所有失败目录保留。
Responses 服务端增量历史、远程压缩等协议能力以固定 OpenEnv 版本为界，不能自行从
transcript 补齐缺失前缀。升级 OpenEnv 时重新跑集成测试和真实 harness 验收。

## 输出及训练侧读取

每条 `rollouts/<group>-<replica>/` 下包含：

| 文件 | 内容 |
|---|---|
| `receipt.json` | task/group/replica、策略及 harness 版本、状态、奖励、覆盖级别和文件哈希 |
| `capture.json` | OpenEnv 调用图、所有可导出的分支、原请求/响应和验证结果 |
| `trace-entries.json` | OpenEnv 选中的逐调用原始训练字段 |
| `training-trace.json` | 验证后的原生 OpenEnv `TrainingTrace` JSON |
| `training-sequences.json` | root-to-leaf 训练序列，含 input_ids、mask 和对齐的 logprobs |
| `stdout.log`, `stderr.log` | harness 原生日志，失败也保留 |
| `artifacts/`, `artifacts.json` | verifier 运行前冻结的文件产物与哈希 |
| `score.json`, `verification/` | 评分结果和评分进程日志 |

导出目录中 `rollouts.jsonl` 一行是一条完整 rollout，内含 `training_trace.turns`。
每个 turn 的 `loss_mask` 覆盖 prompt+completion，prompt 为 0；
`per_token_logps` 仅与 completion 对齐。不要把它重新 tokenize，也不要把历史模型
输出在下一轮 prompt 中再次监督。GRPO 按 `group_id` 计算 rollout advantage。
任一 replica 不完整或条件不一致，整组进入拒绝清单；全组同分仍保留，是否过滤由 trainer 决定。

每行还包含 `training_sequences`，可直接使用 root-to-leaf 序列进行序列级训练：
`input_ids`、`loss_mask`、`logprobs` 等长，context 位置的 logprob 为 0 占位，
不能把这些 0 当作行为策略实际测得的概率。两种表示是二选一的训练输入，不要同时计算 loss。
多条 branch 属于同一个 rollout，不应当冒充多个独立 GRPO replica；分支共享的前缀如何
加权由训练端决定。`termination` 记录预算停止次数和输出被截断的调用。

## 与 capture proxy 功能的对应

| 功能 | 本入口的接法 |
|---|---|
| 四种 API | OpenAI Chat Completions / Responses、Anthropic Messages、Google GenerateContent 由上游转换 |
| prompt/sample token IDs 与逐 token logprob | 从引擎原样取得，不本地重新 tokenize |
| full-vocabulary sampling | 训练 session 固定 top_p=1、top_k=-1，并校验实际生效温度 |
| 引擎 probe、三级 capture、raw/processed | OpenEnv 首次接入探测；train/eval/auto 模式消费结果 |
| 精确前缀调用图 | 复用 OpenEnv 对重试、独立子代理和压缩后新根的处理 |
| root-to-leaf 序列与 mask | 原样归档并导出；同时提供去重后的逐调用训练视图 |
| 缺失/错位概率 | 上游在 ingest 时检查；下游核对坏 span 已 mask 为 0 |
| 任意 harness 的 session API | 原生 OpenEnv POST /sessions、GET /sessions/{id}/rollout 保留 |
| SSE、预算停止 | 引擎请求非流式，向 harness 重放 SSE；预算停止文字不进入训练数据 |
| localhost / admin key | 沿用上游启动校验；非 loopback 绑定需要管理 key |

上游关于 200/320 并发的观测不是本项目的性能保证。本版本没有进行高并发压测，
也没有在真实 GPU 引擎上验证学习曲线。采样并发默认为 2，应按实际部署逐步测量。

```python
from skill_rsi.rollout.export import load_training_trace

trace = load_training_trace("/absolute/path/to/rollout")
# trace 是 openenv.core.harness.training.TrainingTrace
for turn in trace.turns:
    input_ids = turn.prompt_token_ids + turn.completion_token_ids
    loss_mask = turn.loss_mask
    behavior_logprobs = turn.per_token_logps
```

该对象可供训练端 dataset/session adapter 使用；本改动不修改 `Skill_RSI_RL` 的
有限动作训练器，也不声称它已能直接消费本数据格式。

## 复验

```bash
python -B -m unittest discover -s tests/rollout -v
python -B -m unittest discover -s tests/adapters/codex
python -B -m unittest discover -s tests/emergence
node --test tests/adapters/dsh/late-events.test.mjs
```

集成测试使用真实 OpenEnv proxy、合成 HTTP 引擎、独立 subprocess harness 和 verifier，
无需 GPU/凭据。它验证数据和错误路径，不代表真实模型学习效果；真实部署还应对所用
harness/version、推理引擎和工具 parser 运行一次采样并核对产物。

本次验证环境：Linux、Python 3.12.16、OpenEnv 为上文固定提交。在仓库根目录运行，
新增测试的最小输入由 `tests/rollout/mock_harness.py` 和合成 HTTP 引擎生成。

| 检查 | 结果 |
|---|---|
| rollout 契约与端到端集成 | 23 通过，0 失败；含四种 API、三级捕获、图和 mask、SSE、预算、鉴权、整组拒绝 |
| 原有 Codex adapter 回归 | 41 通过，0 失败 |
| 原有 emergence 回归 | 35 通过，0 失败 |
| 原有 DSH late-events 回归 | 1 通过，0 失败 |
| Codex 原生采样 smoke | 未跑通：`codex-cli 0.172.0-alpha.2` 在发出模型请求前报 `failed to initialize in-process app-server client: Read-only file system (os error 30)` |
| Claude Code 原生采样 | 未运行：环境未安装该 CLI |
| GPU vLLM/SGLang、训练收益、高并发 | 未运行：没有配置真实模型服务或 GPU |

停用方式：停止 `rollout serve`，不再调用 `rollout collect`。集成只使用进程环境变量和
invocation 参数，不写入用户的 harness 配置；旧命令可继续运行。新输出使用独立目录，
回退代码不需要改写旧证据数据。
