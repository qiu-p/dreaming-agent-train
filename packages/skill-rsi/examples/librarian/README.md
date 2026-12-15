# Librarian 任务插件

独立组合方式已提供：参见 [独立 harness 工具镜像](../../doc/user/09_独立Harness工具镜像.md)。
`build-split-images.sh` 构建同一任务镜像与 Mini SWE、ReAct 两个工具镜像，`harness-runtime.json` 可供任务导出使用；
`build-image.sh`、`harness.json` 与 `rollout.json` 展示一体部署方式，两种部署复用同一份任务源码。

Skill_RSI 负责冻结任务、分组 rollout、容器、Capture、轨迹和训练数据导出。
这个插件只提供公开文档工作区、原版 Librarian 文件操作和私有 verifier。
不依赖 Uni-Agent，也不包含 learner。通用 Mini SWE runner 位于
`skill_rsi.rollout.runners.mini_swe`，ReAct runner 位于 `skill_rsi.rollout.runners.react`，两者可用于其他任务插件。
ReAct 工具仅加载固定 Uni-Agent 的原生循环，任务镜像提供其 stateful shell 所需的 bash/tmux。
两者都不自动启用 Skill_RSI 宿主干预。

## 安装与准备输入

从仓库根目录运行，使用 Python 3.11 或 3.12：

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[rollout,librarian]'
.venv/bin/python examples/librarian/bootstrap_runtime.py --venv .venv-librarian
bash examples/librarian/build-image.sh
```

Docker Hub 不可达时，可使用官方 Google Docker 缓存：

```bash
PYTHON_BASE=mirror.gcr.io/library/python:3.11-slim bash examples/librarian/build-image.sh
```

bootstrap 在独立环境安装原版 Librarian `27c9d86391b5da9c04e88b920076fa3867782bb9`，
校验源码归档 SHA256，使用 CPU Torch。它不会修改主环境或用户宿主 CLI 配置。
Docker 镜像包含原版 Librarian runtime，以及固定版本 Mini SWE 2.2.8 / LiteLLM 1.81.7。
`build-image.sh` 通过 `build_context.py` 的明确文件清单读取 Dockerfile、公开 runtime 和通用 runner，
使用 Python `Path.read_bytes()` 构造 tar，再通过标准输入传给 `docker build -`。
构建上下文不包含私有任务、grader、运行记录、虚拟环境或整个仓库；这种方式在普通文件系统和
由宿主透明读取的文件系统上使用相同的源码字节。需要指定解释器时可设置 `PYTHON`。

生产任务先复制并编辑 `source-model.json`，填写公开文档、私有问题/答案及固定 answerer/judge 服务。
任务定义是以 task id 为键的 JSON 对象。只做离线管线测试时使用显式 `source-smoke.json`：

```bash
.venv-librarian/bin/python -m skill_rsi.benchmarks.librarian.prepare \
  --source examples/librarian/source-smoke.json --output runs/librarian-inputs
```

输出目录必须不存在。准备阶段创建 `tasks.json`、`public/<id>/raw_docs`、公开 manifest 和初始快照；
私有 `private/tasks.json` 单独保存原始文档、问题、答案及评测配置。
`prepare()` 只复制已准备的文件，因此不同 replicas 使用完全相同的冻结输入。
`configuration()` 只公开私有配置的内容摘要；配置变化会中止复验。

## 采集与导出

修改 `rollout.json` 中模型、checkpoint 标识和端点。
answerer/judge 使用固定服务，builder 使用 Capture 的会话端点。
默认 executor 为固定 extractive baseline；需要模型摘要时将 executor.mode 改为 model，配置独立固定服务。
认证名称放在 `api_key_env`，实际凭据放在 verifier 的宿主环境；
Docker executor 需要的变量必须在执行配置的 `pass_env` 中显式列出。

设置宿主环境变量 `SKILL_RSI_CAPTURE_ADMIN_KEY` 后，启动 Capture。
Docker 需要能够连接监听地址，管理端点必须启用该 admin key：

```bash
.venv/bin/skill-rsi rollout serve --llm-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3-14B --bind 0.0.0.0 --port 8100 \
  --admin-key-env SKILL_RSI_CAPTURE_ADMIN_KEY
```

另一个终端中运行：

```bash
.venv/bin/skill-rsi rollout collect --config examples/librarian/rollout.json
.venv/bin/skill-rsi rollout export --batch runs/librarian-rollouts --output runs/librarian-training-data
```

采集结果保留真实 token ids/logprobs 和失败回执；只导出满足契约的完整 replica groups。
模型必须支持 Capture 所需的 token 级响应；普通文本兼容端点不能凭空产生训练轨迹。
`harness.json` 是可复用的单个 custom harness 配置，供任务导出接口使用。
`collect` 会自行冻结本批次的输入。单独执行下面的 `freeze` 用于在线训练桥接复用任务，
不会让后续 `collect` 改为读取该目录；桥接步骤见 `doc/user/07_UniAgent任务桥接.md`：

```bash
.venv/bin/skill-rsi rollout freeze --config examples/librarian/rollout.json \
  --output runs/librarian-suite
```

builder 只接收公开文档和不含未来问题的任务指令。文件操作复用原版 state 和 frozen executor；
verifier 在容器结束后从可信私有记录重建 corpus，验证输出快照，再调用原版
`SyntheticFilesystemReward`。默认终局奖励关闭额外 shaping，按多个私有问题平均，可返回连续值。
answerer 只读 synthetic workspace；固定模型服务失败、超时、损坏快照会保留失败状态，不冒充正确的零分样本。
保留了额外的 snapshot 路径校验。原版 Tinker 环境的批量工具、history compaction 和逐步奖励不属于此插件。

## 不调用付费模型的复验

```bash
.venv-librarian/bin/python -m unittest discover -s tests/benchmarks -p test_librarian.py -v
SKILL_RSI_TEST_LIBRARIAN_IMAGE=skill-rsi-librarian:dev \
SKILL_RSI_LIBRARIAN_PYTHON="$PWD/.venv-librarian/bin/python" \
  .venv/bin/python -m unittest discover -s tests/benchmarks -p test_librarian_docker.py -v
```

Docker 测试实际启动 OpenEnv、两个隔离容器和原生 Mini SWE，执行原版 Librarian 工具、
私有打分并导出完整组，最后检查容器清理。仅推理服务响应和 smoke answerer 是确定性测试替身；
这证明管线接通，不证明模型能力或训练收益。生产评测请使用 mode=model。

停止采集即可停用插件；无需卸载宿主或更改其配置。运行数据默认写入 `runs/`，失败样本也保留；
私有任务文件和运行目录不得提交。需要重建时使用新的输出目录，不覆盖既有证据。
