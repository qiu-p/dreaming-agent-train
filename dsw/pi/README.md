# Pi Harness 在 DSW 上的三组实验

这里整理了基于 `cc133f0` 的 Native、CA 和 SC 代码。三个方案共用原生 [Pi SDK 入口](../../harnesses/pi/runner.ts)、[任务协议](../../packages/skill-rsi/skill_rsi/rollout/runners/pi.py)、[训练配方](../../configs/experiments/librarian/)和 verl 同步训练流程。默认仓库保留 Docker 执行方式。以下安装命令只用于**可信的单租户 Linux DSW**。本地子进程和独立评分器没有容器级隔离能力。

| 模式 | 训练信号 | 代码 |
| --- | --- | --- |
| `native` | 终局得分经原生 GRPO 计算，整条会话共用优势 | [本地部署适配](patches/native.patch) |
| `ca` | 每 4 轮取一次中间快照，最多 4 次，跳过终点。对相邻评分做差，从后向前计算折扣回报，再按同题有效轮次标准化 | [采样](ca/ca_turns.py) · [优势](ca/ca_backend.py) · [配置](ca/ca.json) |
| `sc` | 每次真正压缩时保留快照。第 i 段优势等于原生 GRPO 优势加上 λ × (该段评分增量 − 终局分 / 总段数) | [采样](sc/ca_turns.py) · [优势](sc/ca_backend.py) · [配置](sc/sc.yaml) |

CA 的折扣系数为 0.9，按轮映射到实际保留的生成 token。SC 默认 λ 为 1，局部优势按段求和为零，按 token 加权后未必为零。两者都把提示、工具输出、补齐和未完成轨迹排除在策略损失之外。Builder 结束后才评分，空库取零，没有新写入时复用上次中间得分。CA 单独评终局，SC 也对终局应用复用规则。评测关闭中间评分，仍然评估未正常结束的最终工作区，报告准确率时请同时看 finished、轮数和压缩次数。

## 部署

每个方案使用一份新源码归档和独立的 vendor 目录。不要共用可写源码或运行目录。安装器拒绝直接修改 Git 工作树。示例从仓库根目录开始，需 Git、uv、两张 GPU、Node ≥22.19、npm 和已授权的模型及 BrowseComp-Plus 数据。先按[训练指南](../../docs/agent-training-integration.md)检查环境版本。

```bash
set -euo pipefail
umask 077
work=$(mktemp -d /var/tmp/pi-ca.XXXXXXXX)
git -c core.autocrlf=false archive HEAD | tar -x -C "$work"
cd "$work"
bash scripts/setup-gpu.sh fsdp
vendor/uni-agent/.venv/bin/python -m dreaming_agent_train.cli verl-patch --apply
npm ci --prefix harnesses/pi --ignore-scripts --no-audit --no-fund

# 在全新的归档里三选一，native、ca、sc
.venv/bin/python dsw/pi/install.py ca
```

安装器按顺序应用 `native.patch`、共用的 `credit.patch` 和选定的 `ca.patch` 或 `sc.patch`。Native 只应用第一个补丁。SC 可直接从干净基线安装。安装失败时保留现场并换用新归档。切回默认实现时使用未修改的原仓库和原始依赖，不复用打过补丁的 vendor。

- 将 Qwen3-14B 模型目录放到 `models/Qwen3-14B`，让 `node/bin/node` 指向对应 Node 可执行文件。都可以使用只读软链接。
- 将环境变量 `B` 设为包含 `train/` 和 `heldout50/` 的数据根目录绝对路径。在调用数据准备和评测的两个终端中保持一致。
- 若 vLLM 容器共享内存约为 64 MiB，可在部署目录用训练解释器执行一次 `python dsw/pi/small_shm.py`。其局部覆盖依赖特定 vLLM 源文件结构，常规节点可跳过。
- 运行前确认本机 8101–8103、18450 端口可用。固定模型代理通过终端隐藏输入读取 Ark 密钥，只监听回环地址。使用该代理会把模型请求发送到火山方舟并产生费用，需预先确认数据授权。不要在 Git、命令行参数、配置或日志中保存凭据。

## 分阶段运行

在部署根目录运行以下命令。先开一个单独的终端启动固定模型代理，等待日志出现 ready，保持进程运行。完成实验后用 Ctrl+C 停止。

```bash
source dsw/pi/paths.sh
python -u dsw/pi/fixed.py >fixed.log
```

另一个终端在同一目录准备数据并做单步验收。保持默认 Python 断言开启。验收需要真实 GPU 和外部评分接口。

```bash
export B=/private/browsecomp_plus
bash dsw/pi/prepare.sh
bash dsw/pi/run.sh smoke
```

`smoke` 通过后即退出。核对 `runs/librarian/pi-smoke/audit.json`，CA 和 SC 另看 `smoke-ca/reports/` 的逐轮或逐段明细和有序 token 匹配结果。以下两步均需单独执行。

```bash
# 可选，指定尚不存在的私有归档目录，父目录应已挂载
# export PI_ARCHIVE=/private/experiments/unique-run
bash dsw/pi/run.sh formal
bash dsw/pi/run.sh evaluate
```

正式训练从 Base 到 step 30，再从本组 step 30 恢复至 step 60。每步 8 题 × 4 条轨迹，每 5 步保存 checkpoint。评测导出两份 LoRA，在 50 题上逐题运行 4 次，Native 额外评测 Base。每组模型使用相同的题号及重复种子。不要对不可信的 checkpoint 运行权重导出或审计。

## 日志与验证

- `runs/librarian/pi-{30,60}/audit.json` 给出每步终局奖励、结束数、组内奖励差异、片段数、采样 token 和梯度范数。`runs/librarian/paired/` 保存 JSONL、逐题 CSV 和配对 Bootstrap 统计。
- 正式 CA 和 SC 的 `formal-ca/batch-*/groups.json`、`actual.pt` 及 `formal-ca/loss/` 只留在部署目录。每个 batch 按首个采样 slot 编号。启用 `PI_ARCHIVE` 后仅归档校验过的 checkpoint、训练汇总和评测文件。需要逐轮分析时请在释放节点前单独将明细备份到私有存储。
- 本次整理合并了各方案的部署、训练和评测脚本，移除了特定实例路径及单次故障恢复操作。训练代码以实验脚本为依据，未保存每次历史运行的完整服务器镜像。

从普通开发仓库运行离线测试，CPU 张量检查需要 PyTorch。

```bash
python -m pytest -q tests/test_pi_credit.py
ruff check dsw/pi tests/test_pi_credit.py
```

在已安装的 CA 或 SC 部署根目录，可运行相应的合成测试。SDK 夹具需要 pytest 和 aiohttp。它们不启动正式训练。

```bash
source dsw/pi/paths.sh
python "dsw/pi/$mode/check_$mode.py"
python "dsw/pi/$mode/check_pi_ca.py"
```
