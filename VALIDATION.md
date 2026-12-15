# 本地验证记录

验证日期：2026-12-06。环境：macOS ARM64、Python 3.12.14、Docker Desktop 29.8.0。

## 这次收敛的边界

- 默认使用 Uni-Agent 原生 runner，普通任务在未安装 Skill_RSI 时也能解析配置和执行原生评估。
- Librarian 唯一业务实现位于 `packages/skill-rsi/skill_rsi/benchmarks/librarian`。根目录保留通用 catalog、dataset、训练和评估，不再保留旧任务副本。
- Skill_RSI 的任务插件与宿主干预独立；只有显式配置 `intervention` 才加载 hook/MCP/记忆 Runtime。
- ReAct 和 Mini SWE 使用各自上游原生循环，通过独立工具镜像复用同一份任务、评分与私有输入边界。

删除了 9 个旧业务源模块、旧任务生成和镜像构建脚本、3 个旧镜像构建文件、旧根 Docker ignore 及 2 个旧专用测试文件，共 17 个文件。
旧固定 answerer/judge 的独有 HTTP 回归已迁到唯一实现；根评估→冻结 Librarian→私有 grader 增加了实际链路验证。
生产与脚本代码净减少 736 行。原文件有仓库外逐字节备份，删除前核对了清单和 hash。

额外的小重构只统一 verifier 参数解析、去掉一次重复产物遍历/哈希，以及清理确认未使用或重复的 import。
为保留旧链路的功能，桥接补齐 accuracy/metrics 与正常 unfinished 状态；没有重写 agent loop、learner、评分公式或 token capture。

## 最终回归

- 根项目完整测试：**74 passed**，含实际 pinned Uni-Agent/Hydra/verl、SC CPU梯度、动态数据恢复、原生/可选 runner 分流、真实 Librarian 私有评分与评估恢复。
- Skill_RSI 核心环境完整测试：**169 passed、46 skipped、76 subtests passed**。跳过项为需要另外依赖或显式 Docker 镜像的 opt-in 测试，并非全部功能已在此环境运行。
- 带 Uni-Agent/verl/Librarian 依赖的集成与评分测试：**29 passed、6 subtests passed**，启用 Python Docker 镜像，包含宿主干预和凭据/模型角色隔离。
- 独立工具镜像实际 Docker：**3 passed**，覆盖 ReAct 完成、ReAct 正常步数耗尽、Mini 两个并发工具卷；使用真实任务操作、私有评分、资源清理和脚本化 policy。ReAct 工具表最终对齐 stateful_shell 后，两项 ReAct 回归再次通过。
- 干净 Skill_RSI wheel：**38 tests passed**，包括真实 Docker 组合；包内 **146 个运行文件**逐项与 Desktop 源码对比，sdist 包含独立模型策略 prompt/manifest。
- 干净根 wheel：无旧 Librarian/agents/runner 模块；**未安装 Skill_RSI**时两个通用配方和 CLI 可用，Skill_RSI 只出现在 `tasks` 可选依赖中。
- 根 `src/tests` 的 Ruff 全通过。第一方未使用 import/变量和重复定义检查通过；继承的 Skill_RSI 代码仍有行长、import 排序等存量提示，本轮没有声称全仓 Ruff 清零。
- 4 个 shell 脚本 `bash -n`、DSH Node 回归 1 项、README 本地链接检查通过。

根测试与部分集成存在 Ray/torchdata 的上游弃用提示，不影响上述结果。测试计数属于不同环境，部分用例重叠，不应相加成独立用例总数。

## 复验入口

根项目安装脚本见 README。在对应环境中运行：

```bash
# 根目录，包含固定 Uni-Agent/verl 与可选任务插件的开发环境
.venv/bin/python -m pytest -q -p no:cacheprovider tests
.venv/bin/python -m ruff check --no-cache src tests

# packages/skill-rsi，基础 / OpenEnv 开发环境
python -m pytest -q -p no:cacheprovider tests

# packages/skill-rsi，包含 Uni-Agent/verl/Librarian 的训练开发环境
SKILL_RSI_TEST_DOCKER_IMAGE=mirror.gcr.io/library/python:3.11-slim \
  /path/to/training-python -m pytest -q -p no:cacheprovider \
  tests/integrations tests/benchmarks/test_librarian.py tests/benchmarks/test_librarian_grading.py
```

工具镜像工作流的环境变量与命令见 `packages/skill-rsi/tests/benchmarks/test_react_docker.py`、`test_librarian_split_docker.py` 的 opt-in 条件。
所有 Docker fixture 使用公开合成输入与本地脚本化模型，未发送真实用户任务或调用付费模型。

## 未覆盖范围

本机没有 H20：未验证真实模型加载、CUDA kernel、跨机权重同步、训练 optimizer step、显存上限、吞吐或收敛。
宿主干预测试通过合成 CLI 驱动实际 Skill_RSI callback；未验证真实 Codex/Claude Code/DSH 版本的完整宿主能力。
初始 H20 示例为 8 learner + 4 rollout GPU；几百 B 配方仅提供并行参数入口，不构成容量承诺。
固定 Megatron 后端不支持 score centering，FSDP2 使用上游 SC。未声称完整实现 IMPALA/V-trace、success offset 或 loss floor。
