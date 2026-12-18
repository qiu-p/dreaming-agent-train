# Pi Harness 兼容性测试

本次接入针对 Dreaming Agent Train 的 DSW 路径。服务器测试目录为 `/var/tmp/pi-dsw-1217`，原训练目录为 `/var/tmp/dream-smoke-1211`。两者共用模型、数据、上游依赖和 Python 环境，任务库、日志、评测缓存和新 checkpoint 相互隔离。

## 运行边界

- Node 22.22.0 使用锁文件里的 `@earendil-works/pi-agent-core` 和 `@earendil-works/pi-ai` 1.10.0。每条轨迹启动单独的 Node 进程，使用原生 `runAgentLoop`、OpenAI 兼容 provider、串行工具调度和回合回调。
- Python 的 `run_builder` 按 `agent.name` 选择 Pi 或原有 ReAct。只有 `list`、`read`、`create`、`merge`、`delete`、`finish` 六个工具对模型可见。问题、标准答案和评分服务由 Python 持有。Pi 无命令执行工具。
- 训练时 Pi 直接向指定的 Uni-Agent session 发请求。Gateway 记录采样 Token、概率和掩码。评测时 Pi 直连 vLLM，按题包和重复编号使用相同初始种子，逐轮加一。每条轨迹上限 32 轮，每轮最多生成 1024 token。
- 保留现有历史压缩阈值、摘要服务和终止语义。未启用 Pi Coding Agent 的默认终端、技能和自动压缩。服务故障中断对应任务，不能生成替代奖励。
- 测试用冻结 Qwen3.5-4B 代替 DeepSeek 执行辅助工作。该设置仅在 `DSW_HARNESS=pi` 且 `PI_LOCAL_HELPER=1` 时启用。本地服务的上下文为 32768 token，长输入从左侧截断，保留输出预算。原方舟配置保持独立。

## 复查

在服务器测试目录运行以下命令。前两行仅设置当前 shell 的环境，测试使用脚本化模型响应。

```bash
cd /var/tmp/pi-dsw-1217
source paths.sh
python -m pytest -q dreaming-agent-train/tests/test_{pi_dsw,pi_gateway,upstream_gateway,trajectory}.py
```

`pi_eval_smoke.sh` 读取按字符串排序的前两个保留题包，各运行一次 Base 和 RL85。每个非空工作区由读者独立作答四次。评测脚本要求本机 18450 端口仅提供 base 和 rl85，18452 端口提供 local-helper。脚本会复用已构建的工作区和已成功评分的记录。评测失败重试以最后一次成功请求内的读者记录为准。

单步入口为 `DSW_HARNESS=pi PI_LOCAL_HELPER=1 bash one.sh sync <新运行名>`。需要先退出 18450 的评测服务并保留 18452 辅助服务。该入口只生成一个全局步，固定 8 个训练题包、每包 4 条轨迹。为辅助模型保留显存，rollout 的 gpu_memory_utilization 从 0.68 调为 0.48。轨迹因压缩分段，一个全局步可能包含多次优化器更新。

`verify_update.py` 读取两张卡的 LoRA、优化器和额外状态，检查梯度、LoRA B、步数和数据游标。`pi_audit.py` 检查选中轨迹、读者访问范围、重试和训练集隔离。兼容性结果只说明这套链路可以运行，两个题包的分数不适合用来比较模型或 Harness 优劣。
