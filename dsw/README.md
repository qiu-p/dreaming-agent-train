# PAI-DSW 运行辅助

在部署节点从仓库根目录运行，完整流程见[训练指南](../docs/agent-training-integration.md)。DSW 脚本复用通用训练入口。数据转换、任务工具、训练循环、观测与评估分别由对应的通用模块负责。

```bash
export DREAM_TRAIN_PYTHON="$PWD/vendor/uni-agent/.venv/bin/python"
cfg=configs/experiments/librarian/pi-smoke.yaml
"$DREAM_TRAIN_PYTHON" dsw/preflight.py --config "$cfg"
bash dsw/launch.sh "$cfg"
"$DREAM_TRAIN_PYTHON" dsw/archive.py runs/librarian/pi-smoke/global_step_1 \
  --destination /private/persistent/librarian/pi-smoke
```

- `preflight.py` 在当前节点检查配置、补丁、任务目录、固定顺序、镜像、GPU 数量和恢复凭据。它不会启动模型或探测计费接口。
- `launch.sh` 自动先执行同一预检，然后调用 `dream-train train`。默认使用 `scripts/setup-gpu.sh` 创建的训练环境。
- `archive.py` 向指定本地目录或已挂载的持久存储复制已校验的 checkpoint 文件，并复核副本。目标必须与源目录分开。仅归档校验清单中的文件，源数据、冻结 suite、配方、顺序文件、模型版本与评估日志需另外保留。

示例路径需替换成已授权的私有位置。不要把训练数据或 checkpoint 提交进 Git。

[Pi Harness 三组实验](pi/README.md)提供可信单租户 DSW 上的 Native、逐轮 CA 和片段级 SC 部署、单步验收、训练及配对评测说明。
