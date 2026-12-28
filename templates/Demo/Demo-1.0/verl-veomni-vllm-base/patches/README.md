# Demo-1.0 · 组件补丁 (base)

按实际修改的 Git 仓库归档，[lock.json](lock.json) 记录各仓基线、还原后的 Git 文件树 ID 及补丁 SHA-256。

| 补丁文件 | 对应改动 |
| --- | --- |
| [`verl.patch`](verl.patch) | 新增 `examples/rl_recipe/train.sh` 与 `train.py`（奖励与训练循环） |
| [`vllm.patch`](vllm.patch) | 新增 `examples/rl_recipe/demo_rollout.py`（FP32 策略采样） |
| [`veomni.patch`](veomni.patch) | 新增 `examples/rl_recipe/demo_update.py`（FP32 REINFORCE 更新） |

补丁路径已在 [清单](../manifest.yaml) 中登记。禁止手工编辑 `.patch` 文件；修改源码后应重新导出并更新 `lock.json`。
