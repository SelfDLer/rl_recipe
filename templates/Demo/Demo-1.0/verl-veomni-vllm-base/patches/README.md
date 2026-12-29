# Demo-1.0 · 组件补丁 (base)

按实际修改的 Git 仓库归档，[lock.json](lock.json) 记录各仓基线、还原后的 Git 文件树 ID 及补丁 SHA-256。

| 补丁文件 | 对应改动 |
| --- | --- |
| [`verl.patch`](verl.patch) | 新增 `examples/rl_recipe/train.sh` 与 `train.py`（奖励与训练循环） |
| [`vllm.patch`](vllm.patch) | 新增 `examples/rl_recipe/demo_rollout.py`（FP32 策略采样） |
| [`veomni.patch`](veomni.patch) | 新增 `examples/rl_recipe/demo_update.py`（FP32 REINFORCE 更新） |

补丁路径已在 [清单](../manifest.yaml) 中登记。禁止手工编辑 `.patch` 文件；修改源码后应重新导出并更新 `lock.json`。

## 改动如何迁移

- `verl` 中的循环串联采样、奖励和更新。检查命令入口与调用关系，定位数据流中第一个发生变化的环节。
- `vllm` 的 `probability` 决定采样概率的舍入点，`veomni` 的 `update` 决定更新后 logit 的舍入点。这两处都是 Demo 专用实现。
- 归档真实模型时，每个组件写明触发条件、受影响的函数或层、改动原因、回退方式和回归报告。沿用上游实现的组件也记录版本，在清单中保持 `patch: null`。
