# Demo-1.0 强化学习适配（CPU 示例）

[返回仓库说明](../../../README.md) · [模型索引](../../../models/README.md)

这个示例演示如何按照 [`models/`](../../../models/README.md) 的同一目录结构，把一个启动脚本和两份配套改动分散在三个公开上游仓库中，再一起归档、恢复和运行；同时展示同一模型、同一后端组合下不同 `tag`（`base` 与 `lowp`）如何互相独立存放。

## 训练方案

| 方案 | Tag | 说明 | 清单 | 实验结果 |
| --- | --- | --- | --- | --- |
| [verl + VeOmni + vLLM (base)](verl-veomni-vllm-base/README.md) | `base` | 标准 FP32 精度 CPU 基线示例（无需 GPU 或权重）。 | [组件版本](verl-veomni-vllm-base/manifest.yaml) | [实验记录](verl-veomni-vllm-base/results/README.md) |
| [verl + VeOmni + vLLM (lowp)](verl-veomni-vllm-lowp/README.md) | `lowp` | FP16 舍入低精度 CPU 变体示例（与 `base` 独立存放）。 | [组件版本](verl-veomni-vllm-lowp/manifest.yaml) | [实验记录](verl-veomni-vllm-lowp/results/README.md) |

## 模型共用信息

- 仅使用 Python 标准库模拟两动作策略，奖励动作 1，不需要模型权重、Tokenizer、数据集或 GPU。
- 训练固定随机种子 42，批大小 64，学习率 0.5；`base` 使用 FP32 精度，`lowp` 将采样概率和参数更新舍入为 FP16。
- 真实模型新建适配方案时，只参考本示例的目录与文件结构，不要沿用本示例的补丁、锁文件或验证数值。
