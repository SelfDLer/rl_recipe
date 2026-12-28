# Demo-1.0 强化学习适配（CPU 示例）

[返回模板索引](../../README.md)

这个示例演示如何按照 [`models/`](../../../models/README.md) 的同一目录结构，把一个启动脚本和两份配套改动分散在三个公开上游仓库中，再一起归档、恢复和运行。它在 CPU 上训练一个两动作策略，奖励动作 1，观察选中动作 1 的概率如何变化。

## 训练方案

| 方案 | 说明 | 清单 |
| --- | --- | --- |
| [verl + VeOmni + vLLM (lowp)](verl-veomni-vllm-lowp/README.md) | 三个公开上游仓库的完整可运行 CPU 示例（FP16 舍入，无需 GPU 或权重）。 | [组件版本](verl-veomni-vllm-lowp/manifest.yaml) |

## 模型共用信息

- 仅使用 Python 标准库模拟两动作策略，不需要模型权重、Tokenizer、数据集或 GPU。
- 训练固定随机种子 42，批大小 64，学习率 0.5；采样概率和每次更新后的参数都舍入为 FP16。
- 真实模型新建适配草稿时请使用 [`templates/draft/`](../../draft/Model/README.md)，不要沿用本示例的补丁、锁文件或验证数值。
