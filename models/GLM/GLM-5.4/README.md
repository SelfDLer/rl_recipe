# GLM-5.4 强化学习适配

[返回模型索引](../../README.md)

优先整理 verl + FSDPTurbo + SGLang 方案。两套方案分别记录组件基线、补丁和环境，避免把一套后端的验证结论直接用于另一套。

## 训练方案

| 方案 | 首项工作 | 清单 |
| --- | --- | --- |
| [verl + FSDPTurbo + SGLang (base)](verl-fsdpturbo-sglang-base/README.md) | 先归档各组件的原始提交，区分 FSDPTurbo、FSDPTraining 和 verl 各自的改动。 | [组件版本](verl-fsdpturbo-sglang-base/manifest.yaml) |
| [verl + Megatron + SGLang (base)](verl-megatron-sglang-base/README.md) | 核对 Megatron 的模型实现、权重映射和并行配置，单独验证与 SGLang 的权重同步。 | [组件版本](verl-megatron-sglang-base/manifest.yaml) |

## 模型共用信息

权重版本、来源、Tokenizer、数据格式及模型专有的转换要求待确认。不同后端的依赖、脚本和验证记录分别放在各方案目录。

以上方案均为适配草稿，尚未发布补丁或验证训练结果。
