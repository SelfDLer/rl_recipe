# MiniMax-M4 强化学习适配

[返回模型索引](../../README.md)

先确认模型配置、Tokenizer 和权重格式，再验证两种训练后端和 SGLang 的对接。基础训练通过后，再分别记录低精度、MTP 或 EPLB 等特性的实测结果。

## 训练方案

| 方案 | 首项工作 | 清单 |
| --- | --- | --- |
| [verl + Megatron + SGLang (base)](verl-megatron-sglang-base/README.md) | 先核对 MoE 专家编号和分片权重映射，再检查训练更新后的推理权重。 | [组件版本](verl-megatron-sglang-base/manifest.yaml) |
| [verl + FSDPTurbo + SGLang (base)](verl-fsdpturbo-sglang-base/README.md) | 先核对参数分片与模型加载，再检查权重聚合、同步和 Rollout 输出。 | [组件版本](verl-fsdpturbo-sglang-base/manifest.yaml) |

## 模型共用信息

权重版本、来源、Tokenizer、数据格式及模型专有的转换要求待确认。不同后端的依赖、脚本和验证记录分别放在各方案目录。

以上方案均为适配草稿，尚未发布补丁或验证训练结果。
