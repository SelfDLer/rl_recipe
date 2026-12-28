# GLM-5.3-Flash 强化学习适配

[返回模型索引](../../README.md)

先整理 slime 调度、Megatron 训练和 SGLang 采样之间的接口，确认模型权重能在训练端与推理端之间同步。

## 训练方案

| 方案 | 首项工作 | 清单 |
| --- | --- | --- |
| [slime + Megatron + SGLang (base)](slime-megatron-sglang-base/README.md) | 确认 slime 启动参数与模型配置，记录权重转换和同步方式。 | [组件版本](slime-megatron-sglang-base/manifest.yaml) |

## 模型共用信息

权重版本、来源、Tokenizer、数据格式及模型专有的转换要求待确认。不同后端的依赖、脚本和验证记录分别放在各方案目录。

以上方案均为适配草稿，尚未发布补丁或验证训练结果。
