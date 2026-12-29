# Qwen4-35B-A3B

[模型总索引](../../README.md)

## 方案列表

| 方案 | 状态 | 补丁 | 实测范围 |
| --- | --- | --- | --- |
| [verl + FSDP-Turbo + vLLM](verl-fsdpturbo-vllm-base/README.md) | draft | 0 | 单机 8 卡 Geo3K 多模态 GRPO，完成 129 步 |

## 模型共用约定

使用经审查的 Hugging Face 格式 Qwen4-35B-A3B 权重、分词器与多模态处理器。请保留模型目录中的配置和分片索引。Geo3K 样本需要包含图片、提示词和评分信息。

## 已知问题与迁移提示

启动入口默认允许加载模型目录中的自定义代码。迁移前核对权重和处理器版本，并检查训练、推理侧的图片预处理是否一致。已知版本与复现边界见[组件清单](verl-fsdpturbo-vllm-base/manifest.yaml)和[实验报告](verl-fsdpturbo-vllm-base/results/geo3k-grpo/20261229-r01/README.md)。
