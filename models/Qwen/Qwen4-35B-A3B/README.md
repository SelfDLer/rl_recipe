# Qwen4-35B-A3B

[返回首页](../../../README.md)

在 Ascend NPU 上验证 Qwen4-35B-A3B 的图文采样、MoE 训练与推理侧的权重同步。

## 支持的特性与后端

<!-- AUTO-RECIPES:START -->
| 特性 | 后端与方案（性能与精度） | 状态 | 来源与补丁 | 清单 |
| --- | --- | --- | --- | --- |
| **Base (BF16)** | [`verl` + `fsdpturbo` + `vllm` (`base`)](verl-fsdpturbo-vllm-base/README.md) | 草稿 | 0（含 Fork） | [manifest](verl-fsdpturbo-vllm-base/manifest.yaml) |
| **LoRA** | [`verl` + `fsdpturbo` + `vllm` (`lora`)](verl-fsdpturbo-vllm-lora/README.md) | 草稿 | [1](verl-fsdpturbo-vllm-lora/patches/README.md)（含 Fork） | [manifest](verl-fsdpturbo-vllm-lora/manifest.yaml) |
| **Zero Diff** | — | — | — | — |
| **低精 (MXFP8/FP8)** | — | — | — | — |
| **MTP** | — | — | — | — |
| **EPLB** | — | — | — | — |
<!-- AUTO-RECIPES:END -->

## 模型共用约定

| 检查项 | 约定内容 | 核对方式 / 备注 |
| --- | --- | --- |
| 权重与来源 | Hugging Face 格式的 Qwen4-35B-A3B | 仅使用可信来源的权重与自定义代码。原始 revision 未留存 |
| Tokenizer 与模板 | 同一模型目录的分词器、处理器和对话模板 | 对照训练与推理两侧的图像占位符、特殊 token 和预处理结果 |
| 架构要点 | 多模态输入和 MoE 专家路由 | 核对图文输入以及训练端与推理端的专家分片映射 |
| 权重转换与同步 | 由锁定版本的训练与推理框架加载和同步 | 迁移并行策略时重新验证权重加载、更新和更新后的采样 |

## 已知问题与迁移提示

本次没有锁定权重、处理器和分词器的独立版本。迁移到其他版本前，建议先比较同一条图文样本的编码及解码结果。单次运行的限制见[方案说明](verl-fsdpturbo-vllm-base/README.md#异常与结论边界)。
