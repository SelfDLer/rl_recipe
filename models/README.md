# Ascend NPU RL Model Zoo

<!-- 本文件由 `python -m tools.recipe index` 自动生成，禁止手工修改。 -->

按模型系列与版本归档 Ascend NPU 上的 RL 适配方案（支持 0-patch 纯上游归档、Fork 归档与带补丁归档）。
新增方案请参考 [`templates/`](../templates/README.md) 或执行：

```bash
python -m tools.recipe init <Family>/<Model>/<framework>-<training>-<rollout>-<tag>
```

**当前共 1 个模型、1 套方案（已验证 0 套，草稿 1 套）。**

## 模型索引

| 系列 | 模型 | RL 框架 | 训练后端 | 推理后端 | Tag | 补丁与来源 | 环境快照 | 状态 | 清单 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen | [Qwen4-35B-A3B](Qwen/Qwen4-35B-A3B/README.md) | `verl` | `fsdpturbo` | `vllm` | `base` | 0（含 Fork） | [快照](Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base/env/snapshot.json) | [草稿](Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base/README.md) | [manifest](Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base/manifest.yaml) |

## 特性支持矩阵

以下能力自动汇总自各方案 `manifest.yaml` 的 `features` 字段（仅登记已验证通过的能力）。

| 模型与训练方案 | BF16 | MXFP8 | Zero Diff | MTP | EPLB | LoRA |
| --- | --- | --- | --- | --- | --- | --- |
| [Qwen4-35B-A3B · verl/fsdpturbo/vllm (base)](Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base/README.md) | — | — | — | — | — | — |
