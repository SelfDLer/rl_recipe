# 组件补丁说明

| 补丁文件 | 触发条件 / 原始报错 | 改动文件与原因 | 回退方式 |
| --- | --- | --- | --- |
| [verl.patch](verl.patch) | 冻结词表的 FSDP-Turbo 拒绝标准 LoRA 路径。仅在训练端增加适配器还会使推理端遗漏增量。 | `fsdp_turbo_impl.py` 在分片前注入适配器，仅将可训练参数交给 AdamW。`q4_lora.py` 冻结底座，为语言模型自注意力 Q/V 投影增加低秩分支。同步时对临时张量计算 `W + (alpha/r) BA`，按原键交给 vLLM，并保存适配器。 | 停止当前任务，在新的干净目录恢复 [Base 方案](../../verl-fsdpturbo-vllm-base/README.md) 并使用其训练脚本。不要将 LoRA 权重当作完整模型加载。 |

补丁仅覆盖本次单机训练和完整权重同步路径。不要同时设置框架的 PEFT `lora_rank`。不设置 `Q4_RANK` 时沿用原引擎。
