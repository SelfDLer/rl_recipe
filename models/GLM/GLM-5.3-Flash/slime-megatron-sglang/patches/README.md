# GLM-5.3-Flash · 组件补丁

按实际修改的 Git 仓库归档。下表列出候选文件名，目前没有已发布的补丁。

| 补丁文件 | 对应改动 |
| --- | --- |
| `slime.patch` | 任务调度、采样接口和权重同步 |
| `megatron.patch` | 模型实现、专家并行和检查点转换 |
| `mindspeed.patch` | 昇腾训练适配和算子替换 |
| `sglang.patch` | 模型加载、采样和权重更新 |
| `sgl-kernel-npu.patch` | 独立的 NPU 推理算子 |
| `transformers.patch` | 模型配置、Tokenizer 和权重加载 |

若没有使用独立的 MindSpeed 仓库，移除对应预留项。 生成补丁后，更新 [清单](../manifest.yaml) 中对应组件的 `patch` 路径。
