# MiniMax-M4 · 组件补丁

按实际修改的 Git 仓库归档。下表列出候选文件名，目前没有已发布的补丁。

| 补丁文件 | 对应改动 |
| --- | --- |
| `verl.patch` | 训练编排、奖励接口和权重同步 |
| `fsdpturbo.patch` | 参数分片、训练执行和权重导出 |
| `fsdptraining.patch` | 模型注册、训练实现和配置映射 |
| `sglang.patch` | 模型加载、采样和权重更新 |
| `sgl-kernel-npu.patch` | 独立的 NPU 推理算子 |
| `transformers.patch` | 模型配置、Tokenizer 和权重加载 |

若 FSDPTraining 与 FSDPTurbo 使用同一源码仓库，只保留一个实际仓库条目。 生成补丁后，更新 [清单](../manifest.yaml) 中对应组件的 `patch` 路径。
