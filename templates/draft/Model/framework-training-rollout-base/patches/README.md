# <Model-Name> · 组件补丁

按实际修改的 Git 仓库归档。下表列出候选文件名，目前没有已发布的补丁。

| 补丁文件 | 对应改动 |
| --- | --- |
| `<framework>.patch` | 训练编排、奖励接口和权重同步 |
| `<training>.patch` | 模型实现、并行策略与参数更新 |
| `<rollout>.patch` | 模型加载、采样和权重更新 |
| `transformers.patch` | 模型配置、Tokenizer 和权重加载 |

移除未使用的预留项。生成补丁后，更新 [清单](../manifest.yaml) 中对应组件的 `patch` 路径，并在归档验收时记录 `lock.json`。
