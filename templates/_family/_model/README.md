# <MODEL>

[返回模型总索引](../../README.md)

<!-- 一句话说明该模型在 Ascend NPU 上 RL 适配的核心关注点（架构特点、权重映射或 MoE 路由差异）。 -->

## 方案列表

<!-- AUTO-RECIPES:START -->
| 方案 | Tag | 状态 | 补丁与来源 | 清单 |
| --- | --- | --- | --- | --- |
| [<FRAMEWORK>-<TRAINING>-<ROLLOUT>-<TAG>](<FRAMEWORK>-<TRAINING>-<ROLLOUT>-<TAG>/README.md) | `<TAG>` | 草稿 | 0（纯上游） | [manifest.yaml](<FRAMEWORK>-<TRAINING>-<ROLLOUT>-<TAG>/manifest.yaml) |
<!-- AUTO-RECIPES:END -->

## 模型共用约定

<!-- 记录跨方案共用的模型事实；未知项保持“待确认”，不要编造。 -->

| 检查项 | 约定内容 | 核对方式 / 备注 |
| --- | --- | --- |
| 权重与来源 | 待确认（仓库/revision/格式） | — |
| Tokenizer 与模板 | 待确认（revision、特殊 token、思考模式） | — |
| 架构要点 | 待确认（注意力、位置编码、MoE 专家与路由、MTP 等） | — |
| 权重转换与同步 | 待确认（HF ↔ 训练端 ↔ 推理端映射要求） | — |

## 已知问题与迁移提示

<!-- 只记录跨方案共用的真实踩坑、已确认的规避方式和迁移注意事项；单次运行的临时现象放在对应方案 README 的「异常与结论边界」中。 -->

- **可复用经验**：待补充。
- **已知问题**：待补充。
