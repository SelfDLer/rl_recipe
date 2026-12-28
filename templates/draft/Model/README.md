# <模型名称> 强化学习适配

[返回模型索引](../../README.md)

简要说明本模型的适配重点与首选方案。不同后端分别记录组件基线、补丁和环境，避免把一套后端的验证结论直接用于另一套。

## 训练方案

| 方案 | 首项工作 | 清单 |
| --- | --- | --- |
| [<framework> + <training> + <rollout> (base)](framework-training-rollout-base/README.md) | 锁定各组件上游基线，补齐补丁、Dockerfile 与启动入口。 | [组件版本](framework-training-rollout-base/manifest.yaml) |

## 模型共用信息

权重版本、来源、Tokenizer、数据格式及模型专有的转换要求待确认。不同后端的依赖、脚本和验证记录分别放在各方案目录。

以上方案均为适配草稿，尚未发布补丁或验证训练结果。
