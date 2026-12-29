<!--
PR 标题建议：
- 新增模型方案：feat(model): add <Family>/<Model> (<framework>-<training>-<rollout>-<tag>)
- 更新已有方案：chore(model): update <Family>/<Model>/<recipe>
- 补充实验记录：docs(result): add <exp>/<run_id> for <Family>/<Model>/<recipe>
-->

## 1. 归档范围

- **变更类型**：[ ] 新增模型方案 / [ ] 更新已有方案 / [ ] 补充实验记录 / [ ] 仓库框架维护
- **方案 ID**：`models/<Family>/<Model>/<framework>-<training>-<rollout>-<tag>`
- **补丁模式**：[ ] 0-patch（改动已全部合入上游） / [ ] 含本地补丁（共 `N` 份）
- **当前状态**：`draft` / `verified`

## 2. 变更摘要

<!-- 简述涉及的 NPU 环境、上游基线提交及核心改动原因；0-patch 方案说明已合入对应的上游提交。 -->

-

## 3. 分层验收证据

<!-- 状态仅可填写：通过 / 失败 / 未执行 / 不适用；严禁将未执行的步骤写成“通过”。 -->

| 验收项 | 状态 | 实际命令与关键输出 / 未执行原因 |
| :--- | :--- | :--- |
| 源码恢复（本地 / 远端） | 未执行 | — |
| 镜像构建 / 环境导入 | 未执行 | — |
| 最小闭环预检 | 未执行 | — |
| 标准训练验证 | 未执行 | — |

## 4. 自动化自检清单

- [ ] 已运行 `python -m tools.recipe index`（未手工编辑 `models/README.md`）
- [ ] 已运行 `python -m tools.recipe check --strict-index` 并全部通过
- [ ] 已运行 `python -m unittest discover -s tests -v` 并全部通过
- [ ] 已确认不包含宿主机绝对路径、内网 IP、凭据、模型权重或未脱敏日志
- [ ] 本 PR 若为模型归档，未修改 `tools/`、`tests/`、`templates/`、`AGENTS.md` 或 `.github/`
