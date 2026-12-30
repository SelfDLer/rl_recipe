<!--
PR 标题建议：
- 新增模型方案：feat(model): add <Family>/<Model> (<framework>-<training>-<rollout>-<tag>)
- 更新已有方案：chore(model): update <Family>/<Model>/<recipe>
- 补充实验记录：docs(result): add <exp>/<run_id> for <Family>/<Model>/<recipe>
-->

## 1. 归档范围

- **变更类型**：[ ] 新增模型方案 / [ ] 更新已有方案 / [ ] 补充实验记录 / [ ] 仓库框架维护
- **方案 ID**：`models/<Family>/<Model>/<framework>-<training>-<rollout>-<tag>`
- **补丁与来源模式**：[ ] 0-patch（纯官方上游） / [ ] 0-patch（含 Fork，已填 `upstream`） / [ ] 含本地补丁（共 `N` 份）
- **环境形态与核验**：[ ] `image` / [ ] `container` / [ ] `host`（自装），已通过 `capture-env` 将精简环境摘要写入 `manifest.yaml`（无 `env/` 目录）
- **当前状态**：`draft` / `verified`

## 2. 变更摘要

<!-- 简述 NPU 环境、多仓基线提交、关键依赖差异及实测范围；若含 Fork 或 site-packages 原地改动请显式说明。 -->

-

## 3. 分层验收证据

<!-- 状态仅可填写：通过 / 失败 / 未执行 / 不适用；严禁将未执行的步骤写成“通过”。 -->

| 验收项 | 状态 | 实际命令与关键输出 / 未执行原因 |
| :--- | :--- | :--- |
| 源码恢复（本地 / 远端） | 未执行 | — |
| 环境快照与依赖核验（`capture-env`） | 未执行 | — |
| 最小闭环预检 | 未执行 | — |
| 训练 / 基准验证 | 未执行 | — |

## 4. 自动化自检清单

- [ ] 验收状态与 `status` 已与维护者确认（无人交互任务须以 Draft PR + `status: draft` 提交）
- [ ] 已在实测环境（镜像/容器/宿主机自装）内运行 `python -m tools.recipe capture-env` 将环境摘要写入 `manifest.yaml`（未手抄版本，未提交 `env/` 目录）
- [ ] 已运行 `python -m tools.recipe index` 同步首页模型列表、模型页特性表和方案 README 实验报告
- [ ] 有实测记录时已通过 `report` 导入原始 Reward 与评测 Reward/精度曲线，并核对性能分解与原始日志，说明缺测项及统计口径
- [ ] 已运行 `python -m tools.recipe check --strict-index` 并全部通过
- [ ] 已运行 `python -m unittest discover -s tests -v` 并全部通过
- [ ] 已确认不包含宿主机绝对路径、内网 IP、凭据、模型权重或超限日志（实验附件单文件 ≤ 512 KiB）
- [ ] 本 PR 若为模型归档，未修改 `tools/`、`tests/`、`templates/`、`AGENTS.md` 或 `.github/`
