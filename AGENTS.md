# 归档工作约定

目标是将已验证的多仓适配恢复到相同的源码状态。只在根目录维护这份 Agent 说明。

## 归档前

1. 先确认目标仓库的可见性和授权范围。本公开仓库用于通用工具、模板和文档。未经明确授权，不向这里推送实际适配、内部地址、模型权重、凭据或日志。
2. 用 `python tools/list.py <model>` 检查已有方案。沿用 `models/<model>/<rollout>-<training>[-<variant>]/`，默认版本不加后缀。每套方案独立保存，不引用其他方案的文件。
3. 查清每个上游仓库的原始基线和来源。基线不明确时先确认，不要把已经适配完成的 HEAD 当成上游基线。
4. 检查 `git status --short`、`git diff` 和 `git diff --cached`。只暂存用户要归档的文件，保留现场的其他改动。不要执行全量暂存、清理或重置。

## 生成与验证

1. 完整示例在 `templates/demo/`。体验示例时复制整个目录。归档自己的模型时，只参考其中的 README、manifest、Dockerfile 和构建忽略文件。不要沿用示例的补丁、锁文件、基线、入口或验证结果。
2. 在 `manifest.yaml` 声明仓库、完整提交 ID、后端和启动入口。已有的启动脚本和配置保留在原仓库中。Dockerfile 固定镜像摘要和依赖版本，构建上下文为该方案恢复后的源码根目录。
3. 用 `python tools/export.py <model>/<recipe> --source <src>` 同时导出所有仓库。确认需要替换旧归档后才使用 `--replace`。不要手工改写补丁或锁文件。
4. 用 `python tools/verify.py <model>/<recipe> --source <src>` 离线重建，再用不带 `--source` 的命令检查远端基线是否可用。明确区分源码验证、构建验证与实际模型验证。
5. 提交前审查补丁、清单、构建文件和说明。仅提交预期文件，确认没有敏感信息、机器专属路径和无关改动。仅在用户授权后推送。

## 维护工具

- 使用 UTF-8、LF、相对路径和 POSIX 命令示例。Git 补丁按原始字节保存，不做换行转换。
- 保持 `workspace/` 不受版本控制。恢复时使用新目录，不覆盖已有开发目录。
- 工具变更后运行 `python -m unittest discover -s tests -v` 和 `git diff --cached --check`。
