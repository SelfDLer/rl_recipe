# rl_recipe Agent 操作规范（唯一 SOP）

本仓为 **Ascend NPU 专用** RL 模型归档仓。所有 Agent 提交模型 PR 必须严格按下方状态机执行，确保不同模型、不同会话产出的目录结构、文档章节和验收证据完全一致。

> 详细字段与段落写作提示直接内嵌在 [`templates/_family/_model/`](templates/_family/_model/) 各模板文件中，执行 `init` 后就地填空即可。

## 1. 硬红线（违反任一条即禁止提交）

1. **禁止手建骨架与手改总索引**：新建方案必须用 `tools.recipe init`，新建实验必须用 `tools.recipe new-run`，更新 `models/README.md` 必须用 `tools.recipe index`。
2. **禁止手改补丁或伪造锁文件**：`patches/*.patch` 与 `patches/lock.json` 只能由 `tools.recipe snapshot` 生成；校验失败必须排查源仓库，严禁靠改摘要或改测试消除报错。
3. **模型 PR 禁止越权改框架**：归档或更新模型时，PR 只允许修改 `models/<Family>/<Model>/...` 与自动生成的 `models/README.md`；**禁止修改** `tools/`、`tests/`、`templates/`、`AGENTS.md`、`.github/`、`pyproject.toml`（CI 会拦截）。
4. **禁止编造证据**：未实际运行过的阶段一律填 `未执行`；缺少镜像摘要、commit、实测指标或权限时，必须保持 `status: draft` 并在「已知限制与回退」写明缺口与下一步命令。
5. **严格脱敏**：禁止出现本机绝对路径（`/root/`、`/home/<user>/` 等）、内网 IP、含凭据 URL、Token/密钥、权重或原始日志；所有外部路径用环境变量（如 `${MODEL_PATH}`、`${DATA_PATH}`）。

## 2. 区分两种归档模式

| 模式 | 适用场景 | `manifest.yaml` 与 `patches/` 要求 |
| :--- | :--- | :--- |
| **0-patch（纯上游）** | 所有 NPU 适配已合入上游仓库，仅归档固定 `commit`、NPU 环境、镜像、脚本与结果 | 所有 `repos.<name>.patch` 填 `null`；`patches/` 与 `lock.json` 均为**可选**（推荐 `init --no-patches`） |
| **带补丁归档** | 存在尚未合入上游的本地改动 | 必须由 `snapshot` 生成 `patches/<repo>.patch` 与 `patches/lock.json`，并在 `patches/README.md` 逐一登记触发条件、改动原因与回退方式 |

## 3. 模型归档标准状态机（所有模型统一流程）

先执行 `git status --short --branch` 确认工作区干净，再按序执行：

### Step 1：初始化方案目录
- 新方案执行：
  ```bash
  # 0-patch 方案（全部已合入上游）
  python -m tools.recipe init <Family>/<Model>/<framework>-<training>-<rollout>-<tag> --no-patches
  # 带补丁方案
  python -m tools.recipe init <Family>/<Model>/<framework>-<training>-<rollout>-<tag>
  ```
- 仅改超参、卡数或并行策略且源码/镜像不变时，复用已有方案并在 `scripts/` 或 `entrypoints` 扩展，不新建目录。

### Step 2：锁定基线与源码快照
- 在 `models/<recipe>/manifest.yaml` 中：
  - 填写 Ascend NPU 运行环境 `env`（`image`、`npu`、`cann`、`driver`、`torch`、`torch_npu`）。
  - 仅保留实际使用的 `repos`，填写不含凭据的 `url` 与完整的 40 位小写上游 `commit`。
  - 填写 `entrypoints`（`repo` 填 `repos` 中的键，或填 `"."` 表示执行本方案 `scripts/` 下脚本）。
- **0-patch 方案**：保持所有 `patch: null`；如希望额外锁定各仓 `write-tree`，可运行 `snapshot --src <src>`（加 `--prune-empty-patches` 可保持无 `patches/` 目录）。
- **带补丁方案**：核对各源仓仅暂存本次适配改动后，执行：
  ```bash
  python -m tools.recipe snapshot <recipe> --src <src_parent_dir>
  ```
  随后在 `patches/README.md` 补齐每份 `.patch` 的触发条件、改动文件与原因、回退方式（不允许留空或写 `—`）。

### Step 3：补齐容器、脱敏脚本与文档
- 补全 `Dockerfile`（`status: verified` 时必须固定带 `@sha256:` 的基础镜像）与 `scripts/train.sh`（固化脱敏后的 `HCCL_*` / `ASCEND_*` 环境变量与启动参数）。
- 严格保留模板规定的二级标题与顺序（CI 强校验，**禁止增删或改名**）：
  - `models/<Family>/<Model>/README.md`：`## 方案列表` → `## 模型共用约定` → `## 已知问题与迁移提示`
  - `models/<recipe>/README.md`：`## 环境与运行条件` → `## 源码与补丁说明` → `## 复现步骤` → `## 验证结论` → `## 已知限制与回退`
- 有实测实验时运行：
  ```bash
  python -m tools.recipe new-run <recipe> <experiment_name> --protocol custom
  ```
  如需按仓库统一 GSM8K / GRPO / MXFP8 基准验收，加 `--protocol rl-v1 --profile <base|mxfp8-ffn|mxfp8-linear> --phase <precheck|standard>` 并对照 [`templates/protocols/rl-v1.yaml`](templates/protocols/rl-v1.yaml) 填写。

### Step 4：独立目录恢复复核
- 在全新目录执行恢复校验（离线可加 `--local-src <src_parent_dir>`）：
  ```bash
  python -m tools.recipe restore <recipe> --out workspace/<recipe>
  ```
- 仅本地源恢复成功时，必须在验证结论中注明“本地恢复通过，远端未验证”。

### Step 5：确定 `status` 与刷新索引
- 仅当 **源码恢复通过、镜像摘要与 NPU 环境齐备、入口与文档无占位符、且完成目标验证** 后，才允许将 `status` 改为 `verified` 并在 `features` 中登记已验证能力；否则保持 `status: draft`、`features: []`。
- 运行：
  ```bash
  python -m tools.recipe index
  ```

### Step 6：全量机审与提 PR
- 提 PR 前必须本地全部通过：
  ```bash
  python -m tools.recipe check --strict-index
  python -m unittest discover -s tests -v
  ```
- 按 [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) 填写 PR 描述，只暂存本次任务明确涉及的文件。

## 4. 最终交付汇报要求

向用户或 PR 汇报时，每项验收结果只能使用 **通过 / 失败 / 未执行 / 不适用**：

| 项目 | 必须交代的内容 |
| :--- | :--- |
| 归档范围 | 方案 ID、操作类型（新增 / 更新 / 补充结果）、补丁模式（0-patch 或补丁数）、`status` |
| 源码与环境 | 各仓基线 `commit`、NPU 环境与镜像摘要状态 |
| 分层验收 | 源码恢复、镜像构建、最小预检、标准验证各自的命令与结果；失败或未执行说明原因 |
| 机审结果 | `recipe check --strict-index` 与 `unittest` 结果 |
