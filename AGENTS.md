# rl_recipe Agent 操作规范（唯一 SOP）

本仓为 **Ascend NPU 专用** RL 模型归档仓（**不要求 `Dockerfile`**）。所有 Agent 提交模型 PR 必须严格按下方状态机执行，确保不同模型、不同会话产出的目录结构、环境快照、文档表格与验收证据完全一致。

> 字段与段落写作提示直接内嵌在 [`templates/_family/_model/`](templates/_family/_model/) 各模板文件中，执行 `init` 后就地填空即可。

## 1. 硬红线（违反任一条即禁止提交）

1. **禁止手建骨架与手改自动索引**：新建方案必须用 `tools.recipe init`，新建实验必须用 `tools.recipe new-run`，更新 `models/README.md`、模型页 `AUTO-RECIPES` 表格必须用 `tools.recipe index`，方案页 `AUTO-RUNS` 的实测内容由 `tools.recipe report` 生成。
2. **禁止凭记忆手抄环境版本**：必须在实测 NPU 环境（镜像、离线容器或宿主机/Conda/venv 自装均可）内运行 `tools.recipe capture-env` 生成 `env/snapshot.json` 与 `env/pip-freeze.txt`。`check` 会自动核对所有 `editable` 仓是否在 `manifest.yaml` 登记、是否 `dirty`、以及 `site-packages` 是否被原地魔改（PEP 376 `RECORD` 哈希）。
3. **禁止手改补丁或伪造锁文件**：`patches/*.patch` 与 `patches/lock.json` 只能由 `tools.recipe snapshot` 生成；禁止靠改摘要或改测试消除报错。
4. **模型 PR 禁止越权改框架**：模型归档 PR 只允许修改 `models/<Family>/<Model>/...` 与自动生成的 `models/README.md`；**禁止修改** `tools/`、`tests/`、`templates/`、`AGENTS.md`、`.github/`、`pyproject.toml`（CI 会拦截）。
5. **禁止编造证据与泄露信息**：未实际运行过的阶段一律填 `未执行`；缺少环境快照、镜像 ID/摘要或验证证据时，必须保持 `status: draft`。严禁出现本机绝对路径（`/root/`、`/home/<user>/` 等）、内网 IP、含凭据 URL、Token/密钥、权重或超过 512 KiB 的大文件。

## 2. 区分归档来源模式

| 模式 | 适用场景 | 要求 |
| :--- | :--- | :--- |
| **0-patch（纯上游）** | 改动已全部合入官方上游主干 | 所有 `patch: null` 且 `upstream: null`；`patches/` 与 `lock.json` 可省略（推荐 `init --no-patches`） |
| **0-patch（含 Fork）** | 直接指向个人/团队开发 Fork 仓 | 必须在对应 `repos.<name>.upstream` 填官方上游 URL，总索引将标注 `0（含 Fork）` 并在 README 说明风险 |
| **带补丁归档** | 基于官方上游存在未合入本地改动 | 必须由 `snapshot` 生成 `patches/<repo>.patch` 与 `patches/lock.json`，并在 `patches/README.md` 逐一填原因与回退方式 |

## 3. 模型归档标准状态机（所有模型统一流程）

先执行 `git status --short --branch` 确认工作区干净，再按序执行：

### Step 1：初始化方案目录
```bash
# 0-patch 方案（全部已合入上游或直接锁定 Fork commit）
python -m tools.recipe init <Family>/<Model>/<framework>-<training>-<rollout>-<tag> --no-patches
# 带补丁方案
python -m tools.recipe init <Family>/<Model>/<framework>-<training>-<rollout>-<tag>
```
仅改超参、卡数或并行配置且源码/环境不变时，复用已有方案并在 `scripts/` 或 `entrypoints` 扩展，不新建目录。

### Step 2：锁定多仓基线与源码快照
- 在 `models/<recipe>/manifest.yaml` 中仅保留实际使用的 `repos`，填写不含凭据的 `url` 与 40 位小写 `commit`；若 `url` 为非官方组织 Fork，必须填写 `upstream`。
- 填写 `entrypoints`（`repo` 填 `repos` 中的键，或填 `"."` 表示在当前方案目录下执行 `scripts/train.sh`）。
- **带补丁方案**（或希望额外锁定 `write-tree` 时）执行：
  ```bash
  python -m tools.recipe snapshot <recipe> --src <src_parent_dir>
  ```
  并在 `patches/README.md` 补齐每份 `.patch` 的触发条件、改动原因与回退方式（不允许留空或写 `—`）。

### Step 3：在实测 NPU 环境采集环境快照（镜像 / 容器 / 宿主机自装通用）
在**实际跑通训练的环境**执行 `capture-env`，按实际形态指定 `--mode`（`image` / `container` / `host`）：
- 若希望过滤掉底座固有差异（例如基础镜像自带的 `triton-ascend` 文件覆写或内置 CANN wheel），可先在干净底座环境用零依赖探针拍一份基准快照：`python -m tools.env_probe --out /tmp/base-env`，再通过 `--base-snapshot /tmp/base-env/snapshot.json` 传入（会自动识别同目录 `pip-freeze.txt`，同时支持原生 `pip freeze` 与 `pip list --format=json`）。
```bash
# 镜像 / 离线容器示例
python -m tools.recipe capture-env <recipe> \
  --mode container --image "<image_name_or_digest>" --image-id "sha256:<64位本地镜像ID>" \
  [--base-snapshot /tmp/base-env/snapshot.json] [--container <running_container_id>]

# 宿主机 / Conda / venv 自装环境示例（无需镜像字段）
python -m tools.recipe capture-env <recipe> --mode host [--base-snapshot /tmp/base-env/snapshot.json]
```
检查生成的 `env/snapshot.json`：
- 若 `editable_packages` 出现未在 `manifest.yaml` 登记的源码仓，必须补齐到 `repos`；
- 若 `editable_packages` 有 `dirty: true`，必须提交或导出 `.patch`，不可宣称 0-patch；
- 若传入了 `--base-snapshot`，`check` 只拦截**新增的** `new_site_modifications`，底座固有的 `inherited_site_modifications` 不会误杀 `verified`；未传 `--base-snapshot` 且存在 `modified_site_packages` 时，`draft` 必须在 `README.md` 的「已知限制与回退」说明。

### Step 4：补齐脱敏脚本、文档与实验记录
- 完善 `scripts/train.sh`（保持模板按脚本相对路径推导 `REPO_ROOT` 的写法，所有外部路径通过环境变量传入，固化 `HCCL_*`/`ASCEND_*` 环境变量与真实训练参数）。
- 严格遵守文档骨架（CI 强校验，**禁止删改标题或把验证表改为散文**）：
  - `models/<Family>/<Model>/README.md`：保留 `## 方案列表`（含 `<!-- AUTO-RECIPES:START/END -->`）、`## 模型共用约定`、`## 已知问题与迁移提示`。
  - `models/<recipe>/README.md`：一级标题以 `# <MODEL> · ` 开头；保留 5 个二级标题 `## 环境与运行条件` → `## 源码与补丁说明` → `## 复现步骤` → `## 验证结论`（**必须保留 4 列表格，状态列仅填 `通过 / 失败 / 未执行 / 不适用`**）→ `## 已知限制与回退`。
- 有实测记录时运行：
  ```bash
  # 日常实验直接登记在 README，可加 --cards 指定实测总卡数
  python -m tools.recipe new-run <recipe> <experiment_name> --protocol custom
  # 仅在执行统一基准时创建 rl-v1 验收记录
  python -m tools.recipe new-run <recipe> <experiment_name> --protocol rl-v1 --profile base --phase standard
  ```

1. 把训练参数、启动命令及默认值写清楚，统一维护在 `scripts/train.sh`。日常实验只在 README 登记并链接脚本，按运行编号注明实际覆盖项和对应提交，不另写训练配置，不创建 `results/`、单次报告页或独立指标文件。按[字段说明](templates/README.md#实验报告)从原始日志提取脱敏数值，禁止提交日志、样本或凭据。
2. 通过管道将脱敏数值直接传给 `python -m tools.recipe report <recipe> <experiment_name> <run_id>`，不落盘、不在 YAML 嵌入逐步数据。输入每步一行，保留训练前验证和真实评测步。按任务选 `val_acc_at_1` 或 `exact_match`，禁止用训练奖励替代精度、填零或外推末步。记录整步、生成、奖励、旧策略、参考策略、优势估计、Actor/Critic 更新、权重同步和评测等实际可得耗时，以及 token 数、吞吐、显存。没有采集的值留空。
3. 在方案 README 的验证表之后、`AUTO-RUNS:START` 之前按实验名和运行编号手写目的、对照、数据集、完成/计划步数、计时及 token 口径、异常与复现结论。解释缺测或提前停止。运行 `index` 后逐项核对曲线、末次评测步、阶段样本数和瓶颈，勿直接编辑生成区。`rl-v1` 的逐种子验收仍填写 YAML 的 `observations`。

### Step 5：独立目录恢复复核与刷新索引
```bash
python -m tools.recipe restore <recipe> --out workspace/<recipe>
python -m tools.recipe index
```
仅当 **源码恢复通过、`env/snapshot.json` 齐备且无新增未归档的 `site-packages` 原地修改、对应 `env.mode` 所需环境信息完整（`image` 需摘要、`container` 需镜像 ID 或摘要、`host` 需完整 CANN/驱动/PyTorch 版本）、文档无占位符、且完成目标验证** 后，才允许设 `status: verified` 并登记 `features`；否则保持 `status: draft`、`features: []`。

### Step 6：全量机审与提 PR
```bash
python -m tools.recipe check --strict-index
python -m unittest discover -s tests -v
```
全绿后按 [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) 填写 PR 描述，只暂存本次明确涉及的文件。

## 4. 最终交付汇报要求

验收状态只能使用 **通过 / 失败 / 未执行 / 不适用**：

| 项目 | 必须交代的内容 |
| :--- | :--- |
| 归档范围 | 方案 ID、变更类型、补丁与来源模式（0-patch 纯上游 / 含 Fork / 补丁数）、`status` |
| 环境快照 | `env/snapshot.json` 采集结果（editable 仓数、本地 wheel 数、site-packages 原地改动数、是否生成 `env-diff.json`） |
| 分层验收 | 源码恢复、环境快照核验、最小预检、训练验证各自的命令与结果；未执行说明原因 |
| 机审结果 | `recipe check --strict-index` 与 `unittest` 结果 |
