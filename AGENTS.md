# rl_recipe Agent 操作规范（唯一 SOP）

本仓为 **Ascend NPU 专用** RL 模型归档仓（**不要求 `Dockerfile`**）。所有 Agent 提交模型 PR 必须严格按下方状态机执行，确保不同模型、不同会话产出的目录结构、环境快照、文档表格与验收证据完全一致。

方案目录遵守**三层职责分离**（禁止重复抄写）：
- **`manifest.yaml` + `patches/`** → 生产环境摘要与源码恢复（唯一事实源）
- **`scripts/`** → 实验启动脚本、环境变量、超参与运行前置条件（唯一事实源）
- **方案 `README.md`** → 聚焦展示**实验效果、验收状态、异常与结论边界**（不重复抄写环境依赖表或通用复现步骤）

> 字段与段落写作提示直接内嵌在 [`templates/_family/_model/`](templates/_family/_model/) 各模板文件中，执行 `init` 后就地填空即可。

## 1. 硬红线（违反任一条即禁止提交）

1. **禁止手建骨架与手改自动索引/图表**：新建方案必须用 `tools.recipe init`，新建实验必须用 `tools.recipe new-run`，更新根 `README.md` 的 `AUTO-MODELS` 模型表与模型页 `AUTO-RECIPES` 特性表必须用 `tools.recipe index`（禁止创建 `models/README.md` 或 `models/<Family>/README.md`），方案页 `AUTO-RUNS` 与 `assets/*.svg` 曲线图只能由 `tools.recipe report` 生成（禁止手工编辑或向 `assets/` 放入非 `report` 生成的图片）。
2. **禁止凭记忆手抄环境版本，也不归档臃肿 `env/` 目录**：必须在实测 NPU 环境（镜像、离线容器或宿主机/Conda/venv 自装均可）内运行 `tools.recipe capture-env`，实时执行 PEP 610（未登记或 `dirty` 的 `editable` 仓直接报错）与 PEP 376 `RECORD` 校验，并只把精简后的环境摘要直接写入 `manifest.yaml`（仓库内禁止提交 `models/<recipe>/env/` 目录）。
3. **禁止手改补丁或伪造锁文件**：`patches/*.patch` 与 `patches/lock.json` 只能由 `tools.recipe snapshot` 生成；禁止靠改摘要或改测试消除报错。
4. **模型 PR 禁止越权改框架**：模型归档 PR 只允许修改 `models/<Family>/<Model>/...` 与由 `index` 自动更新的根 `README.md`（`AUTO-MODELS` 区块）；**禁止修改** `tools/`、`tests/`、`templates/`、`AGENTS.md`、`.github/`、`pyproject.toml`（CI 会拦截）。
5. **禁止编造证据与泄露信息**：未实际运行过的阶段一律填 `未执行`；缺少环境快照、镜像 ID/摘要或验证证据时，必须保持 `status: draft`。严禁出现本机绝对路径（`/root/`、`/home/<user>/` 等）、内网 IP、含凭据 URL、Token/密钥、权重或超过 512 KiB 的大文件。
6. **提 PR 前必须主动请维护者确认验收状态（Human Sign-off Gate）**：所有机审通过后，在执行 `git push` 或 `gh pr create` 之前**必须停下**，向维护者出示验收确认单并获得明确同意后才能提交正式 PR；禁止 Agent 自行拍板 `status: verified` 或将存在缺口的运行标为「通过」。无人交互的后台任务仅允许在 `status: draft` 下创建 **Draft PR**（`gh pr create --draft`）。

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

### Step 3：在实测 NPU 环境采集并核验环境（直接回写 `manifest.yaml`）
在**实际跑通训练的环境**执行 `capture-env`，按实际形态指定 `--mode`（`image` / `container` / `host`）：
- `capture-env` 会实时校验所有 `editable` 源码仓（含 `triton-ascend`、`vllm-ascend`、`fsdpturbo`、`mindspeed-*` 等 Ascend 仓）是否已在 `manifest.yaml` 登记且干净，并把核心环境字段（`mode`、`image`/`image_id`、`os`、`npu`、`cann`、`driver`、`python`、`torch`、`torch_npu`、关键 RL 与 Ascend 生态 `packages` 和 `site_modifications` 摘要）直接写入 `manifest.yaml`，**不在方案目录下生成 `env/` 文件**（如需本地留底排查，可加 `--dump-dir /tmp/env-debug` 导出到仓库外）。
- 若需过滤底座固有差异（例如基础镜像自带的 `triton-ascend` 文件覆写或内置 CANN wheel），先在干净底座环境跑零依赖探针 `python -m tools.env_probe --out /tmp/base-env`，再传 `--base-snapshot /tmp/base-env/snapshot.json`（自动识别同目录 `pip-freeze.txt`，同时兼容原生 `pip freeze` 与 `pip list --format=json`）。
```bash
# 镜像 / 离线容器示例
python -m tools.recipe capture-env <recipe> \
  --mode container --image "<image_name_or_digest>" --image-id "sha256:<64位本地镜像ID>" \
  [--base-snapshot /tmp/base-env/snapshot.json]

# 宿主机 / Conda / venv 自装环境示例（无需镜像字段）
python -m tools.recipe capture-env <recipe> --mode host [--base-snapshot /tmp/base-env/snapshot.json]
```
核对写入 `manifest.yaml` 的 `env`：
- 若 `env.site_modifications` 非空，`verified` 会被拦截，`draft` 必须在方案 `README.md` 的「异常与结论边界」写明涉及包与原因。

### Step 4：补齐脱敏脚本、实验效果 README 与实测报告
- 完善 `scripts/train.sh`（作为启动命令、环境变量、超参与运行前置条件的唯一事实源）：保持模板按脚本相对路径推导 `REPO_ROOT` 的写法，所有外部路径通过环境变量传入，在顶部注释写明 C++/Ascend C 编译扩展、数据/权重转换及单机/多机 Ray 前置条件，固化 `HCCL_*`/`ASCEND_*` 环境变量与真实训练参数。
- 严格遵守文档骨架（CI 强校验，**禁止删改标题或把表格改为散文**）：
  - `models/<Family>/`：仅作目录归类，**禁止创建系列级 `README.md`**。
  - `models/<Family>/<Model>/README.md`：保留 `## 支持的特性与后端`（含 `<!-- AUTO-RECIPES:START/END -->`，一个特性一行，未实现自动留 `—`）、`## 模型共用约定`、`## 已知问题与迁移提示`。
  - `models/<recipe>/README.md`：聚焦展示实验效果（不再重复抄写 CANN/驱动/依赖表或通用复现步骤）；一级标题以 `# <MODEL> · ` 开头，顶部链接 `[模型页](../README.md) · [环境与源码清单](manifest.yaml) · [训练脚本](scripts/train.sh)`；严格保留 3 个二级标题：
    1. `## 实验概览`（**必须保留两列表格及 7 个必选行**：`任务与协议`、`硬件与并行`、`训练进度`、`精度结果`、`性能与显存`、`对照基线`、`验收状态`；`验收状态` 行必须包含 `源码恢复 / 环境核验 / 预检 / 训练验证` 四阶段，各阶段状态仅填 `通过 / 失败 / 未执行 / 不适用`）
    2. `## 精度与性能`（在 `AUTO-RUNS:START` 之前简述精度与性能口径，下方由 `report` 自动生成曲线与分阶段性能表）
    3. `## 异常与结论边界`（写训练异常观察、复现特例前提、Fork 风险、`draft` 的 `site_modifications` 说明与未解决缺口）
- 有实测记录时运行：
  ```bash
  # 日常实验直接登记在 README，可加 --cards 指定实测总卡数
  python -m tools.recipe new-run <recipe> <experiment_name> --protocol custom
  # 仅在执行统一基准时创建 rl-v1 验收记录
  python -m tools.recipe new-run <recipe> <experiment_name> --protocol rl-v1 --profile base --phase standard
  ```

1. 把训练参数、启动命令及默认值写清楚，统一维护在 `scripts/train.sh`。日常实验只在 README 登记并链接脚本，按运行编号注明实际覆盖项和对应提交，不另写训练配置，不创建 `results/`、单次报告页或独立指标文件。按[字段说明](templates/README.md#实验报告)从原始日志提取脱敏数值，禁止提交日志、样本或凭据。
2. 通过管道将脱敏数值直接传给 `python -m tools.recipe report <recipe> <experiment_name> <run_id>`，不落盘逐步 CSV、不在 YAML 嵌入逐步数据。输入每步一行，保留训练前验证和真实评测步。**精度部分应同时导入训练原始 reward（`train_reward`）与评测指标（`val_reward` / `val_acc_at_1` / `exact_match` 三选一，严格互斥避免重图）**，由工具分别在 `assets/` 生成两张轻量 `.svg` 曲线图；禁止用训练原始 reward 替代评测指标、填零或外推末步。记录整步、生成、奖励、旧策略、参考策略、优势估计、Actor/Critic 更新、权重同步和评测等实际可得耗时，以及 token 数、吞吐、显存。没有采集的值留空。
3. 在方案 README 的「精度与性能」`AUTO-RUNS:START` 之前写明原始 reward 字段、评测指标与性能统计口径及多次运行差异，在「异常与结论边界」记录异常、缺测、提前停止与特例前提。运行 `index` 后逐项核对原始/评测曲线、末次评测步、阶段样本数和瓶颈，勿直接编辑生成区或 `assets/*.svg`。`rl-v1` 的逐种子验收仍填写 YAML 的 `observations`。

### Step 5：独立目录恢复复核与刷新索引
```bash
python -m tools.recipe restore <recipe> --out workspace/<recipe>
python -m tools.recipe index
```
仅当 **源码恢复通过、`manifest.yaml` 中对应 `env.mode` 所需环境字段完整（`image` 需摘要、`container` 需镜像 ID 或摘要、`host` 需 `os`，且均需完整 CANN/驱动/Python/PyTorch 版本）、`env.site_modifications` 为空、文档无占位符、验收状态中 `源码恢复 / 环境核验 / 训练验证` 均为「通过」且无「失败」项，并经维护者确认** 后，才允许设 `status: verified`；否则保持 `status: draft`（`features` 可填所属特性如 `[base]`/`[lora]`/`[mxfp8]` 以归入模型页对应行，或留 `[]` 由 `tag` 自动推断；首页 `README.md` 的「已验证特性」仅汇总 `status: verified` 方案）。

### Step 6：全量机审
```bash
python -m tools.recipe check --strict-index
python -m unittest discover -s tests -v
```

### Step 7：人工确认验收状态并提 PR（强制门禁）
机审全绿后，在执行 `git push` / `gh pr create` **之前必须暂停**，向维护者发送简明确认单：
1. **方案范围与来源**：方案 ID、补丁与来源模式（0-patch 纯上游 / 含 Fork / 补丁数）
2. **拟定状态**：拟定的 `status`（`draft` / `verified`）与 `features`
3. **分层验收状态与核心指标**：`源码恢复 / 环境核验 / 预检 / 训练验证` 各自状态、关键精度与吞吐指标
4. **异常与结论边界**：训练异常、提前停止、底座 `site_modifications`、特例前置条件等缺口

按会话形态执行提交：
- **交互式会话**：**必须等维护者明确回复确认后**，才可执行 `git push` 与 `gh pr create`；若维护者要求调整 `status` 或验收状态，先按要求修改并重跑 `index` 与 `check --strict-index` 再提 PR。
- **无人交互的后台任务**：禁止直接提正式 PR 或设 `status: verified`；只允许保持 `status: draft`、`features: []`，以 **Draft PR**（`gh pr create --draft`）提交，待维护者 Review 确认后再转为 Ready 并合入。

提 PR 时按 [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) 填写描述，只暂存本次明确涉及的文件。

## 4. 最终交付汇报要求

验收状态只能使用 **通过 / 失败 / 未执行 / 不适用**：

| 项目 | 必须交代的内容 |
| :--- | :--- |
| 归档范围 | 方案 ID、变更类型、补丁与来源模式（0-patch 纯上游 / 含 Fork / 补丁数）、`status` |
| 环境核验 | `capture-env` 执行结果（`env.mode`、editable 仓核验结果、`env.site_modifications` 状态） |
| 分层验收 | 源码恢复、环境核验、预检、训练验证各自的命令与结果；未执行说明原因 |
| 人工确认 | 维护者对验收状态与 `status` 的确认结果（或注明无人交互 Draft PR） |
| 机审结果 | `recipe check --strict-index` 与 `unittest` 结果 |
