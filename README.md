# rl_recipe

面向 **Ascend NPU** 的强化学习（RL）模型适配归档仓，供工程师与 Coding Agent 共用。文档采用**三层下钻结构**：

- **本页（首页）** → 查看已支持的具体模型，点击直达对应模型页
- **模型页**（`models/<Family>/<Model>/README.md`）→ 按特性逐行查看支持的后端方案，点击直达性能与精度页（系列目录不建 README）
- **方案页**（`models/<Family>/<Model>/<recipe>/README.md`）→ 展示实验效果、原始/评测 Reward 双 SVG 曲线与性能拆解（环境与源码以 `manifest.yaml` + `patches/` 为准，脚本与超参以 `scripts/` 为准）

## 支持的模型

<!-- 本区块由 `python -m tools.recipe index` 自动生成，禁止手工修改。 -->
<!-- AUTO-MODELS:START -->
**当前共 1 个模型、1 套方案（已验证 0 套，草稿 1 套）。**

| 模型 | 已支持框架与后端 | 已验证特性 | 方案状态（已验证 / 总数） |
| --- | --- | --- | --- |
| [Qwen4-35B-A3B](models/Qwen/Qwen4-35B-A3B/README.md) | `verl` / `fsdpturbo` / `vllm` | — | 0 / 1 |
<!-- AUTO-MODELS:END -->

## 导航与规范

| 目标 | 入口 |
| :--- | :--- |
| 让 Agent 按统一 SOP 提交模型 PR | [`AGENTS.md`](AGENTS.md) |
| 查看 1:1 模板结构与实验报告字段说明 | [`templates/README.md`](templates/README.md) |
| 可选：统一 BF16 / MXFP8 验收协议 | [`templates/protocols/rl-v1.yaml`](templates/protocols/rl-v1.yaml) |

## 恢复与使用方案

依赖 Python 3.10+、Git 和 PyYAML（可 `pip install -e .` 安装 `rl-recipe`，或直接运行 `python -m tools.recipe`）：

```bash
# 1. 按 manifest.yaml（与可选 patches/lock.json）在全新目录恢复并校验多仓源码
recipe=Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base
python -m tools.recipe restore "$recipe" --out "workspace/$recipe"

# 2. 对照 models/$recipe/manifest.yaml 核对 NPU / CANN / 驱动 / PyTorch / Ascend 生态依赖
#    并阅读 models/$recipe/scripts/train.sh 顶部前置条件（扩展编译、数据转换、单/多机调度）

# 3. 传入外部路径环境变量后启动训练
export ASCEND_ENV=/path/to/ascend-toolkit/set_env.sh
export MODEL_PATH=/path/to/model
export DATA_PATH=/path/to/data
bash "models/$recipe/scripts/train.sh"
```

## 新增模型归档

```bash
# 1. 初始化方案（0-patch 纯上游或 Fork 加 --no-patches）
python -m tools.recipe init Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base --no-patches

# 2. 在实测 NPU 环境（image / container / host）采集精简环境摘要写入 manifest.yaml
python -m tools.recipe capture-env Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base --mode host

# 3. 若有本地未合入改动，逐仓导出二进制补丁并生成 patches/lock.json
python -m tools.recipe snapshot Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base --src /path/to/src

# 4. 登记实验并导入原始 Reward、评测 Reward 与阶段耗时（自动生成轻量 SVG 图表）
python -m tools.recipe new-run Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base geo3k-grpo --cards 8
# python -m tools.recipe report <recipe> <exp> <run_id> < sanitized_metrics.csv

# 5. 刷新首页模型表、模型页特性表与实验报告，并执行全量校验
python -m tools.recipe index
python -m tools.recipe check --strict-index
python -m unittest discover -s tests -v
```

完整提交流程与提 PR 前的人工验收确认门禁见 [`AGENTS.md`](AGENTS.md)。

## 公开边界

公开仓仅存放可公开的适配归档、脱敏脚本、公开基线提交与脱敏数值摘要（单文件上限 512 KiB，不要求 `Dockerfile`，不归档 `env/`、`results/` 或逐步 CSV）。禁止提交模型权重、数据集、原始训练日志、私钥凭据、内网 IP 或宿主机绝对路径。
