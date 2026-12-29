# rl_recipe

面向 **Ascend NPU** 的强化学习（RL）模型适配归档仓，供工程师与 Coding Agent 共用。每套方案以独立目录记录 **多仓上游基线 `commit`、可选补丁、NPU 运行环境、容器构建、脱敏启动脚本与实测证据**，既支持尚未合入上游的带补丁归档，也原生支持全部合入上游后的 **0-patch 纯基线归档**。

| 目标 | 入口 |
| :--- | :--- |
| 查看已归档模型与特性矩阵 | [`models/README.md`](models/README.md)（由脚本自动生成） |
| 查看目录结构与模板样例 | [`templates/README.md`](templates/README.md) |
| 让 Agent 按统一流程提交模型 PR | [`AGENTS.md`](AGENTS.md) |
| 可选：统一 BF16 / MXFP8 验收协议 | [`templates/protocols/rl-v1.yaml`](templates/protocols/rl-v1.yaml) |

## 目录结构

```text
rl_recipe/
├── models/          # 真实归档的模型方案（<Family>/<Model>/<framework>-<training>-<rollout>-<tag>/）
├── templates/       # 与 models/ 1:1 对应的模板目录树及可选协议
├── tools/recipe.py  # 统一 CLI：init / snapshot / restore / new-run / index / check
├── tests/           # 离线闭环测试（临时 Git 仓）与全仓合规测试
└── .github/         # CI 门禁与统一 PR 模板
```

## 常用命令

依赖 Python 3.10+、Git 和 PyYAML（可通过 `pip install -e .` 安装 `rl-recipe` 命令，或直接运行 `python -m tools.recipe`）：

```bash
# 1. 初始化新方案（0-patch 纯上游方案加 --no-patches）
python -m tools.recipe init Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base --no-patches

# 2. 若有本地未合入改动，逐仓导出二进制补丁并生成 patches/lock.json
python -m tools.recipe snapshot Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base --src /path/to/src

# 3. 在全新目录按 manifest.yaml（与可选 lock.json）恢复并校验源码
python -m tools.recipe restore Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base --out workspace/Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base

# 4. 记录一次实测实验（默认轻量 custom，跑标准基准加 --protocol rl-v1）
python -m tools.recipe new-run Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base gsm8k-bf16 --protocol custom

# 5. 刷新总索引并执行全量校验（结构、文档章节、补丁哈希、脱敏、链接与协议）
python -m tools.recipe index
python -m tools.recipe check --strict-index
python -m unittest discover -s tests -v
```

## 公开边界

公开仓仅存放可公开的适配归档、脱敏脚本、公开基线提交与验证摘要。禁止提交模型权重、数据集、私钥凭据、内网 IP 或本机绝对路径；所有外部路径通过环境变量传入。
