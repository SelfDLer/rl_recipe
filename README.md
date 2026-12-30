# rl_recipe

面向 **Ascend NPU** 的强化学习（RL）模型适配归档仓，供工程师与 Coding Agent 共用。每套方案遵守三层职责分离：**`manifest.yaml` + `patches/` 负责环境摘要与源码恢复、`scripts/` 负责启动脚本与超参、方案 `README.md` 专注展示实验效果与结论边界**；无需 `Dockerfile`，也不归档冗长的全量 `env/` 文件，原生支持 **0-patch 归档**与带补丁归档。

| 目标 | 入口 |
| :--- | :--- |
| 查看已归档模型与特性矩阵 | [`models/README.md`](models/README.md)（由脚本自动生成） |
| 查看 1:1 目录结构与模板样例 | [`templates/README.md`](templates/README.md) |
| 让 Agent 按统一流程提交模型 PR | [`AGENTS.md`](AGENTS.md) |
| 可选：统一 BF16 / MXFP8 验收协议 | [`templates/protocols/rl-v1.yaml`](templates/protocols/rl-v1.yaml) |

## 目录结构

```text
rl_recipe/
├── models/           # 真实归档的模型方案（<Family>/<Model>/<framework>-<training>-<rollout>-<tag>/）
├── templates/        # 与 models/ 1:1 对应的模板目录树及可选 rl-v1 协议
├── tools/
│   ├── recipe.py     # 统一 CLI：init / capture-env / snapshot / restore / new-run / report / index / check
│   ├── report.py     # 生成训练原始 Reward 与评测 Reward/精度的轻量 SVG 曲线及分阶段性能表
│   └── env_probe.py  # 零第三方依赖的环境探针（PEP 610 + PEP 376 + CANN/NPU + Diff）
├── tests/            # 离线闭环测试与全仓合规门禁测试
└── .github/          # CI 门禁与统一 PR 模板
```

## 常用命令

依赖 Python 3.10+、Git 和 PyYAML（可 `pip install -e .` 安装 `rl-recipe` 命令，或直接运行 `python -m tools.recipe`）：

```bash
# 1. 初始化新方案（0-patch 纯上游方案加 --no-patches）
python -m tools.recipe init Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base --no-patches

# 2. 在实测 NPU 环境（镜像/容器/宿主机自装）运行 capture-env，实时核验 PEP610/376 并把精简环境摘要写入 manifest.yaml
python -m tools.recipe capture-env Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base --mode host
# 容器场景可补充 --mode container --image "ascend-rl:tag" --image-id "sha256:..." --base-snapshot /tmp/base-env/snapshot.json

# 3. 若有本地未合入改动，逐仓导出二进制补丁并生成 patches/lock.json
python -m tools.recipe snapshot Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base --src /path/to/src

# 4. 在全新目录按 manifest.yaml（与可选 lock.json）恢复并校验源码
python -m tools.recipe restore Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base --out workspace/Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base

# 5. 记录实测实验（默认精简 custom，需跑标准协议加 --protocol rl-v1）
python -m tools.recipe new-run Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base geo3k-grpo --protocol custom

# 6. 在 scripts/train.sh 中写明训练参数，按下方字段说明通过 report 导入实测报告，再刷新索引
python -m tools.recipe index
python -m tools.recipe check --strict-index
python -m unittest discover -s tests -v
```

## 查看实验

打开方案 README 的「实验概览」与「精度与性能」即可直接查看核心结论、原始 Reward 与评测 Reward/精度的轻量 SVG 曲线、逐次评测值、各阶段耗时、吞吐和显存；环境与源码基线见同目录 `manifest.yaml`，启动命令、超参与前置条件见 `scripts/train.sh`。日常实验不生成额外配置或逐步指标文件，仅 `--protocol rl-v1` 额外生成标准验收记录。详见[实验报告字段说明](templates/README.md#实验报告)。

## 公开边界

公开仓仅存放可公开的适配归档、脱敏脚本、公开基线提交与脱敏数值摘要（实验附件单文件上限 512 KiB）。禁止提交模型权重、数据集、原始训练日志、私钥凭据、内网 IP 或本机绝对路径；所有外部路径通过环境变量传入。
