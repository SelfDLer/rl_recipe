# 模板目录说明

本目录的 `_family/_model/framework-training-rollout-tag/` 与 [`models/`](../models/README.md) 保持 **1:1 目录结构映射**，同时作为 `python -m tools.recipe init` 的唯一模板源。

```text
templates/
├── protocols/
│   └── rl-v1.yaml                            # 可选：统一 GRPO / MXFP8 验收协议
└── _family/                                  # 对应 models/<系列>/，如 GLM / Qwen / DeepSeek
    └── _model/                               # 对应 models/<系列>/<模型>/，如 GLM-5.4 / Qwen3-32B
        ├── README.md                         # 模型共用说明（权重、Tokenizer、迁移提示）
        └── framework-training-rollout-tag/   # 对应方案目录，如 verl-fsdpturbo-sglang-base
            ├── README.md                     # 方案复现与验证说明
            ├── manifest.yaml                 # NPU 环境、多仓 commit 与补丁、启动入口
            ├── Dockerfile                    # 容器构建文件
            ├── Dockerfile.dockerignore       # BuildKit 构建排除规则
            ├── patches/                      # 0-patch 方案（全部已合入上游）可省略此目录
            │   └── README.md                 # 补丁改动与回退说明
            ├── scripts/
            │   └── train.sh                  # 脱敏启动脚本（含 HCCL/ASCEND 环境变量）
            └── results/                      # 有实测记录时由 new-run 创建
                ├── README.md                 # 实验结果索引
                └── _experiment/
                    └── YYYYMMDD-r01/
                        ├── README.md         # 单次实验报告
                        └── config.yaml       # 单次实验配置（protocol: custom | rl-v1）
```

## 快速用法

```bash
# 1. 新建方案（默认含 patches/；若全部改动已合入上游，可加 --no-patches）
python -m tools.recipe init Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base
python -m tools.recipe init Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base --no-patches

# 2. 有实测结果时创建实验目录（默认轻量 custom，需跑标准协议加 --protocol rl-v1）
python -m tools.recipe new-run Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base gsm8k-bf16 --protocol rl-v1
```

## 0-patch 方案说明

当模型适配已全部合入上游仓库时，仅需归档各仓固定 `commit`、NPU 环境、镜像摘要、启动脚本和实验结果：

- `manifest.yaml` 中所有 `repos.<name>.patch` 填 `null`。
- `patches/` 目录和 `patches/lock.json` 均为**可选**（可直接用 `--no-patches` 初始化，或合入后删除 `patches/`）。
- `python -m tools.recipe restore` 会直接按 `manifest.yaml` 里的 40 位 `commit` 检出各上游仓库并核对干净工作树。

## 可选验收协议 `rl-v1`

- 日常归档任务（Code / Math / Agent 等）在 `results/<exp>/<run_id>/config.yaml` 中使用 `protocol: custom` 即可，只校验基础元信息，不限制数据集与超参。
- 需要按统一基准做 BF16 / MXFP8 对比验收时，设置 `protocol: rl-v1`，`recipe check` 会自动对照 [`protocols/rl-v1.yaml`](protocols/rl-v1.yaml) 执行严格校验（GSM8K、同步 GRPO、3 种子 × 100 步、MXFP8 三方向覆盖与配对吞吐比）。
