# 模板目录说明

本目录的 `_family/_model/framework-training-rollout-tag/` 与 [`models/`](../models/README.md) 保持 **1:1 目录结构映射**，同时作为 `python -m tools.recipe init` 与 `new-run` 的唯一模板源。

```text
templates/
├── protocols/
│   └── rl-v1.yaml                            # 可选：统一 GRPO / MXFP8 验收协议
└── _family/                                  # 对应 models/<系列>/，如 GLM / Qwen / DeepSeek
    └── _model/                               # 对应 models/<系列>/<模型>/，如 GLM-5.4 / Qwen3-32B
        ├── README.md                         # 模型共用说明（方案列表由 index 自动同步）
        └── framework-training-rollout-tag/   # 对应方案目录，如 verl-fsdpturbo-vllm-base
            ├── README.md                     # 方案复现与验证说明（验证结论须保留表格）
            ├── manifest.yaml                 # NPU 环境、多仓 commit/upstream/补丁、启动入口
            ├── env/                          # 由 capture-env 在实测容器自动生成（禁止手写）
            │   ├── snapshot.json             # CANN/驱动/PEP610 editable/PEP376 RECORD 校验/环境变量
            │   ├── pip-freeze.txt            # 全量脱敏包清单
            │   └── env-diff.json             # 可选：相对基础镜像的包 Diff 与 docker diff
            ├── patches/                      # 0-patch 方案可省略此目录
            │   └── README.md                 # 补丁改动与回退说明
            ├── scripts/
            │   └── train.sh                  # 脱敏启动脚本（按脚本路径推导仓库根）
            └── results/                      # 有实测记录时由 new-run 创建
                ├── README.md                 # 实验结果索引
                └── _experiment/
                    └── YYYYMMDD-r01/
                        ├── README.md         # 单次实验报告（可附 ≤512KB 的脱敏 metrics.csv）
                        ├── config.custom.yaml  # 日常实验精简模板（默认）
                        └── config.rl-v1.yaml   # 标准协议完整模板（--protocol rl-v1）
```

## 快速用法

```bash
# 1. 新建方案（0-patch 纯上游加 --no-patches）
python -m tools.recipe init Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base --no-patches

# 2. 在实测 NPU 容器内自动抓取环境快照并同步 manifest.yaml（禁止手抄环境版本）
python -m tools.recipe capture-env Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base \
  --image "registry/ascend-rl:tag" --image-id "sha256:..."

# 3. 有实测结果时创建实验目录（默认精简 custom，跑统一基准加 --protocol rl-v1）
python -m tools.recipe new-run Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base geo3k-grpo --protocol custom
```

## 0-patch 与 Fork 区分

- **真 0-patch（纯上游）**：所有 `repos.<name>.patch` 为 `null` 且 `url` 为官方上游仓库（`upstream: null`），无需 `patches/` 与 `lock.json`。
- **Fork 0-patch**：若 `url` 指向个人或团队开发 Fork（非官方组织），必须在 `repos.<name>.upstream` 填写对应官方上游 URL；总索引会清晰标注 `0（含 Fork）`，不与纯官方主干混淆。
