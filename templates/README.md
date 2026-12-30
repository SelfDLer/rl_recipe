# 模板目录说明

本目录的 `_family/_model/framework-training-rollout-tag/` 与 [`models/`](../models/README.md) 保持 **1:1 目录结构映射**，同时作为 `python -m tools.recipe init` 与 `new-run` 的唯一模板源。

```text
templates/
├── protocols/
│   ├── rl-v1.record.yaml                     # 仅用于标准验收的证据记录
│   └── rl-v1.yaml                            # 可选：统一 GRPO / MXFP8 验收协议
└── _family/                                  # 对应 models/<系列>/，如 GLM / Qwen / DeepSeek
    └── _model/                               # 对应 models/<系列>/<模型>/，如 GLM-5.4 / Qwen3-32B
        ├── README.md                         # 模型共用说明（方案列表由 index 自动同步）
        └── framework-training-rollout-tag/   # 对应方案目录，如 verl-fsdpturbo-vllm-base
            ├── README.md                     # 方案复现与验证说明（验证结论须保留表格）
            ├── manifest.yaml                 # NPU 环境、多仓 commit/upstream/补丁、启动入口
            ├── env/                          # 由 capture-env 在实测环境（镜像/容器/宿主机自装）自动生成
            │   ├── snapshot.json             # 环境形态/OS/CANN/驱动/PEP610 editable/PEP376 RECORD 校验/环境变量
            │   ├── pip-freeze.txt            # 全量脱敏包清单
            │   └── env-diff.json             # 可选：相对基准环境的包 Diff 与可选 docker diff
            ├── patches/                      # 0-patch 方案可省略此目录
            │   └── README.md                 # 补丁改动与回退说明
            └── scripts/
            │   └── train.sh                  # 脱敏启动脚本（按脚本路径推导仓库根）
```

## 快速用法

```bash
# 1. 新建方案（0-patch 纯上游加 --no-patches）
python -m tools.recipe init Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base --no-patches

# 2. 在实测 NPU 环境（支持 image / container / host 三种形态）自动抓取快照并同步 manifest.yaml
#    可选先在干净底座环境执行 `python -m tools.env_probe --out /tmp/base-env`，再传 --base-snapshot 区分底座固有差异
python -m tools.recipe capture-env Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base --mode host
# 若为镜像或离线容器：
# python -m tools.recipe capture-env Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base \
#   --mode container --image "ascend-rl:tag" --image-id "sha256:..." --base-snapshot /tmp/base-env/snapshot.json

# 3. 在 README 登记日常实验，按实际使用的总卡数填写 --cards
python -m tools.recipe new-run Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base geo3k-grpo --run-id 20261229-r01 --cards 8
```

## 实验报告

日常实验的训练参数统一写在 `scripts/train.sh` 中。写清模型和数据入口、批量大小、序列长度、采样数、并行策略、优化器、评测频率及命令行覆盖项。多次运行有差异时，在 README 中按运行编号注明启动时的覆盖项和对应提交。

默认的 `new-run` 只在方案 README 登记实验并链接训练脚本。可选的 `--cards` 表示本次运行使用的总卡数，未提供时不计算按总量折算的单卡吞吐。验收状态填写在「验证结论」的四列表格中。

把脱敏数值按 CSV 格式通过标准输入传给 `report`。工具只在 README 的「验证结论」写入精度曲线、评测值与性能统计。不要创建或提交逐步指标文件，也不要把明细复制进 YAML。

以下示例假设已创建编号为 `20261229-r01` 的运行。实际使用时将示例输入替换为本地日志提取程序的输出。步号严格递增，每行对应一步，未采集的列可省略或留空。

```bash
recipe=Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base
python -m tools.recipe report "$recipe" geo3k-grpo 20261229-r01 <<'DATA'
step,val_acc_at_1,step_s,gen_s,update_actor_s,eval_s,tokens,throughput_per_card,actor_allocated_gb
0,0.70,,,,12,,,
1,,10,4,3,,8000,100,42
2,0.75,12,5,4,11,9600,100,43
DATA
python -m tools.recipe index
python -m tools.recipe check --strict-index
```

| 列 | 含义与提取方式 |
| --- | --- |
| `step` | 非负整数，0 表示训练前验证。 |
| `val_acc_at_1` 或 `exact_match` | 选择一个验证集指标，取值 0 到 1。多种子时记录同一评测步的种子均值并说明范围。至少两个点生成 Mermaid 曲线，横轴按评测次序等距排列并标出实际步号。展开表格可看原值对应的百分比。 |
| `step_s`、`eval_s` | 训练整步和单次评测秒数，对应 verl 的 `timing_s/step` 和 `timing_s/testing`。说明整步是否包含评测。 |
| `gen_s`、`reward_s`、`old_log_prob_s`、`ref_s`、`values_s`、`adv_s`、`update_critic_s`、`update_actor_s`、`update_weights_s` | 取相应 `timing_s/<阶段>` 秒数。阶段占比按有该项的步计算，缺对应整步时长时不展示占比。P50 取中位数，P95 取升序第 ⌈0.95 × 样本数⌉ 项。 |
| `tokens`、`throughput_per_card`、`actor_allocated_gb` | 每步全局 token 数、单卡吞吐和 Actor 已分配显存。提供实测总卡数后按总 token 数、总时长和总卡数计算吞吐。逐步吞吐另取算术平均，显存取最大值。 |

`index` 刷新标题和脚本链接，并保留已生成的报告。手写结论放在 `AUTO-RUNS` 之外。`check --strict-index` 校验报告完整性和配置同步，无法重新计算已丢弃的逐步数据。更新实测数据后，需从原始日志重新运行 `report`。旧版 `results/` 仍可校验，不自动迁移。

### 可选的统一基准验收

仅显式指定 `new-run --protocol rl-v1` 时，工具才依据[验收记录模板](protocols/rl-v1.record.yaml)创建 `run-<experiment>-<run_id>.yaml`。该记录供[协议](protocols/rl-v1.yaml)校验实际生效参数、计时窗口、逐种子观测值和 BF16 对照。总卡数来自 `hardware.nodes × hardware.cards_per_node`。启动命令仍由 `scripts/train.sh` 提供。

## 0-patch 与 Fork 区分

- **真 0-patch（纯上游）**：所有 `repos.<name>.patch` 为 `null` 且 `url` 为官方上游仓库（`upstream: null`），无需 `patches/` 与 `lock.json`。
- **Fork 0-patch**：若 `url` 指向个人或团队开发 Fork（非官方组织），必须在 `repos.<name>.upstream` 填写对应官方上游 URL；总索引会清晰标注 `0（含 Fork）`，不与纯官方主干混淆。
