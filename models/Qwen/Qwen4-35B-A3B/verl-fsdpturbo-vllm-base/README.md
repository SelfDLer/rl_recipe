# Qwen4-35B-A3B · 单机八卡 Geo3K GRPO

[模型页](../README.md) · [组件清单](manifest.yaml) · [训练入口](scripts/train.sh) · [实验报告](#验证结论)

本方案以 0-patch（含 Fork）归档一次基础功能验证。训练计划 300 步，人工停止于第 129 步。第 120 步的 Geo3K 准确率为 81.31%，比训练前提高 7.79 个百分点。环境存在未归档的包文件差异，状态为 `draft`。

## 环境与运行条件

| 项目 | 实测配置 |
| --- | --- |
| NPU 型号与规模 | 单机 8 × Ascend 950DT，训练和推理共卡 |
| 基础镜像 / Image ID | `qwen4-rl-a5:src28-20261229-1500`，本地 ID 为 `sha256:124da9faae6b0bee996a94bcb2e96b764dd0903f3fdf85644f80f13f4545e4cb` |
| CANN / 驱动 | 9.3.0.P253 / 25.1.rc3.2 |
| Python / PyTorch / torch_npu | 3.12.13 / 2.13.0+cpu / 2.13.0.post1 |
| 关键依赖 | Transformers 5.26.0、Ray 2.48.0、Triton 3.6.0，见[快照](env/snapshot.json)、[依赖清单](env/pip-freeze.txt)及[镜像对比](env/env-diff.json) |
| 并行策略 | BF16，FSDP 8、EP 8、VP 8；vLLM TP 4、PP 1，每题采样 5 次 |
| 模型与数据 | 经审查的 HF 权重，Geo3K 训练 2,101 条、测试 601 条；文件摘要见[验证结论](#验证结论) |

## 源码与补丁说明

本次未改框架代码。verl、FSDPTurbo、vLLM 和 vLLM-Ascend 均锁定开发 Fork，四个官方上游列在 [manifest.yaml](manifest.yaml) 的 `upstream`。源码恢复后应对照提交和入口摘要，不要跟随 Fork 分支最新位置。上游合并情况和 Fork 长期可用性无法保证。

训练时记录了四个提交。事后采集时，共享目录的 FSDPTurbo 已从 `c39973e8` 切换到 `d2e7bf60`，verl 也出现未跟踪的脚本和运行目录。为复核原基线，在同一训练容器内分别检出四个已记录的提交，用独立的挂载命名空间将其临时映射到可编辑安装路径，再执行 `capture-env`。快照中的四个 `dirty: false` 描述这次独立检出，不能证明训练当时所有未跟踪文件的状态。未改动共享源码，未重跑训练。

## 复现步骤

### 1. 恢复四仓

在归档仓根目录执行以下命令。恢复后的 verl 启动脚本 SHA-256 应为 `f42bb7eddf3c226740e68f86ba7b45a801f26934a63ead620ac2e18bf25f5cce`。

```bash
recipe=Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base
export WORKSPACE_DIR="$PWD/workspace/$recipe"
python -m tools.recipe restore "$recipe" --out "$WORKSPACE_DIR"
sha256sum "$WORKSPACE_DIR/verl/examples/ascend_extras/grpo_trainer/run_qwen4_35b_fsdp_turbo.sh"
```

### 2. 核对镜像与运行依赖

在宿主机设置 `IMAGE_TAR` 指向获授权的离线归档，并将 `BASE_FREEZE` 设为可写的输出文件。镜像与数据均不随仓发布。镜像中可编辑安装依赖外部源码，需确保容器内四仓解析到恢复后的提交。按平台规范映射设备、驱动与共享数据，实测使用主机网络、主机 IPC 及无限制 memlock。

```bash
export IMAGE=qwen4-rl-a5:src28-20261229-1500
docker load -i "$IMAGE_TAR"
export IMAGE_ID="$(docker image inspect -f '{{.Id}}' "$IMAGE")"
docker run --rm --network none --entrypoint python "$IMAGE_ID" -m pip freeze --all > "$BASE_FREEZE"
```

将 `BASE_FREEZE` 指向容器内可读的上一步输出文件，向容器传入 `IMAGE` 和 `IMAGE_ID`。在容器中沿用第一步的 `recipe` 值，在独立的归档仓副本中执行以下命令，避免覆盖已归档的快照。型号与卡数来自 npu-smi，完整 CANN 版本来自工具包的安装信息。

```bash
npu-smi info -l
python -m tools.recipe capture-env "$recipe" --image "$IMAGE" --image-id "$IMAGE_ID" \
  --base-freeze "$BASE_FREEZE" --npu Ascend950DT --cards 8 --cann 9.3.0.P253
```

### 3. 启动训练

在容器内设置 `ASCEND_ENV` 指向 CANN 的 set_env.sh，`MODEL_PATH` 指向受信任的权重，`DATA_PATH` 指向含 train.parquet 和 test.parquet 的目录。若源码挂载位置不同，设置容器内的 `WORKSPACE_DIR`。在归档仓根目录执行：

```bash
bash models/Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base/scripts/train.sh
```

使用 AdamWSwap，静态内存比例 0.55，关闭参数预取及 FSDP 卸载。每步 16 条提示，输入和生成上限分别为 1,024 和 2,048 token。默认从头训练 300 步，训练前和每 10 步评测。仅设置 129 步可能改变末步评测行为。

## 验证结论

| 验证阶段 | 状态 | 关键输出 / 实测指标 | 证据链接 |
| --- | --- | --- | --- |
| 源码恢复与校验 | 通过 | 新目录恢复四个远端提交，入口摘要与训练时一致 | [多仓清单](manifest.yaml) |
| 环境快照与依赖核验 | 失败 | 采集通过，4 个 editable、49 个本地 wheel；16 个文件与 RECORD 不符 | [环境快照](env/snapshot.json) |
| 最小闭环预检 | 未执行 | 未单独运行两步预检 | [启动脚本](scripts/train.sh) |
| 训练 / 基准验证 | 通过 | 自定义实验 129 步，13 次评测，未执行 rl-v1 | [精度曲线与性能拆解](#geo3k-grpo--20261229-r01) |

### 实验说明

2026 年 12 月 29 日的 `geo3k-grpo`（`20261229-r01`）验证了单机八卡下的图文采样、GRPO 更新和周期评测。运行使用[训练脚本](scripts/train.sh)中的默认参数，未覆盖总步数。计划 300 步，人工停止前完整记录了 129 步。训练前与训练中使用相同的 601 道 Geo3K 测试题，贪心解码，每题一次。没有额外的对照组。

**精度。** 取日志中的 `val-core/hiyouga/geometry3k/acc/mean@1`。第 120 步的 81.31% 是最后一次评测，也是最高值。按未舍入的精度计算，较训练前提高 7.79 个百分点。第 129 步的 0.7650 是训练批次平均得分，该步没有测试集评测。

**耗时与吞吐。** 第 1 至 129 步共计 11,924,807 个输入和输出 token，整步总耗时 11,187.46 秒，排除启动和独立评测。生成和 Actor 更新合计约占 75.1%，是本次运行耗时最多的两个阶段。初始评测没有独立计时，因此 13 个精度点只对应 12 条评测耗时。日志没有单列奖励计算耗时。显存取 Actor 已分配峰值，不代表整卡占用。

**异常。** 第 26、33、45、52、79、81、96、109、117、123 步的优势上下界、策略损失和梯度范数均为零。仅凭这些字段无法确定优化器是否跳步。复测时建议核对同题五次采样的奖励差异及响应掩码。日志还提示 `causal_conv1d` 使用较慢实现，部分算子回退到 CPU，未单独测量其影响。

<details><summary>数据与原始日志的 SHA-256</summary>

- Geo3K train.parquet `72990d9743c5e74e0bc25c44dd40fd3afbeb418a8f08126eeac957f842803ca6`
- Geo3K test.parquet `78d16bc76d446f722da9017f9fc519bae47378985a217140c9543bf4ed6859cc`
- 原始控制台日志 `5d2c13310dbf6a8e6c2ce97a651d2f598f27b60e743e5303ab63149ddd01a934`

</details>

<!-- AUTO-RUNS:START -->
### geo3k-grpo · 20261229-r01

`custom` · `base` / `exploratory` · 8 卡 · [训练脚本](scripts/train.sh)

<!-- REPORT run-geo3k-grpo-20261229-r01 8011a413a77bdf7849d5e75362f1acb3224765c06cd51167f0f9baa502d983e4 -->
#### 验证集精度（Acc@1）

首次 73.53%（step 0），最近 81.31%（step 120），最高 81.31%（step 120）。共 13 次评测。

```mermaid
xychart-beta
    x-axis "Step" ["0", "10", "20", "30", "40", "50", "60", "70", "80", "90", "100", "110", "120"]
    y-axis "Acc@1 (%)" 72 --> 83
    line [73.53, 76.52, 78.17, 78.62, 77.87, 79.82, 80.27, 81.16, 80.42, 79.37, 80.12, 81.01, 81.31]
```

<details><summary>逐次评测值</summary>

| Step | Acc@1 |
| ---: | ---: |
| 0 | 73.53% |
| 10 | 76.52% |
| 20 | 78.17% |
| 30 | 78.62% |
| 40 | 77.87% |
| 50 | 79.82% |
| 60 | 80.27% |
| 70 | 81.16% |
| 80 | 80.42% |
| 90 | 79.37% |
| 100 | 80.12% |
| 110 | 81.01% |
| 120 | 81.31% |

</details>

#### 性能拆解

- 总 token 数 / 整步总时长 / 总卡数 133.24 token/s/卡（129 步）
- 逐步吞吐算术平均 133.02 token/s/卡（129 步）
- Actor 峰值已分配显存 43.30 GB（129 步）

| 阶段 | 样本数 | 均值 (s) | P50 (s) | P95 (s) | 占整步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练整步 | 129 | 86.72 | 86.28 | 92.29 | 100.0% |
| Rollout 生成 | 129 | 32.92 | 33.08 | 33.31 | 38.0% |
| 旧策略对数概率 | 129 | 11.67 | 11.23 | 14.78 | 13.5% |
| 优势估计 | 129 | 0.15 | 0.15 | 0.15 | 0.2% |
| Actor 更新 | 129 | 32.18 | 32.33 | 34.03 | 37.1% |
| 权重同步 | 129 | 9.73 | 9.52 | 10.33 | 11.2% |
| 独立评测 | 12 | 222.68 | 218.65 | 271.77 | — |

各阶段仅统计有记录的步。占比按相同步的阶段总耗时除以整步总耗时计算，并行阶段可能重叠。评测单列，训练统计排除 step 0。
<!-- /REPORT -->
<!-- AUTO-RUNS:END -->

## 已知限制与回退

- RECORD 校验发现 `triton` 14 处、`memfabric_hybrid` 和 `mindstudio-opgen` 各 1 处哈希差异。未挂载训练源码的同镜像临时容器也报告了相同的包、文件及差异类型。差异在镜像中已经存在，具体构建原因未知。请保留匹配的镜像，向镜像维护方核实这些文件的构建来源，取得可复现的依赖后重新采集并复测。
- `env-diff.json` 以同镜像无挂载环境的 pip freeze 为参照。4 个可编辑包列为新增，49 条由 direct 变为版本号，反映两种清单表达方式的差异，不能据此判定升级过 49 个包。
- 训练发生在方案归档前，权重和分词器 revision 未记录。若导入或算子加载失败，请回退到匹配镜像和锁定源码，核对可编辑安装路径与原生扩展。未保存可续训检查点，未验证完整 300 步及多机性能。
