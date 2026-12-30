# <MODEL> · <FRAMEWORK> + <TRAINING> + <ROLLOUT> (<TAG>)

[模型说明](../README.md) · [组件清单](manifest.yaml) · [启动脚本](scripts/)

<!-- 一句话写明方案定位与当前状态（draft / verified，0-patch 纯上游或 Fork / 含补丁）。 -->

## 环境与运行条件

<!-- 与 manifest.yaml 及 env/snapshot.json 保持一致；严禁出现本机绝对路径或内网凭据。 -->

| 项目 | 配置 |
| --- | --- |
| NPU 型号与规模 | 待确认（例如 单机 8 × Ascend 950DT，共卡/分池） |
| 基础镜像 / Image ID | 待确认（见 `manifest.yaml` 中 `env.image` / `env.image_id`） |
| CANN / 驱动 | 待确认 |
| PyTorch / torch_npu | 待确认 |
| 关键依赖与环境快照 | 待确认（完整清单见 `env/snapshot.json` 与 `env/pip-freeze.txt`） |
| 并行策略 | 待确认（训练端 FSDP/TP/PP/EP/VP，推理端 TP/PP/采样数） |
| 权重与数据 | 待确认（通过 `${MODEL_PATH}`、`${DATA_PATH}` 等环境变量传入） |

## 源码与补丁说明

<!-- 0-patch 方案写明是否全部来自官方上游或个人 Fork；含补丁时链接 patches/README.md。 -->

- 基线提交与仓库地址以 [`manifest.yaml`](manifest.yaml) 为准。
- 补丁状态：待确认（0-patch 纯上游归档，或见 [`patches/README.md`](patches/README.md)）。

## 复现步骤

### 1. 恢复源码并校验

```bash
recipe=<RECIPE>
python -m tools.recipe restore "$recipe" --out "workspace/$recipe"
```

### 2. 核对基础镜像与环境快照

```bash
# 使用已有匹配 NPU 基础镜像（Registry 拉取或离线 docker load -i "$IMAGE_TAR"）
# 核对本地镜像 ID，并在容器内按 env/pip-freeze.txt 或 env/env-diff.json 对齐增量包与 editable 源码
npu-smi info -l
```

### 3. 启动训练 / 最小检查

```bash
export ASCEND_ENV=/path/to/ascend-toolkit/set_env.sh
export MODEL_PATH=/path/to/model
export DATA_PATH=/path/to/data
bash models/<RECIPE>/scripts/train.sh
```

## 验证结论

<!-- 必须保留下方表格；状态仅允许填写：通过 / 失败 / 未执行 / 不适用。未实际运行严禁写“通过”。 -->

| 验证阶段 | 状态 | 关键输出 / 实测指标 | 证据链接 |
| --- | --- | --- | --- |
| 源码恢复与校验 | 未执行 | — | — |
| 环境快照与依赖核验 | 未执行 | — | — |
| 最小闭环预检 | 未执行 | — | — |
| 训练 / 基准验证 | 未执行 | — | — |

<!-- 在此处手写实验目的、对照、异常、结论和复现边界。下方精度曲线和分阶段性能表由 report 生成，index 刷新实验标题与训练脚本链接。 -->

<!-- AUTO-RUNS:START -->
<!-- AUTO-RUNS:END -->

## 已知限制与回退

<!-- 记录触发条件、未解决缺口、Fork 风险、回退方式以及下一步可执行检查。 -->

- **当前缺口**：待补充。
- **回退方式**：待补充。
