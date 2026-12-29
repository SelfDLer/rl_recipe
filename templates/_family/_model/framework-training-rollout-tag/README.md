# <MODEL> · <FRAMEWORK> + <TRAINING> + <ROLLOUT> (<TAG>)

[模型说明](../README.md) · [组件清单](manifest.yaml) · [启动脚本](scripts/)

<!-- 一句话写明方案定位与当前状态（如：draft / verified，是否为 0-patch 纯上游归档）。 -->

## 环境与运行条件

<!-- 必须与 manifest.yaml 的 env 保持一致；不要出现本机绝对路径或内网凭据。 -->

| 项目 | 配置 |
| --- | --- |
| NPU 型号与规模 | 待确认（例如 2 节点 × 8 卡 Ascend 910B，共卡/分池） |
| 基础镜像 | 待确认（见 `manifest.yaml` 中 `env.image`） |
| CANN / Driver | 待确认 |
| PyTorch / torch_npu | 待确认 |
| 并行策略 | 待确认（训练端 TP/PP/EP/CP/DP，推理端 TP/EP/并发） |
| 权重与数据 | 待确认（使用 `${MODEL_PATH}`、`${DATA_PATH}` 等环境变量） |

## 源码与补丁说明

<!-- 0-patch 方案直接写明“全部适配已合入上游基线提交，无需本地补丁”；有补丁时链接 patches/README.md 概括核心改动。 -->

- 基线提交与仓库地址以 [`manifest.yaml`](manifest.yaml) 为准。
- 补丁状态：待确认（0-patch 纯上游归档，或见 [`patches/README.md`](patches/README.md)）。

## 复现步骤

### 1. 恢复源码并校验

```bash
python -m tools.recipe restore <RECIPE> --out workspace/<RECIPE>
```

### 2. 构建镜像或准备环境

```bash
docker build -f models/<RECIPE>/Dockerfile -t rl-recipe-<TAG>:latest workspace/<RECIPE>
```

### 3. 启动训练 / 最小检查

```bash
export MODEL_PATH=/path/to/model
export DATA_PATH=/path/to/data
bash models/<RECIPE>/scripts/train.sh
```

## 验证结论

<!-- 状态仅允许填写：通过 / 失败 / 未执行 / 不适用。未实际运行的阶段严禁写成“通过”。 -->

| 验证阶段 | 状态 | 关键输出 / 实测指标 | 证据链接 |
| --- | --- | --- | --- |
| 源码恢复与校验 | 未执行 | — | — |
| 镜像构建 / 环境导入 | 未执行 | — | — |
| 最小闭环预检 | 未执行 | — | — |
| 标准训练验证 | 未执行 | — | — |

## 已知限制与回退

<!-- 记录触发条件、未解决缺口、回退开关以及下一步可执行检查。 -->

- **当前缺口**：待补充。
- **回退方式**：待补充。
