# Qwen4-35B-A3B · 单机八卡 GRPO

[模型页](../README.md) · [组件清单](manifest.yaml) · [启动脚本](scripts/train.sh) · [实测结果](results/README.md)

## 环境与运行条件

| 项目 | 实测配置 |
| --- | --- |
| 设备 | 单机 8 × Ascend 950DT，训练和推理共卡 |
| CANN / 驱动 | 9.3.0.P253 / 25.1.rc3.2 |
| Python / PyTorch / torch_npu | 3.12.13 / 2.13.0+cpu / 2.13.0.post1 |
| Transformers / Ray | 5.26.0 / 2.48.0 |
| 训练 | BF16，FSDP 8、EP 8、VP 8；AdamWSwap，静态内存比例 0.55，关闭参数预取和 FSDP 卸载 |
| 推理 | vLLM + vllm-ascend，TP 4、PP 1，每条提示采样 5 次 |
| 容器 | 本地镜像 `qwen4-rl-a5:src28-20261229-1500`，主机网络与 IPC，memlock 无限制，容器内可见 8 张卡 |

## 源码与补丁说明

本次运行使用 [manifest.yaml](manifest.yaml) 中四个源仓的固定提交，均无已跟踪文件差异。基础功能直接调用 verl 自带的训练入口，无需本地补丁。四仓使用可编辑安装，单独导入镜像无法恢复挂载的源码。

## 复现步骤

1. 在归档仓根目录恢复四仓。准备含实测依赖和匹配的 NPU 原生扩展的环境。若持有实测归档，可执行 `docker load -i "$IMAGE_TAR"`，然后用 `docker image inspect "$BASE_IMAGE" --format '{{.Id}}'` 核对本地镜像。配置 ID 为 `sha256:124da9faae6b0bee996a94bcb2e96b764dd0903f3fdf85644f80f13f4545e4cb`。镜像归档及模型数据不随仓发布。

```bash
recipe=Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base
export WORKSPACE_DIR="$PWD/workspace/$recipe"
python -m tools.recipe restore "$recipe" --out "$WORKSPACE_DIR"
```

2. 使用已有的匹配环境，或在设置 `BASE_IMAGE` 后尝试以下构建。此 [Dockerfile](Dockerfile) 复用基础环境的原生依赖，尚未验证重建。将方案脚本、权重与数据挂载到容器内，按平台规范映射设备和驱动。使用构建出的镜像时保留其内置的 `WORKSPACE_DIR`。

```bash
docker build --build-arg BASE_IMAGE="$BASE_IMAGE" -f "models/$recipe/Dockerfile" -t qwen4-geo3k:base "$WORKSPACE_DIR"
```

3. 在容器内设置 `RECIPE_DIR` 为本方案目录，`ASCEND_ENV` 指向 CANN 的 set_env.sh，`MODEL_PATH` 指向已审查的权重，`DATA_PATH` 指向含 train.parquet 和 test.parquet 的 Geo3K 目录。使用挂载源码时，`WORKSPACE_DIR` 取容器内四仓的父目录，确保四仓已安装并可导入。

```bash
npu-smi info -l
bash "$RECIPE_DIR/scripts/train.sh"
```

脚本从头训练，默认 300 步，启动前评测，之后每 10 步评测。若只希望跑 129 步，可设置 `TOTAL_TRAINING_STEPS=129`，但训练计划及末步评测可能与本次人工停止的运行不同。

## 验证结论

远端源码恢复通过，恢复出的 verl 入口与实测入口 SHA-256 一致。自定义实验完成 129 步，Geo3K 的 acc/mean@1 从 73.53% 升至第 120 步的 81.31%。详见[逐步证据](results/geo3k-grpo/20261229-r01/metrics.csv)。

## 已知限制与回退

方案保持 `draft`。本地镜像 ID 不能代替镜像仓库的 manifest 摘要。镜像重建、独立最小预检与 rl-v1 标准验证均未执行。获得可分发基础镜像后，执行 `docker image inspect "$BASE_IMAGE" --format '{{json .RepoDigests}}'`，固定摘要，重建后先以 `TOTAL_TRAINING_STEPS=2 bash "$RECIPE_DIR/scripts/train.sh"` 预检。若扩展导入失败，回退到原镜像和清单所列源码，核对 CANN、torch_npu 及算子 ABI。

本次禁用了定期保存和断点恢复，未归档可续训检查点。权重和分词器的确切 revision 未记录，多机、其他卡型和完整 300 步的效果均未验证。
