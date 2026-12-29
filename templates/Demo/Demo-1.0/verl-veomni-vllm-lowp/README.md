# Demo-1.0 · verl + VeOmni + vLLM (lowp)

[模型说明](../README.md) · [组件清单](manifest.yaml) · [组件补丁](patches/) · [启动脚本](scripts/) · [实验结果](results/README.md)

**已验证示例（CPU 模拟，FP16 低精度变体）。** 固定 `verl`、`VeOmni`、`vLLM` 三个公开上游提交，演示完整的多仓源码恢复、补丁校验、容器构建与预期输出核对流程；标准精度基线对照见 [`verl-veomni-vllm-base`](../verl-veomni-vllm-base/README.md)。

## 迁移到真实模型

真实模型首先验证 FFN 和专家矩阵乘的三个计算方向。Rollout 和权重同步保持 BF16。单独验证扩展到注意力投影的效果。 本页的 CPU 示例仅使用两动作模拟，验证范围与[统一协议](../../../README.md)不同。可复用[实验报告格式](results/_template/README.md)，不要沿用示例指标或提交。

## 运行环境

- Linux、Bash、Git、`sha256sum` 和 Python 3.10+。示例训练仅使用 Python 标准库，无需 GPU、模型权重、数据集、密钥或挂载目录。
- 首次从上游恢复需要访问 GitHub。
- [Dockerfile](Dockerfile) 固定 `python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2`，构建时执行 1 步检查，默认启动训练 32 步。

## 源码和权重

[manifest.yaml](manifest.yaml) 固定上游基线，[patches/lock.json](patches/lock.json) 记录恢复后的 Git 文件树和补丁 SHA-256，各补丁改动见 [patches/README.md](patches/README.md)。

| 仓库 | 基线 | 补丁文件 | 说明 |
| --- | --- | --- | --- |
| [verl](https://github.com/verl-project/verl/tree/f9c855f7cf04d603c9546bc01776c74806a879c1) | `v0.7.0` | [`patches/verl.patch`](patches/verl.patch) | 启动脚本、奖励和训练循环 |
| [vLLM](https://github.com/vllm-project/vllm/tree/4fd9d6a85c00ac0186aa9abbeff73fc2ac6c721e) | `v0.12.0` | [`patches/vllm.patch`](patches/vllm.patch) | 按策略采样动作（FP16 舍入） |
| [VeOmni](https://github.com/ByteDance-Seed/VeOmni/tree/82e754a0508ee0266e490a34fa9ff096f939be03) | `v0.1.5` | [`patches/veomni.patch`](patches/veomni.patch) | REINFORCE 参数更新（FP16 舍入） |

本示例不依赖外部模型权重或数据集，也不加载 `vLLM`、`VeOmni` 或 `verl` 的 GPU 引擎。

## 恢复与启动

在 `rl_recipe` 根目录使用 Bash。下面的命令在全新目录中获取清单指定的提交，再应用三个补丁。如果目标已存在，请换一个新的 `out` 路径。

```bash
set -eu
recipe=Demo/Demo-1.0/verl-veomni-vllm-lowp
patches="$PWD/templates/$recipe/patches"
out="$PWD/workspace/$recipe"
mkdir -p "$(dirname "$out")"
mkdir "$out"

while read -r repo url base; do
    dir="$out/$repo"
    git init -q "$dir"
    git -C "$dir" config core.autocrlf false
    git -C "$dir" config core.longpaths true
    git -C "$dir" remote add origin "$url"
    git -C "$dir" fetch --no-tags --depth=1 origin "$base"
    git -C "$dir" checkout -q --detach "$base"
    sha256sum "$patches/$repo.patch"
    git -C "$dir" apply --index "$patches/$repo.patch"
    echo "$repo $(git -C "$dir" write-tree)"
    git -C "$dir" diff --quiet --
done <<'REPOS'
verl https://github.com/verl-project/verl.git f9c855f7cf04d603c9546bc01776c74806a879c1
vllm https://github.com/vllm-project/vllm.git 4fd9d6a85c00ac0186aa9abbeff73fc2ac6c721e
veomni https://github.com/ByteDance-Seed/VeOmni.git 82e754a0508ee0266e490a34fa9ff096f939be03
REPOS
```

逐仓对照 [patches/lock.json](patches/lock.json) 中的 `patch_sha256` 和 `tree` 检查以上输出。确认两项均匹配后，从仓库根目录运行：

```bash
out=workspace/Demo/Demo-1.0/verl-veomni-vllm-lowp
(cd "$out/verl" && sh examples/rl_recipe/train.sh --steps 1)
(cd "$out/verl" && sh examples/rl_recipe/train.sh)
```

### 容器运行

构建上下文必须是恢复后的方案工作区目录：

```bash
recipe=Demo/Demo-1.0/verl-veomni-vllm-lowp
docker build -f "templates/$recipe/Dockerfile" -t rl-recipe-demo:lowp "workspace/$recipe"
docker run --rm rl-recipe-demo:lowp
docker run --rm rl-recipe-demo:lowp --steps 1
```

## 训练与验证

| 项目 | 记录内容 |
| --- | --- |
| 训练端 | CPU 模拟 REINFORCE 更新，学习率 0.5，参数按 FP16 舍入 |
| Rollout | CPU 模拟两动作采样，随机种子 42，批大小 64，概率按 FP16 舍入 |
| 启动入口 | `verl` 内 `sh examples/rl_recipe/train.sh`（`smoke` 加 `--steps 1`，`train` 默认 32 步） |
| 最小验证 (`smoke`) | `{"steps": 1, "initial": 0.5, "final": 0.5302734375}` |
| 验证结果 (`train`) | `{"steps": 32, "initial": 0.5, "final": 0.92041015625}` |

每次启动都从同一初始状态开始；若任一源码目录缺失、补丁模块无法导入，或训练后目标动作的概率未上升，进程以非零状态退出。验收范围仅限源码重建与 CPU 模拟结果。
