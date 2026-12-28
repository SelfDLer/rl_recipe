# Demo · 两动作策略训练

| 方案 | 推理端 | 训练端 | 变体 | 启动入口 |
| --- | --- | --- | --- | --- |
| [vllm-veomni-lowp](vllm-veomni-lowp/) | vLLM | VeOmni | FP16 舍入 | `smoke`、`train` |

这个示例演示如何把一个启动脚本和两份配套改动分散在三个仓库中，再一起归档、恢复和运行。它在 CPU 上训练一个两动作策略，奖励动作 1，观察选中动作 1 的概率如何变化。

## 复现条件

- Linux、Bash、Git、sha256sum 和 Python 3.10+。示例训练只用 Python 标准库。
- 运行时不需要 GPU、模型权重、数据集、密钥或挂载目录。首次从上游恢复需要访问 GitHub。
- 训练固定随机种子 42，批大小 64，学习率 0.5。采样概率和每次更新后的参数都舍入为 FP16。
- 三个仓库使用公开源码。示例仅运行补丁内的小型算法，不加载 vLLM、VeOmni 或 verl 的 GPU 引擎。

## 版本和补丁

[manifest.yaml](vllm-veomni-lowp/manifest.yaml) 固定基线，[lock.json](vllm-veomni-lowp/patches/lock.json) 记录恢复后的文件树和补丁摘要。

| 仓库 | 基线 | 补丁内容 |
| --- | --- | --- |
| [verl](https://github.com/verl-project/verl/tree/f9c855f7cf04d603c9546bc01776c74806a879c1) | v0.7.0 | [启动脚本、奖励和训练循环](vllm-veomni-lowp/patches/verl.patch) |
| [vLLM](https://github.com/vllm-project/vllm/tree/4fd9d6a85c00ac0186aa9abbeff73fc2ac6c721e) | v0.12.0 | [按策略采样动作](vllm-veomni-lowp/patches/vllm.patch) |
| [VeOmni](https://github.com/ByteDance-Seed/VeOmni/tree/82e754a0508ee0266e490a34fa9ff096f939be03) | v0.1.5 | [REINFORCE 参数更新](vllm-veomni-lowp/patches/veomni.patch) |

## 恢复与启动

在 rl_recipe 根目录使用 Bash。下面的命令在全新目录中获取清单指定的提交，再应用三个补丁。如果目标已存在，请换一个新的 `out` 路径。网络中断时已创建的目录会保留。

```bash
set -eu
recipe=demo/vllm-veomni-lowp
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

逐仓对照 [lock.json](vllm-veomni-lowp/patches/lock.json) 中的 `patch_sha256` 和 `tree` 检查以上输出。仅在两项均匹配后，从仓库根目录运行以下命令。

```bash
out=workspace/demo/vllm-veomni-lowp
(cd "$out/verl" && sh examples/rl_recipe/train.sh --steps 1)
(cd "$out/verl" && sh examples/rl_recipe/train.sh)
```

### 预期输出

```json
{"steps": 1, "initial": 0.5, "final": 0.5302734375}
```

```json
{"steps": 32, "initial": 0.5, "final": 0.92041015625}
```

每次启动都从同一个初始状态开始。若任一源码目录缺失、补丁模块无法导入，或训练后目标动作的概率没有上升，进程以非零状态退出。

## 容器运行

[Dockerfile](vllm-veomni-lowp/Dockerfile) 固定 Python 3.12 基础镜像摘要。构建时执行 1 步检查，默认启动时训练 32 步。构建上下文必须是恢复后的方案目录。

```bash
recipe=demo/vllm-veomni-lowp
docker build -f "templates/$recipe/Dockerfile" -t rl-recipe-demo:lowp "workspace/$recipe"
docker run --rm rl-recipe-demo:lowp
docker run --rm rl-recipe-demo:lowp --steps 1
```

此示例的验收范围为源码重建和 CPU 运行结果。用作其他模型的模板时，应改写版本和补丁说明，记录权重版本、硬件与并行配置、环境变量、容器挂载、实测指标及限制。
