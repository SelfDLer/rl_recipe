# Demo · 两动作策略训练

| 方案 | 推理端 | 训练端 | 变体 | 启动入口 |
| --- | --- | --- | --- | --- |
| [vllm-veomni-lowp](vllm-veomni-lowp/) | vLLM | VeOmni | FP16 舍入 | `smoke`、`train` |

这个示例演示如何把一个启动脚本和两份配套改动分散在三个仓库中，再一起归档、恢复和运行。它在 CPU 上训练一个两动作策略，奖励动作 1，观察选中动作 1 的概率如何变化。

## 复现条件

- Linux、Git、Python 3.10+。归档工具依赖根目录的 `requirements.txt`，示例训练只用 Python 标准库。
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

在 rl_recipe 根目录执行。第一次使用时将本目录复制到 `models/demo`，已有同名目录时保留原内容。

```bash
test -e models/demo || cp -R templates/demo models/demo
recipe=demo/vllm-veomni-lowp
python tools/setup.py "$recipe"
```

`setup.py` 校验文件树后保留源码。已有恢复目录时可直接运行下列命令。需要单独验证归档时运行 `python tools/verify.py "$recipe"`。

```bash
(cd "workspace/$recipe/verl" && sh examples/rl_recipe/train.sh --steps 1)
(cd "workspace/$recipe/verl" && sh examples/rl_recipe/train.sh)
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
docker build -f "models/$recipe/Dockerfile" -t rl-recipe-demo:lowp "workspace/$recipe"
docker run --rm rl-recipe-demo:lowp
docker run --rm rl-recipe-demo:lowp --steps 1
```

此示例的验收范围为源码重建和 CPU 运行结果。用作其他模型的模板时，应改写版本和补丁说明，记录权重版本、硬件与并行配置、环境变量、容器挂载、实测指标及限制。
