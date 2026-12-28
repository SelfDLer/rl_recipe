# smoke · 单步检查 · 20261228-r01

[返回 base 实验记录](../../README.md) · [运行配置](config.yaml)

Demo-1.0 的 FP32 CPU 模拟器独立运行 1 步。动作 1 的概率从 0.5 提升到 **0.5302364826202393**，满足入口的检查条件 `initial < final <= 1`。

进程耗时 161.8 ms，包含 Python 启动开销。仅运行一次，未测 GPU 吞吐或显存。

## 复现

按[方案说明](../../../README.md#恢复与启动)准备源码，在 `verl/` 下执行 `python -B examples/rl_recipe/train.py --steps 1`。本次采用仓库离线测试的方式，在临时目录应用三个示例补丁，仅运行其中的 CPU 示例代码。
