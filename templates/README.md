# 方案模板与示例

本目录与 [`models/`](../models/README.md) 严格保持一致的三层目录结构：`<系列>/<模型>/<RL 框架>-<训练后端>-<推理后端>-<tag>/`，每个方案目录互相独立且各自维护 `manifest.yaml`（默认基础方案使用 `tag: base`）。

| 目录 | 用途 | 状态 |
| --- | --- | --- |
| [draft/Model/](draft/Model/README.md) | 空白草稿骨架，新建模型或新增方案时直接复制填写 | 模板 |
| [Demo/Demo-1.0/verl-veomni-vllm-lowp/](Demo/Demo-1.0/verl-veomni-vllm-lowp/README.md) | 完整可运行的 CPU 三仓归档示例（固定公开上游提交、补丁、锁文件与 Dockerfile） | 已验证示例 |

## 快速新建草稿

以新增 `Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base` 为例，从 `templates/draft/` 复制骨架，不要复制 `Demo/` 里的补丁或锁文件：

```bash
mkdir -p models/Qwen/Qwen3-32B
cp -n templates/draft/Model/README.md models/Qwen/Qwen3-32B/README.md
cp -R templates/draft/Model/framework-training-rollout-base models/Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base
```

复制后按实际模型与组件修改目录名、模型 README、方案 README、`manifest.yaml`、`Dockerfile` 和 `patches/README.md`，并在 [`models/README.md`](../models/README.md) 中补充索引行。
