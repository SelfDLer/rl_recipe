# RL Model Zoo

按模型系列和版本查找训练方案。先看方案说明，再看对应清单中的组件版本和补丁。

**目前有 3 个模型、5 套适配草稿。** 首个待补齐的方案是 [GLM-5.4 · verl + FSDPTurbo + SGLang (base)](GLM/GLM-5.4/verl-fsdpturbo-sglang-base/README.md)。所有方案均未提供真实训练入口、版本基线或性能结论。如需体验完整的补丁恢复流程，请使用 [CPU 示例](../templates/Demo/Demo-1.0/verl-veomni-vllm-lowp/README.md)。

## 模型索引

| 系列 | 模型 | RL 框架 | 训练后端 | 推理后端 | Tag | 方案状态 | 组件版本 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM | [GLM-5.3-Flash](GLM/GLM-5.3-Flash/README.md) | slime | Megatron | SGLang | `base` | [草稿](GLM/GLM-5.3-Flash/slime-megatron-sglang-base/README.md) | [清单](GLM/GLM-5.3-Flash/slime-megatron-sglang-base/manifest.yaml) | [待验证](GLM/GLM-5.3-Flash/slime-megatron-sglang-base/README.md#实验结果) |
| GLM | [GLM-5.4](GLM/GLM-5.4/README.md) | verl | FSDPTurbo | SGLang | `base` | [草稿](GLM/GLM-5.4/verl-fsdpturbo-sglang-base/README.md) | [清单](GLM/GLM-5.4/verl-fsdpturbo-sglang-base/manifest.yaml) | [待验证](GLM/GLM-5.4/verl-fsdpturbo-sglang-base/README.md#实验结果) |
| GLM | [GLM-5.4](GLM/GLM-5.4/README.md) | verl | Megatron | SGLang | `base` | [草稿](GLM/GLM-5.4/verl-megatron-sglang-base/README.md) | [清单](GLM/GLM-5.4/verl-megatron-sglang-base/manifest.yaml) | [待验证](GLM/GLM-5.4/verl-megatron-sglang-base/README.md#实验结果) |
| MiniMax | [MiniMax-M4](MiniMax/MiniMax-M4/README.md) | verl | Megatron | SGLang | `base` | [草稿](MiniMax/MiniMax-M4/verl-megatron-sglang-base/README.md) | [清单](MiniMax/MiniMax-M4/verl-megatron-sglang-base/manifest.yaml) | [待验证](MiniMax/MiniMax-M4/verl-megatron-sglang-base/README.md#实验结果) |
| MiniMax | [MiniMax-M4](MiniMax/MiniMax-M4/README.md) | verl | FSDPTurbo | SGLang | `base` | [草稿](MiniMax/MiniMax-M4/verl-fsdpturbo-sglang-base/README.md) | [清单](MiniMax/MiniMax-M4/verl-fsdpturbo-sglang-base/manifest.yaml) | [待验证](MiniMax/MiniMax-M4/verl-fsdpturbo-sglang-base/README.md#实验结果) |

## 特性支持矩阵

按方案记录实测结果。**—** 表示尚未验证。通过验证后，将对应单元格替换为指向方案验证记录的链接，注明软件版本和硬件条件。

| 模型与训练方案 | BF16 | 低精度 | Zero Diff | MTP | EPLB | LoRA |
| --- | --- | --- | --- | --- | --- | --- |
| [GLM-5.3-Flash · slime/Megatron (base)](GLM/GLM-5.3-Flash/slime-megatron-sglang-base/README.md) | — | — | — | — | — | — |
| [GLM-5.4 · verl/FSDPTurbo (base)](GLM/GLM-5.4/verl-fsdpturbo-sglang-base/README.md) | — | — | — | — | — | — |
| [GLM-5.4 · verl/Megatron (base)](GLM/GLM-5.4/verl-megatron-sglang-base/README.md) | — | — | — | — | — | — |
| [MiniMax-M4 · verl/Megatron (base)](MiniMax/MiniMax-M4/verl-megatron-sglang-base/README.md) | — | — | — | — | — | — |
| [MiniMax-M4 · verl/FSDPTurbo (base)](MiniMax/MiniMax-M4/verl-fsdpturbo-sglang-base/README.md) | — | — | — | — | — | — |

## 目录约定

本目录与 `templates/` 统一按 `<系列>/<模型>/<RL 框架>-<训练后端>-<推理后端>-<tag>/` 组织，每个方案目录互相独立且各自包含 `manifest.yaml`（默认基础方案使用 `tag: base`）。完整可运行示例见 [Demo-1.0](../templates/Demo/Demo-1.0/README.md)。

```text
GLM/
└── GLM-5.4/
    ├── README.md                       模型信息与后端选择
    └── verl-fsdpturbo-sglang-base/
        ├── README.md                   环境、运行条件与验证结果
        ├── manifest.yaml               组件来源、基线、补丁和入口
        ├── Dockerfile                  镜像构建草稿
        ├── patches/                    按上游仓库整理差异
        ├── results/                    实验记录、报告与配置模板
        └── scripts/                    预留安装、权重转换与训练入口
```

- 新增模型时，在相应系列下建立模型目录，更新模型索引和特性矩阵。新增系列（如 DeepSeek、Qwen）按同一结构组织。
- 框架、后端、Tag（如 `base`、`lowp`、`lowp-0diff`）或需并存的源码基线不同，就单独建方案目录。只改变节点数、并行参数或已有功能开关时，优先复用同一方案的启动入口。
- `status: draft` 表示材料未齐。完成源码恢复、环境构建和最小训练验证后，在方案 README 中给出复现命令及结果，再更新状态。

## 实验结果

从索引的“结果”列查看各方案的代表性实测数据。每次实验在对应方案的 `results/` 下独立保存报告和生效配置。按[记录说明](GLM/GLM-5.4/verl-fsdpturbo-sglang-base/results/README.md)操作，使用各自方案的 `_template/`。

结果发布后，将“待验证”改为“查看结果”。方案状态与特性支持仍按各自的验证条件更新，未测指标统一用“—”表示。

## 组件与补丁

清单与 [示例清单](../templates/Demo/Demo-1.0/verl-veomni-vllm-lowp/manifest.yaml) 保持同一结构。每个实际使用的源码仓库对应 `repos` 中的一个条目，`framework`、`training` 和 `rollout` 分别引用其中的一个键，`tag` 与方案目录末段一致。

1. **锁定基线。** 填写无凭据的 `url` 和适配前的完整 40 位 Git 提交 ID `commit`，删除未使用的候选组件。
2. **保存差异。** 每个改动过的组件对应一份 `patches/<仓库键>.patch`，在其 `patch` 字段填写相对方案目录的路径。无改动的组件保留来源与提交，补丁填 `null`。本仓库只接收允许公开的材料。
3. **补齐运行入口。** 按实际需求在 `scripts/` 添加 `install.sh`、`convert_ckpt.sh`、`train.sh` 等，外部路径由环境变量传入。已随上游补丁归档的脚本不重复保存，在 `entrypoints` 中注明所属仓库和命令。
4. **验证后归档。** 按[归档说明](../README.md#恢复与校验)记录补丁摘要和目标文件树。草稿不预生成锁文件。确认镜像构建、采样、参数更新与权重同步结果后，记录实际运行条件和限制。

在仓库根目录执行 `find models -name manifest.yaml -print` 可列出全部方案清单。
