# rl_recipe

把一次已经跑通的 RL 模型适配归档为一组 **Git 基线、补丁、Dockerfile 和启动入口**。每套方案独立恢复，适用于跨 verl、vLLM、FSDPTurbo、VeOmni 等仓库的改动。

本公开仓库提供归档工具和模板。`demo` 是示例名，模板中的地址和版本都是占位符。涉及内部代码时，请在有权限的私有副本中归档。

## 目录约定

每套方案只有两层目录，路径为 `models/<模型>/<推理后端>-<训练后端>[-<变体>]/`。

```text
models/
└── demo/
    ├── README.md
    ├── vllm-fsdpturbo/
    ├── vllm-veomni/
    └── vllm-veomni-lowp/
        ├── manifest.yaml
        ├── Dockerfile
        ├── Dockerfile.dockerignore
        └── patches/
            ├── lock.json
            ├── verl.patch
            └── vllm.patch
```

- 默认方案省略 `baseline`。多个变体可以写成 `vllm-veomni-lowp-0diff`。
- 更换后端、代码补丁或构建环境时，单独建一套方案。仅启动参数不同时，在同一个清单中增加 `entrypoints`。
- 工具从 `manifest.yaml` 读取后端和变体。目录名只用于定位方案。
- 启动脚本和配置随所在仓库的补丁归档。没有改动的仓库只记录版本和文件树。

## 安装与查看

使用 Python 3.10+ 和 Git，在仓库根目录运行以下命令。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/list.py
python tools/list.py demo
```

初始仓库仅有模板，列表只显示表头。下面用 `demo/vllm-veomni-lowp` 演示完整流程。

## 归档已有适配

### 1. 复制模板

```bash
recipe=demo/vllm-veomni-lowp
mkdir -p models/demo
cp -n templates/model.md models/demo/README.md
cp -r templates/recipe "models/$recipe"
```

编辑 [manifest.yaml](templates/recipe/manifest.yaml) 和 [Dockerfile](templates/recipe/Dockerfile)。复制模板只需做一次。

| 字段 | 填写方式 |
| --- | --- |
| `model` | 与模型目录一致 |
| `rollout`、`training` | 分别引用 `repos` 下的推理和训练仓库名 |
| `variants` | 默认填 `[]`，也可以填 `[lowp, 0diff]` |
| `repos.<name>.url` | 不含凭据的 HTTPS 或 SSH 地址 |
| `repos.<name>.commit` | 修改前的上游基线，填写完整的 40 位小写 SHA，必须是当前 HEAD 或其祖先 |
| `entrypoints.<name>` | `repo` 指定工作目录，`command` 记录相对该目录的启动命令 |

基线到适配后代码之间的差异就是要保存的补丁。若适配已经提交，直接用适配后的 HEAD 作为基线会漏掉已提交的修改。先用 `git log --oneline` 核对分叉点，再用 `git rev-parse <基线引用>` 查完整 SHA。

Dockerfile 里请固定基础镜像摘要，补全 Python 依赖、算子编译和安装步骤。模板只演示目录布局。可在模型 README 记录已验证的镜像摘要、权重版本、硬件和验证结果。

### 2. 生成补丁

假设已有的源码目录分别为 `/data/src/verl`、`/data/src/vllm` 和 `/data/src/veomni`。每个目录名与 `repos` 中的键对应。

```bash
src=/data/src
git -C "$src/verl" status --short
git -C "$src/verl" diff --cached --stat
python tools/export.py "$recipe" --source "$src"
```

导出以 Git 暂存区为准，包含基线之后的提交和已暂存的改动。新增启动脚本要先用 `git add <脚本路径>` 暂存。遇到未暂存或未跟踪文件时，工具会停止，便于排查遗漏。被 Git 忽略的文件不会自动归档。

工具在 `patches/` 下为每个有改动的仓库生成一个二进制兼容的 Git 补丁。`lock.json` 记录基线、目标 Git 文件树 ID 和补丁 SHA-256。工具不会提交改动或推送代码。确认需要更新已有归档时，给导出命令加 `--replace`。

### 3. 独立验证

```bash
python tools/verify.py "$recipe" --source "$src"
python tools/verify.py "$recipe"
```

第一条从本地仓库读取基线，适合离线自测。第二条从清单中的上游地址获取基线，适合发布前检查。两者都在临时目录重建代码，核对补丁校验值和最终文件树，完成后清理临时目录。

验证范围是 Git 管理的源码和文件模式。Git LFS 实体、子模块内容、外部权重和依赖制品需要另行保存。镜像构建、训练和精度验证需在目标环境完成。

## 恢复已归档的方案

```bash
recipe=demo/vllm-veomni-lowp
python tools/setup.py "$recipe"
```

默认恢复到 `workspace/<模型>/<方案>/`。源仓库停在指定基线，补丁保留在暂存区。工具只打印启动入口，不执行清单里的命令。目标目录已存在时会停止，可通过 `--output` 指定另一个新目录。

没有上游网络时，可以使用保留了基线提交的本地仓库。

```bash
python tools/setup.py "$recipe" --source /data/src --output /data/restored/demo-lowp
```

构建镜像时，使用恢复后的源码目录作为构建上下文。下面的示例假设已完成 Dockerfile 适配。

```bash
docker build -f "models/$recipe/Dockerfile" -t demo-rl:lowp "workspace/$recipe"
```

启动时进入对应仓库目录，按清单中的命令运行。保留归档提交或标签，便于日后找回同一版清单和补丁。上游可能不再提供旧提交，长期归档时建议另存可信源码镜像和已验证的容器镜像。

## 测试

```bash
python -m unittest discover -s tests -v
```

测试创建临时 Git 仓库，不访问模型仓库，也不需要 GPU 或 Docker。维护流程见 [AGENTS.md](AGENTS.md)。
