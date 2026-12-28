# rl_recipe

把一次已经跑通的 RL 模型适配归档为一组 **Git 基线、补丁、Dockerfile 和启动入口**。每套方案独立恢复，适用于跨 verl、vLLM、FSDPTurbo、VeOmni 等仓库的改动。

本公开仓库提供归档工具和[完整示例](templates/demo/README.md)。模板固定了三个公开仓库的真实提交，包含补丁、锁文件和容器启动入口。涉及内部代码时，请在有权限的私有副本中归档。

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
            ├── vllm.patch
            └── veomni.patch
```

- 默认方案省略 `baseline`。多个变体可以写成 `vllm-veomni-lowp-0diff`。
- 更换后端、代码补丁或构建环境时，单独建一套方案。仅启动参数不同时，在同一个清单中增加 `entrypoints`。
- 工具从 `manifest.yaml` 读取后端和变体。目录名只用于定位方案。
- 启动脚本和配置随所在仓库的补丁归档。没有改动的仓库只记录版本和文件树。

## 运行完整模板

使用 Python 3.10+ 和 Git，在仓库根目录运行以下命令。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

在新克隆的仓库中，复制整个模型目录即可使用原有工具。模板本身不计入 `tools/list.py` 的结果。

```bash
test -e models/demo || cp -R templates/demo models/demo
recipe=demo/vllm-veomni-lowp
python tools/list.py demo
python tools/setup.py "$recipe"
(cd "workspace/$recipe/verl" && sh examples/rl_recipe/train.sh)
```

示例从 GitHub 拉取三个固定提交，检查补丁和源码文件树，然后由上面的最后一行启动 CPU 训练。32 步后应输出 `{"steps": 32, "initial": 0.5, "final": 0.92041015625}`。示例使用标准库实现小型策略更新，无需权重或 GPU。容器命令、单步检查和验证范围见[示例说明](templates/demo/README.md)。

## 归档已有适配

### 1. 新建自己的方案

下面用 `my-model` 演示。只复制可编辑的文件，保留已有的模型 README。示例的 `patches/` 和 `lock.json` 只对应示例基线，自己的归档由导出工具生成。

```bash
recipe=my-model/vllm-veomni-lowp
template=templates/demo/vllm-veomni-lowp
mkdir -p models/my-model
cp -n templates/demo/README.md models/my-model/README.md
mkdir "models/$recipe" && cp "$template/manifest.yaml" "$template/Dockerfile" "$template/Dockerfile.dockerignore" "models/$recipe/"
```

将 [manifest.yaml](templates/demo/vllm-veomni-lowp/manifest.yaml) 中的 `model` 改为 `my-model`，填写自己的基线、后端和入口。同步改写模型 README 和 [Dockerfile](templates/demo/vllm-veomni-lowp/Dockerfile)。

| 字段 | 填写方式 |
| --- | --- |
| `model` | 与模型目录一致 |
| `rollout`、`training` | 分别引用 `repos` 下的推理和训练仓库名 |
| `variants` | 默认填 `[]`，也可以填 `[lowp, 0diff]` |
| `repos.<name>.url` | 不含凭据的 HTTPS 或 SSH 地址 |
| `repos.<name>.commit` | 修改前的上游基线，填写完整的 40 位小写 SHA，必须是当前 HEAD 或其祖先 |
| `entrypoints.<name>` | `repo` 指定工作目录，`command` 记录相对该目录的启动命令 |

基线到适配后代码之间的差异就是要保存的补丁。若适配已经提交，直接用适配后的 HEAD 作为基线会漏掉已提交的修改。先用 `git log --oneline` 核对分叉点，再用 `git rev-parse <基线引用>` 查完整 SHA。

示例镜像只运行 CPU 示例。迁移到 GPU 训练时请更换基础镜像并固定摘要，写入 Python 依赖、算子编译和安装步骤，替换 `RUN`、`ENTRYPOINT` 与 `CMD`。在模型 README 记录已验证的镜像摘要、权重版本、硬件和验证结果。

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

第一条从本地仓库读取基线，适合离线自测。第二条从清单中的上游地址获取基线，适合发布前检查。两者都在临时目录重建代码，核对补丁校验值和最终文件树，检查工作目录中是否有缺失或改动的跟踪文件，完成后清理临时目录。

验证范围是 Git 管理的源码和文件模式。Git LFS 实体、子模块内容、外部权重和依赖制品需要另行保存。镜像构建、训练和精度验证需在目标环境完成。

## 恢复已归档的方案

```bash
recipe=my-model/vllm-veomni-lowp
python tools/setup.py "$recipe"
```

默认恢复到 `workspace/<模型>/<方案>/`。源仓库停在指定基线，补丁保留在暂存区。工具只打印启动入口，不执行清单里的命令。目标目录已存在时会停止，可通过 `--output` 指定另一个新目录。

没有上游网络时，可以使用保留了基线提交的本地仓库。

```bash
python tools/setup.py "$recipe" --source /data/src --output /data/restored/my-model-lowp
```

构建镜像时，使用恢复后的源码目录作为构建上下文。下面的示例假设已完成 Dockerfile 适配。

```bash
docker build -f "models/$recipe/Dockerfile" -t my-model-rl:lowp "workspace/$recipe"
```

启动时进入对应仓库目录，按清单中的命令运行。保留归档提交或标签，便于日后找回同一版清单和补丁。上游可能不再提供旧提交，长期归档时建议另存可信源码镜像和已验证的容器镜像。

## 测试

```bash
python -m unittest discover -s tests -v
```

测试创建临时 Git 仓库，不访问模型仓库，也不需要 GPU 或 Docker。维护流程见 [AGENTS.md](AGENTS.md)。
