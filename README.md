# rl_recipe

把一次已经跑通的 RL 模型适配归档为一组 **Git 基线、补丁、Dockerfile 和启动入口**。每套方案独立恢复，适用于跨 verl、vLLM、FSDPTurbo、VeOmni 等仓库的改动。

本公开仓库提供多仓归档规范和[完整示例](templates/demo/README.md)。模板固定了三个公开仓库的真实提交，包含补丁、锁文件和容器启动入口。涉及内部代码时，请在有权限的私有副本中归档。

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
- 以 `manifest.yaml` 记录后端和变体，保持目录名与清单一致。
- 启动脚本和配置随所在仓库的补丁归档。没有改动的仓库只记录版本和文件树。

## 运行完整模板

按 [示例说明](templates/demo/README.md) 在新目录用 Git 获取三个固定提交、应用补丁并核对文件树。随后可以在 CPU 上执行 1 步检查和 32 步训练，无需权重或 GPU。示例直接读取 `templates/demo/`，不占用正式模型目录。

## 归档已有适配

### 1. 新建自己的方案

下面用 `my-model` 演示。只复制可编辑的文件，保留已有的模型 README。示例的 `patches/` 和 `lock.json` 只对应示例基线，请用自己的基线和源码快照生成归档。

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

### 2. 逐仓保存差异

以下示例假设当前方案是新归档。在仓库根目录设置 `recipe`、`src`，再为每个组件指定 `repo` 和清单中的基线 `base`。先核对未跟踪文件、未暂存改动和已暂存改动。只暂存需要归档的修改。若有无关改动，请使用独立工作树。

```bash
src=/data/src
repo=verl
base="填写清单中该组件的完整基线提交 ID"
git -C "$src/$repo" status --short --untracked-files=all
git -C "$src/$repo" merge-base --is-ancestor "$base" HEAD
git -C "$src/$repo" diff --cached --stat "$base" --
```

确认基线是 HEAD 或其祖先，且差异范围正确后，使用下面的命令生成单个组件的补丁。它包含基线之后已提交的改动和当前暂存区的改动。只对存在差异的组件执行导出，目标补丁文件必须尚不存在。

```bash
(
  set -eu
  mkdir -p "models/$recipe/patches"
  patch="models/$recipe/patches/$repo.patch"
  set -C
  git -C "$src/$repo" diff --cached --binary --full-index --no-renames \
      --no-ext-diff --no-textconv --no-color --src-prefix=a/ --dst-prefix=b/ \
      "$base" -- > "$patch"
  test -s "$patch"
  sha256sum "$patch"
)
```

按 [锁文件示例](templates/demo/vllm-veomni-lowp/patches/lock.json) 为每个仓库记录基线 `commit`、`git -C "$src/$repo" write-tree` 输出的 `tree` 和补丁的 `patch_sha256`。没有差异时保留基线和文件树，摘要填 `null`，不放空补丁。不要用文本编辑器改写补丁。

## 恢复与校验

在新的工作目录中，按清单为每个组件检出指定提交。可从上游或保留该提交的本地仓库获取基线。工作目录示例为 `workspace/$recipe/$repo`。参见 [Demo 的完整 Git 命令](templates/demo/README.md#恢复与启动)。

1. 核对清单和锁文件中的组件及基线，检查每个补丁的 SHA-256。
2. 对有差异的组件，在仓库根目录执行 `git -C "workspace/$recipe/$repo" apply --index "$PWD/models/$recipe/patches/$repo.patch"`。无改动的组件跳过此步。
3. 核对 `git -C "workspace/$recipe/$repo" write-tree` 与锁文件中的 `tree`，并用 `git -C "workspace/$recipe/$repo" diff --exit-code --` 检查工作区是否与暂存区一致。任一项不符时停止，保留现场。
4. 用恢复后的多仓目录作为镜像构建上下文。审核 `entrypoints` 后，进入各自指定的仓库执行启动命令。

```bash
docker build -f "models/$recipe/Dockerfile" -t my-model-rl:lowp "workspace/$recipe"
```

Git 文件树不包含外部模型权重、Git LFS 实体或子模块内部文件。长期保存时还需保留可用的基线、依赖制品和已验证镜像。源码校验、镜像构建、训练和精度验证应分别记录。

## 离线测试

使用 Python 3.10+ 和 Git。PyYAML 用于测试中读取清单。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

测试在临时目录检查示例清单、补丁摘要及 CPU 运行结果，无需下载上游模型仓库。完整基线和文件树需按示例另行验证。维护流程见 [AGENTS.md](AGENTS.md)。
