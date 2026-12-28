# rl_recipe

把一次已经跑通的 RL 模型适配归档为一组 **Git 基线、补丁、Dockerfile 和启动入口**。每套方案独立恢复，适用于跨 verl、slime、Megatron、FSDPTurbo、VeOmni、SGLang、vLLM 等仓库的改动。

本公开仓库提供 [模型索引](models/README.md) 和 [完整 CPU 示例](templates/Demo/Demo-1.0/README.md)（含 `base` 与 `lowp` 两套独立方案）。示例固定了三个公开仓库的真实提交，包含补丁、锁文件和容器启动入口。涉及内部代码时，请在有权限的私有副本中归档。

## 目录约定

`models/` 中的模型方案与 `templates/Demo/` 中的 CPU 示例按 `<系列>/<模型>/<RL 框架>-<训练后端>-<推理后端>-<tag>/` 组织。每个方案目录互相独立且各自包含 `manifest.yaml`。

每套方案单独管理 `results/<实验名>/<YYYYMMDD-rNN>/`。同一实验可以多次运行，每次保存独立报告和配置。参见 [base 实验记录](templates/Demo/Demo-1.0/verl-veomni-vllm-base/results/README.md) 和 [lowp 实验记录](templates/Demo/Demo-1.0/verl-veomni-vllm-lowp/results/README.md)。

```text
models/
├── README.md
└── GLM/
    └── GLM-5.4/
        ├── README.md                         # 模型信息与后端选择
        └── verl-fsdpturbo-sglang-base/
            ├── README.md                     # 环境、运行条件、启动与验证结果
            ├── manifest.yaml                 # 组件来源、基线、补丁和入口
            ├── Dockerfile                    # 镜像构建文件
            ├── Dockerfile.dockerignore       # 构建上下文排除规则（归档时补齐）
            ├── patches/
            │   ├── README.md                 # 组件补丁说明
            │   ├── lock.json                 # 归档验收时记录的基线、文件树与补丁摘要
            │   └── <repo>.patch              # 各改动仓库的二进制兼容补丁
            └── scripts/                      # 独立的安装、权重转换或训练启动脚本
```

- 每个方案目录固定带 `<tag>` 后缀；默认基础方案使用 `tag: base`，其余按实际定位命名（如 `lowp`、`lowp-0diff`）。
- 更换框架、后端、Tag、代码补丁或构建环境时，单独建一套方案目录。仅改变节点数、并行参数或启动参数时，优先复用同一方案并在 `entrypoints` 或 `scripts/` 中扩展。
- 以 `manifest.yaml` 记录框架、后端、Tag 和已验证特性，保持目录名与清单一致。
- 已随上游补丁归档的启动脚本不重复保存，在 `entrypoints` 中注明所属仓库和命令；独立的安装、权重转换或训练入口放在 `scripts/`，外部路径由环境变量传入。没有改动的仓库只记录版本、文件树，`patch` 填 `null`。

## 运行完整模板

按 [CPU 示例说明](templates/Demo/Demo-1.0/README.md)（[base](templates/Demo/Demo-1.0/verl-veomni-vllm-base/README.md) / [lowp](templates/Demo/Demo-1.0/verl-veomni-vllm-lowp/README.md)）在新目录用 Git 获取三个固定提交、应用补丁并核对文件树。随后可以在 CPU 上执行 1 步检查和 32 步训练，无需权重或 GPU。示例直接读取 `templates/Demo/`，不占用正式模型目录。

## 归档已有适配

### 1. 新建自己的方案

下面以 `Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base` 演示。只复制可编辑文件，保留已有的模型 README；不要复制 `templates/Demo/` 中的示例补丁或锁文件。

```bash
family=Qwen
model=Qwen3-32B
recipe="$family/$model/verl-fsdpturbo-sglang-base"
demo=templates/Demo/Demo-1.0/verl-veomni-vllm-base
mkdir -p "models/$family/$model" "models/$recipe/patches" "models/$recipe/scripts"
cp -n templates/Demo/Demo-1.0/README.md "models/$family/$model/README.md"
cp "$demo/README.md" "$demo/manifest.yaml" "$demo/Dockerfile" "$demo/Dockerfile.dockerignore" "models/$recipe/"
cp "$demo/patches/README.md" "models/$recipe/patches/"
touch "models/$recipe/scripts/.gitkeep"
```

按实际模型改写模型 README、方案 README、[manifest.yaml](templates/Demo/Demo-1.0/verl-veomni-vllm-base/manifest.yaml)、[Dockerfile](templates/Demo/Demo-1.0/verl-veomni-vllm-base/Dockerfile) 与 `patches/README.md`，并在 [models/README.md](models/README.md) 中登记索引。移除示例中的结果链接，有实测记录后再链接到本方案的 `results/README.md`。

| 字段 | 填写方式 |
| --- | --- |
| `model` | 与模型目录名一致（如 `GLM-5.4`） |
| `status` | 材料未齐填 `draft`，完成源码恢复、构建与训练验证后改为 `verified` |
| `framework`、`training`、`rollout` | 分别引用 `repos` 下的 RL 框架、训练后端和推理后端键 |
| `tag` | 方案标签，与目录末段一致；基础方案填 `base`，其余如 `lowp`、`lowp-0diff` |
| `features` | 已验证特性列表，默认填 `[]`，如 `[bf16, lowp]` |
| `repos.<name>.url` | 不含凭据的 HTTPS 或 SSH 地址 |
| `repos.<name>.commit` | 修改前的上游基线，填写完整的 40 位小写 SHA，必须是当前 HEAD 或其祖先 |
| `repos.<name>.patch` | 相对方案目录的补丁路径（如 `patches/verl.patch`）；无改动填 `null` |
| `entrypoints.<name>` | `repo` 指定工作目录，`command` 记录相对该目录的启动命令 |

基线到适配后代码之间的差异就是要保存的补丁。若适配已经提交，直接用适配后的 HEAD 作为基线会漏掉已提交的修改。先用 `git log --oneline` 核对分叉点，再用 `git rev-parse <基线引用>` 查完整 SHA。

示例镜像只运行 CPU 示例。迁移到 GPU / NPU 训练时请更换基础镜像并固定摘要，写入 Python 依赖、算子编译和安装步骤，在方案 README 记录已验证的镜像摘要、权重版本、硬件和验证结果。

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

按 [锁文件示例](templates/Demo/Demo-1.0/verl-veomni-vllm-lowp/patches/lock.json) 为每个仓库记录基线 `commit`、`git -C "$src/$repo" write-tree` 输出的 `tree` 和补丁的 `patch_sha256`，同时更新 `manifest.yaml` 中对应组件的 `patch` 路径。没有差异时保留基线和文件树，摘要与 `patch` 均填 `null`，不放空补丁。不要用文本编辑器改写补丁。

## 恢复与校验

在新的工作目录中，按清单为每个组件检出指定提交。可从上游或保留该提交的本地仓库获取基线。工作目录示例为 `workspace/$recipe/$repo`。参见 [Demo 的完整 Git 命令](templates/Demo/Demo-1.0/verl-veomni-vllm-lowp/README.md#恢复与启动)。

1. 核对清单和锁文件中的组件及基线，检查每个补丁的 SHA-256。
2. 对有差异的组件，在仓库根目录执行 `git -C "workspace/$recipe/$repo" apply --index "$PWD/models/$recipe/patches/$repo.patch"`。无改动的组件跳过此步。
3. 核对 `git -C "workspace/$recipe/$repo" write-tree` 与锁文件中的 `tree`，并用 `git -C "workspace/$recipe/$repo" diff --exit-code --` 检查工作区是否与暂存区一致。任一项不符时停止，保留现场。
4. 用恢复后的多仓目录作为镜像构建上下文。审核 `entrypoints` 与 `scripts/` 后，进入各自指定的仓库执行启动命令。

```bash
docker build -f "models/$recipe/Dockerfile" -t my-model-rl:latest "workspace/$recipe"
```

Git 文件树不包含外部模型权重、Git LFS 实体或子模块内部文件。长期保存时还需保留可用的基线、依赖制品和已验证镜像。源码校验、镜像构建、训练和精度验证应分别记录。

## 离线测试

使用 Python 3.10+ 和 Git。PyYAML 用于测试中读取清单。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

测试在临时目录检查示例清单及现有 `models/` 结构一致性，并离线运行 CPU 示例，无需下载上游模型仓库。完整基线和文件树需按示例另行验证。维护流程见 [AGENTS.md](AGENTS.md)。
