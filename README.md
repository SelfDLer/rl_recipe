# rl_recipe

这是一个给 RL 工程师和 Agent 共用的模型适配知识库。接手新模型时，先查相近方案的可复现条件、改动原因和失败记录，再验证基础 RL 和 MXFP8 训练。每条结论都应能追到具体版本、运行配置和证据。

| 想完成的事 | 从哪里开始 | 交付什么 |
| --- | --- | --- |
| 查找已有适配 | [模型索引与特性矩阵](models/README.md) | 参考方案、已验证范围、与目标的差异 |
| 让 Agent 适配下一个模型 | [任务单与验证流程](templates/README.md) · [仓库规范](AGENTS.md) | 新模型草稿、可复现步骤、未解决的问题 |
| 理解一次精度变更 | [Demo-1.0 的 base 与 lowp 对照](templates/Demo/Demo-1.0/README.md) | 从采样和更新代码定位变化，明确证据边界 |
| 归档已有实现 | [创建方案](#归档已有适配) · [恢复与校验](#恢复与校验) | 固定提交、补丁、镜像、入口与实验报告 |

公开仓库只存放允许公开的模板、测试和说明。CPU 示例用三个公开仓库演示归档流程。真实适配与受限材料请在获授权的环境维护。

## 所有新模型的验证顺序

按[统一验证规范](templates/README.md#基础-rl)和 [rl-v1 参数表](templates/validation.yaml)执行。先用 BF16 同步 GRPO 在 GSM8K 上做 2 步预检，再用 3 个种子各跑 100 步建立基线。低精档先切换 FFN 与 MoE 专家矩阵乘，按需再加入注意力投影。Rollout 始终使用 BF16。设备和并行布局按模型记录，同一模型做 A/B 时保持一致。

[功能与低精验收](templates/README.md#验收与回退)分别报告闭环、算子覆盖、任务质量和性能。CPU 教学示例只演示归档与精度改动的位置，不代表任何真实模型通过了验证。

## 目录约定

`models/` 中的模型方案与 `templates/Demo/` 中的 CPU 示例按 `<系列>/<模型>/<RL 框架>-<训练后端>-<推理后端>-<tag>/` 组织。每个方案目录互相独立且各自包含 `manifest.yaml`。

每套方案有实测记录后，单独管理 `results/<实验名>/<YYYYMMDD-rNN>/`。同一实验可以多次运行，每次保存独立报告和配置。参见 [base 实验记录](templates/Demo/Demo-1.0/verl-veomni-vllm-base/results/README.md) 和 [lowp 实验记录](templates/Demo/Demo-1.0/verl-veomni-vllm-lowp/results/README.md)。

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

- 每个方案目录固定带 `<tag>` 后缀。默认基础方案使用 `tag: base`，低精度训练方案可使用 `tag: lowp`。
- 更换框架、后端、Tag、代码补丁或构建环境时，单独建一套方案目录。仅改变节点数、并行参数或启动参数时，优先复用同一方案并在 `entrypoints` 或 `scripts/` 中扩展。
- 以 `manifest.yaml` 记录框架、后端、Tag 和已验证特性，保持目录名与清单一致。
- 已随上游补丁归档的启动脚本不重复保存，在 `entrypoints` 中注明所属仓库和命令；独立的安装、权重转换或训练入口放在 `scripts/`，外部路径由环境变量传入。没有改动的仓库只记录版本、文件树，`patch` 填 `null`。

## 运行完整模板

按 [CPU 示例说明](templates/Demo/Demo-1.0/README.md)（[base](templates/Demo/Demo-1.0/verl-veomni-vllm-base/README.md) / [lowp](templates/Demo/Demo-1.0/verl-veomni-vllm-lowp/README.md)）在新目录用 Git 获取三个固定提交、应用补丁并核对文件树。随后可以在 CPU 上执行 1 步检查和 32 步训练，无需权重或 GPU。示例直接读取 `templates/Demo/`，不占用正式模型目录。

## 归档已有适配

### 1. 新建自己的方案

使用与既有目录一致的系列和模型名，框架、后端和标签填写小写标识，不含路径分隔符。先按[适配流程](templates/README.md)选择参考方案。以下 Bash 命令从仓库根目录创建草稿。修改前六个变量即可用于其他模型或变体。已存在的方案会触发退出，模型共用说明只在缺失时创建。

```bash
family=Qwen
model=Qwen3-32B
framework=verl
training=fsdpturbo
rollout=sglang
tag=base
recipe="$family/$model/$framework-$training-$rollout-$tag"
(
  set -eu
  set -o pipefail
  root="models/$family/$model"
  target="models/$recipe"
  mkdir -p "$root"
  mkdir "$target"
  mkdir "$target/patches" "$target/scripts"
  cp -n templates/model.md "$root/README.md"
  cp templates/recipe.md "$target/README.md"
  touch "$target/scripts/.gitkeep"
  cp templates/Demo/Demo-1.0/verl-veomni-vllm-base/Dockerfile.dockerignore "$target/"
  printf '%s\n' 'ARG BASE_IMAGE' 'FROM ${BASE_IMAGE}' '# 补充经验证的依赖和安装步骤' > "$target/Dockerfile"
  printf '%s\n' '# 组件改动' '' '| 组件 | 问题与触发条件 | 改动位置和原因 | 验证与回退 |' '| --- | --- | --- | --- |' > "$target/patches/README.md"
  cat > "$target/manifest.yaml" <<EOF
model: "$model"
status: draft
framework: "$framework"
training: "$training"
rollout: "$rollout"
tag: "$tag"
features: []
repos:
EOF
  printf '%s\n' "$framework" "$training" "$rollout" | sort -u | while read -r repo; do
    printf '  "%s": {url: null, commit: null, patch: null}\n' "$repo"
  done >> "$target/manifest.yaml"
  echo 'entrypoints: {}' >> "$target/manifest.yaml"
)
```

按[模型说明模板](templates/model.md)与[方案说明模板](templates/recipe.md)填写标题、验证条件、改动原因和待办，在 [模型索引](models/README.md) 登记草稿。补齐实际依赖及镜像后再构建。首次实验复制本次所需的[报告和配置](templates/Demo/Demo-1.0/verl-veomni-vllm-base/results/_template/)，具体见[归档规则](templates/README.md#结果归档)。

| 字段 | 填写方式 |
| --- | --- |
| `model` | 与模型目录名一致（如 `GLM-5.4`） |
| `status` | 材料未齐填 `draft`，完成源码恢复、构建与训练验证且通过目标档标准验证后填 `verified` |
| `framework`、`training`、`rollout` | 分别引用 `repos` 下的 RL 框架、训练后端和推理后端键 |
| `tag` | 与目录末段一致，基础方案填 `base`，低精度变体可填 `lowp` |
| `features` | 已验证特性列表，默认填 `[]`，如 `[bf16, lowp]` |
| `repos.<name>.url` | 不含凭据的 HTTPS 或 SSH 地址 |
| `repos.<name>.commit` | 修改前的上游基线，填写完整的 40 位小写 SHA，必须是当前 HEAD 或其祖先 |
| `repos.<name>.patch` | 相对方案目录的补丁路径（如 `patches/verl.patch`）；无改动填 `null` |
| `entrypoints.<name>` | `repo` 指定工作目录，`command` 记录相对该目录的启动命令 |

基线到适配后代码之间的差异就是要保存的补丁。若适配已经提交，直接用适配后的 HEAD 作为基线会漏掉已提交的修改。先用 `git log --oneline` 核对分叉点，再用 `git rev-parse <基线引用>` 查完整 SHA。

草稿中的 `null` 表示信息待补。验证前固定基础镜像摘要，写明 Python 依赖、算子编译和安装步骤。在方案 README 记录已验证的镜像、权重、硬件和验证范围。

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

测试检查协议参数、实验配置和 `models/` 方案结构，并在临时目录离线运行 CPU 示例，无需下载上游模型仓库。完整基线和文件树需按示例另行验证。维护流程见 [AGENTS.md](AGENTS.md)。
