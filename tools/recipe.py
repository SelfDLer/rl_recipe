"""Unified CLI for Ascend NPU RL recipe archiving, restoration, indexing, and checks.

Supports both patched recipes (upstream commit + binary patches + lock.json) and
0-patch recipes (all adaptations merged upstream; only commits, NPU env, scripts,
Dockerfile, and validation records are archived).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median
from typing import Any

import yaml

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

FAMILY_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}$")
DOCKER_PINNED_FROM_RE = re.compile(r"^\s*FROM\s+\S+@sha256:[0-9a-f]{64}(?:\s+AS\s+\S+)?\s*$", re.IGNORECASE)
RUN_ID_RE = re.compile(r"^[0-9]{8}-r[0-9]{2,}$")
URL_CRED_RE = re.compile(r"https?://[^/\s:@]+:[^/\s:@]+@")
ALLOWED_URL_RE = re.compile(r"^(?:https://|git@|ssh://)\S+$")

MANIFEST_KEYS = {
    "model",
    "status",
    "framework",
    "training",
    "rollout",
    "tag",
    "features",
    "env",
    "repos",
    "entrypoints",
}
ENV_KEYS = {"image", "npu", "cann", "driver", "torch", "torch_npu"}
REPO_KEYS = {"url", "commit", "patch"}
VALID_STATUSES = {"draft", "verified"}
VALID_PROTOCOLS = {"custom", "rl-v1"}
VALID_VERDICTS = {"pass", "fail", "unverified"}

MODEL_HEADINGS = ["方案列表", "模型共用约定", "已知问题与迁移提示"]
RECIPE_HEADINGS = ["环境与运行条件", "源码与补丁说明", "复现步骤", "验证结论", "已知限制与回退"]
RUN_HEADINGS = ["实验目的与对照", "关键指标与结论", "复现与问题记录"]

FEATURE_COLUMNS = [
    ("bf16", "BF16"),
    ("mxfp8", "MXFP8"),
    ("zero-diff", "Zero Diff"),
    ("mtp", "MTP"),
    ("eplb", "EPLB"),
    ("lora", "LoRA"),
]

VERIFIED_FORBIDDEN_MARKERS = [
    "TODO",
    "TBD",
    "待确认",
    "待补充",
    "待补",
    "<FAMILY>",
    "<MODEL>",
    "<FRAMEWORK>",
    "<TRAINING>",
    "<ROLLOUT>",
    "<TAG>",
    "<RECIPE>",
    "<BASE_IMAGE",
]

SANITIZE_PATTERNS = [
    ("硬编码宿主机路径", re.compile(r"(?:^|[\s'\"(=])(?:/root/|/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\)")),
    ("URL 中包含凭据", URL_CRED_RE),
    ("疑似私钥或访问令牌", re.compile(r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")),
    ("疑似内网 IP 地址", re.compile(r"(?:https?://|@|\b)(?:192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?::\d+)?\b|https?://10\.\d{1,3}\.\d{1,3}\.\d{1,3}(?::\d+)?\b")),
]

PROTECTED_FRAMEWORK_PREFIXES = (
    "tools/",
    "tests/",
    "templates/",
    ".github/",
)
PROTECTED_FRAMEWORK_FILES = {
    "AGENTS.md",
    "pyproject.toml",
    ".gitattributes",
    ".gitignore",
    ".editorconfig",
}

MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


class RecipeError(RuntimeError):
    """Domain error with a concise user-facing diagnostic message."""


def run_git(repo: Path, *args: str, text: bool = True, check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["git", "-C", str(repo), *args]
    proc = subprocess.run(cmd, capture_output=True, text=text)
    if check and proc.returncode != 0:
        stderr = proc.stderr if text else proc.stderr.decode("utf-8", errors="replace")
        raise RecipeError(f"git 命令失败 ({' '.join(cmd)}): {stderr.strip()}")
    return proc


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_bytes())
    except yaml.YAMLError as exc:
        raise RecipeError(f"YAML 解析失败 ({path}): {exc}") from exc


def write_text_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    if normalized and not normalized.endswith("\n"):
        normalized += "\n"
    path.write_bytes(normalized.encode("utf-8"))


def dump_manifest(data: dict[str, Any]) -> str:
    ordered: dict[str, Any] = {}
    for key in (
        "model",
        "status",
        "framework",
        "training",
        "rollout",
        "tag",
        "features",
        "env",
        "repos",
        "entrypoints",
    ):
        if key in data:
            ordered[key] = data[key]
    return yaml.safe_dump(ordered, allow_unicode=True, sort_keys=False, default_flow_style=False)


def parse_recipe_id(
    recipe_id: str,
    framework: str | None = None,
    training: str | None = None,
    rollout: str | None = None,
    tag: str | None = None,
) -> tuple[str, str, str, str, str, str, str]:
    normalized = recipe_id.strip().strip("/")
    if normalized.startswith("models/"):
        normalized = normalized[len("models/") :]
    parts = normalized.split("/")
    if len(parts) != 3:
        raise RecipeError(
            f"方案 ID 格式错误: '{recipe_id}'，应为 <family>/<model>/<framework>-<training>-<rollout>-<tag>"
        )
    family, model, recipe_dir = parts
    if not FAMILY_MODEL_RE.match(family):
        raise RecipeError(f"无效的 family 名称: '{family}'")
    if not FAMILY_MODEL_RE.match(model):
        raise RecipeError(f"无效的 model 名称: '{model}'")

    if all(v is not None for v in (framework, training, rollout, tag)):
        fw, tr, ro, tg = framework, training, rollout, tag
    else:
        seg = recipe_dir.split("-", 3)
        if len(seg) != 4:
            raise RecipeError(
                f"方案目录名 '{recipe_dir}' 须为 <framework>-<training>-<rollout>-<tag>（四段连字符分隔）"
            )
        fw, tr, ro, tg = (
            framework or seg[0],
            training or seg[1],
            rollout or seg[2],
            tag or seg[3],
        )

    for label, val in (("framework", fw), ("training", tr), ("rollout", ro), ("tag", tg)):
        if not TOKEN_RE.match(val):
            raise RecipeError(f"无效的 {label} 标识 '{val}'，须匹配 {TOKEN_RE.pattern}")

    expected_dir = f"{fw}-{tr}-{ro}-{tg}"
    if recipe_dir != expected_dir:
        raise RecipeError(f"方案目录名 '{recipe_dir}' 与组件标识 '{expected_dir}' 不一致")

    return family, model, recipe_dir, fw, tr, ro, tg


def render_placeholders(text: str, mapping: dict[str, str]) -> str:
    for key, value in mapping.items():
        text = text.replace(key, value)
    return text


def extract_h2_headings(markdown_text: str) -> list[str]:
    headings: list[str] = []
    in_fence = False
    fence_char = ""
    for line in markdown_text.splitlines():
        stripped = line.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_char = stripped[:3]
            continue
        if in_fence:
            if stripped.startswith(fence_char):
                in_fence = False
            continue
        if line.startswith("## "):
            headings.append(line[3:].strip())
    return headings


def extract_markdown_links(markdown_text: str) -> list[str]:
    links: list[str] = []
    in_fence = False
    fence_char = ""
    for line in markdown_text.splitlines():
        stripped = line.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_char = stripped[:3]
            continue
        if in_fence:
            if stripped.startswith(fence_char):
                in_fence = False
            continue
        # Remove inline code spans so code examples do not get parsed as links.
        cleaned = re.sub(r"`[^`]*`", "", line)
        for match in MARKDOWN_LINK_RE.finditer(cleaned):
            links.append(match.group(1))
    return links


def strip_fenced_blocks(markdown_text: str) -> str:
    lines: list[str] = []
    in_fence = False
    fence_char = ""
    for line in markdown_text.splitlines():
        stripped = line.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_char = stripped[:3]
            continue
        if in_fence:
            if stripped.startswith(fence_char):
                in_fence = False
            continue
        lines.append(line)
    return "\n".join(lines)


def try_git_head(root: Path) -> str | None:
    proc = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    if proc.returncode == 0:
        sha = proc.stdout.strip()
        if SHA40_RE.match(sha):
            return sha
    return None


def append_model_readme_row(model_readme: Path, recipe_dir: str, tag: str, patch_mode: str) -> None:
    text = model_readme.read_text(encoding="utf-8")
    if f"({recipe_dir}/README.md)" in text:
        return
    row = f"| [{recipe_dir}]({recipe_dir}/README.md) | `{tag}` | draft | {patch_mode} | [manifest.yaml]({recipe_dir}/manifest.yaml) | 待补充 |"
    lines = text.splitlines()
    out: list[str] = []
    inserted = False
    in_section = False
    last_table_idx = -1
    for idx, line in enumerate(lines):
        if line.startswith("## "):
            if in_section and last_table_idx != -1 and not inserted:
                out.insert(last_table_idx + 1, row)
                inserted = True
            in_section = line.strip() == "## 方案列表"
        out.append(line)
        if in_section and line.startswith("|"):
            last_table_idx = len(out) - 1
    if in_section and last_table_idx != -1 and not inserted:
        out.insert(last_table_idx + 1, row)
        inserted = True
    if inserted:
        write_text_lf(model_readme, "\n".join(out))


def cmd_init(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    template_model_dir = root / "templates" / "_family" / "_model"
    template_recipe_dir = template_model_dir / "framework-training-rollout-tag"
    if not template_recipe_dir.is_dir():
        raise RecipeError(f"缺少模板目录: {template_recipe_dir}")

    family, model, recipe_dir, fw, tr, ro, tg = parse_recipe_id(
        args.recipe,
        framework=args.framework,
        training=args.training,
        rollout=args.rollout,
        tag=args.tag,
    )
    recipe_rel = f"{family}/{model}/{recipe_dir}"
    model_dir = root / "models" / family / model
    target_dir = model_dir / recipe_dir
    if target_dir.exists():
        raise RecipeError(f"方案目录已存在，禁止覆盖: {target_dir}")

    patch_mode = "0-patch（纯上游）" if args.no_patches else "待确认"
    placeholders = {
        "<FAMILY>": family,
        "<MODEL>": model,
        "<FRAMEWORK>": fw,
        "<TRAINING>": tr,
        "<ROLLOUT>": ro,
        "<TAG>": tg,
        "<RECIPE>": recipe_rel,
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    model_readme = model_dir / "README.md"
    if not model_readme.exists():
        content = render_placeholders((template_model_dir / "README.md").read_text(encoding="utf-8"), placeholders)
        content = content.replace("| 待确认 | [manifest.yaml]", f"| {patch_mode} | [manifest.yaml]")
        write_text_lf(model_readme, content)
    else:
        append_model_readme_row(model_readme, recipe_dir, tg, patch_mode)

    target_dir.mkdir(parents=True)
    (target_dir / "scripts").mkdir()

    # Copy standard recipe files from templates/ (excluding results/ until an experiment is created).
    for rel_file in ("Dockerfile", "Dockerfile.dockerignore", "README.md", "scripts/train.sh"):
        src = template_recipe_dir / rel_file
        rendered = render_placeholders(src.read_text(encoding="utf-8"), placeholders)
        if rel_file == "README.md" and args.no_patches:
            rendered = rendered.replace(
                "补丁状态：待确认（0-patch 纯上游归档，或见 [`patches/README.md`](patches/README.md)）。",
                "补丁状态：0-patch（全部改动已合入上游基线提交，无需本地补丁）。",
            )
        write_text_lf(target_dir / rel_file, rendered)

    if not args.no_patches:
        (target_dir / "patches").mkdir()
        patches_readme = render_placeholders(
            (template_recipe_dir / "patches" / "README.md").read_text(encoding="utf-8"), placeholders
        )
        write_text_lf(target_dir / "patches" / "README.md", patches_readme)

    # Build deduplicated manifest.yaml preserving key order.
    repos: dict[str, dict[str, Any]] = {}
    for repo_key in (fw, tr, ro):
        if repo_key not in repos:
            repos[repo_key] = {"url": None, "commit": None, "patch": None}
    manifest_data = {
        "model": model,
        "status": "draft",
        "framework": fw,
        "training": tr,
        "rollout": ro,
        "tag": tg,
        "features": [],
        "env": {
            "image": None,
            "npu": None,
            "cann": None,
            "driver": None,
            "torch": None,
            "torch_npu": None,
        },
        "repos": repos,
        "entrypoints": {},
    }
    write_text_lf(target_dir / "manifest.yaml", dump_manifest(manifest_data))

    # Automatically keep models/README.md in sync.
    write_text_lf(root / "models" / "README.md", render_index(root))
    print(f"已初始化方案: models/{recipe_rel}")
    return 0


def next_run_id(exp_dir: Path, date_str: str) -> str:
    idx = 1
    while (exp_dir / f"{date_str}-r{idx:02d}").exists():
        idx += 1
    return f"{date_str}-r{idx:02d}"


def cmd_new_run(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    family, model, recipe_dir, _, _, _, tg = parse_recipe_id(args.recipe)
    recipe_rel = f"{family}/{model}/{recipe_dir}"
    recipe_path = root / "models" / recipe_rel
    if not (recipe_path / "manifest.yaml").is_file():
        raise RecipeError(f"方案不存在或缺少 manifest.yaml: models/{recipe_rel}")

    exp_name = args.experiment.strip()
    if not TOKEN_RE.match(exp_name):
        raise RecipeError(f"无效的实验名 '{exp_name}'，须匹配 {TOKEN_RE.pattern}")

    today = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    results_dir = recipe_path / "results"
    exp_dir = results_dir / exp_name
    run_id = args.run_id or next_run_id(exp_dir, today)
    if not RUN_ID_RE.match(run_id):
        raise RecipeError(f"无效的 run_id '{run_id}'，应为 YYYYMMDD-rNN（如 20261229-r01）")

    run_dir = exp_dir / run_id
    if run_dir.exists():
        raise RecipeError(f"实验运行目录已存在: {run_dir}")

    template_results = root / "templates" / "_family" / "_model" / "framework-training-rollout-tag" / "results"
    template_run = template_results / "_experiment" / "YYYYMMDD-r01"

    placeholders = {
        "<MODEL>": model,
        "<TAG>": tg,
        "<RECIPE>": recipe_rel,
        "<EXPERIMENT_NAME>": exp_name,
        "<RUN_ID>": run_id,
        "<PROTOCOL>": args.protocol,
        "<PROFILE>": args.profile,
        "<PHASE>": args.phase,
        "<DATE>": f"{run_id[:4]}-{run_id[4:6]}-{run_id[6:8]}",
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    results_readme = results_dir / "README.md"
    if not results_readme.exists():
        content = render_placeholders((template_results / "README.md").read_text(encoding="utf-8"), placeholders)
        write_text_lf(results_readme, content)

    run_dir.mkdir(parents=True)
    readme_text = render_placeholders((template_run / "README.md").read_text(encoding="utf-8"), placeholders)
    write_text_lf(run_dir / "README.md", readme_text)

    cfg_text = render_placeholders((template_run / "config.yaml").read_text(encoding="utf-8"), placeholders)
    cfg = yaml.safe_load(cfg_text)
    cfg["recipe_commit"] = try_git_head(root)
    if args.protocol == "rl-v1":
        rules = load_yaml(root / "templates" / "protocols" / "rl-v1.yaml")
        phase_rules = rules["phases"][args.phase]
        cfg["training"]["dataset"] = rules["workload"]["dataset"]
        cfg["training"]["dataset_revision"] = rules["workload"]["revision"]
        cfg["training"]["reward_version"] = rules["workload"]["scorer"]
        cfg["training"]["seeds"] = list(phase_rules["seeds"])
        cfg["training"]["steps"] = phase_rules["steps"]
        cfg["evaluation"]["dataset_revision"] = rules["workload"]["revision"]
        cfg["evaluation"]["scorer_version"] = rules["workload"]["scorer"]
        if args.phase == "standard":
            cfg["evaluation"]["sample_count"] = phase_rules["eval_size"]
            cfg["evaluation"]["checkpoint_steps"] = list(phase_rules["evaluate_at"])
            cfg["evaluation"]["primary_metric"] = phase_rules["metric"]
            cfg["measurement"]["first_step"] = phase_rules["timing_steps_inclusive"][0]
            cfg["measurement"]["last_step"] = phase_rules["timing_steps_inclusive"][1]
    write_text_lf(run_dir / "config.yaml", yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

    # Update results/README.md index table.
    rel_readme = f"{exp_name}/{run_id}/README.md"
    rel_cfg = f"{exp_name}/{run_id}/config.yaml"
    new_row = f"| {exp_name} | `{run_id}` | `{args.protocol}` | `{args.profile}` / `{args.phase}` | `unverified` | 待补充 | [报告]({rel_readme}) | [配置]({rel_cfg}) |"
    index_lines = results_readme.read_text(encoding="utf-8").splitlines()
    filtered = [line for line in index_lines if not line.startswith("| 暂无记录 |")]
    filtered.append(new_row)
    write_text_lf(results_readme, "\n".join(filtered))

    print(f"已创建实验记录: models/{recipe_rel}/results/{exp_name}/{run_id}")
    return 0


def ensure_clean_unstaged(repo_dir: Path, name: str) -> None:
    status = run_git(repo_dir, "status", "--porcelain", "--untracked-files=all").stdout
    problems: list[str] = []
    for line in status.splitlines():
        if not line:
            continue
        if line.startswith("??"):
            problems.append(line)
        elif len(line) >= 2 and line[1] != " ":
            problems.append(line)
    if problems:
        preview = "; ".join(problems[:5])
        raise RecipeError(
            f"源仓库 '{name}' 存在未暂存或未跟踪改动，请先核对并仅暂存需归档的文件: {preview}"
        )


def cmd_snapshot(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    family, model, recipe_dir, _, _, _, _ = parse_recipe_id(args.recipe)
    recipe_rel = f"{family}/{model}/{recipe_dir}"
    recipe_path = root / "models" / recipe_rel
    manifest_path = recipe_path / "manifest.yaml"
    if not manifest_path.is_file():
        raise RecipeError(f"方案清单不存在: {manifest_path}")

    src_root = Path(args.src).resolve()
    manifest = load_yaml(manifest_path)
    repos = manifest.get("repos")
    if not isinstance(repos, dict) or not repos:
        raise RecipeError(f"manifest.yaml 中 repos 为空或格式错误: {manifest_path}")

    patches_dir = recipe_path / "patches"
    lock_data: dict[str, dict[str, Any]] = {}
    staged_patches: dict[str, bytes | None] = {}
    any_patch = False

    # Phase 1: Validate every repository and collect patches in memory before writing anything.
    for repo_name, spec in repos.items():
        if not isinstance(spec, dict):
            raise RecipeError(f"repos.{repo_name} 格式错误")
        base_commit = spec.get("commit")
        if not isinstance(base_commit, str) or not SHA40_RE.match(base_commit):
            raise RecipeError(f"repos.{repo_name}.commit 必须是 40 位小写十六进制 SHA，当前值: {base_commit!r}")

        repo_src = src_root / repo_name
        if not repo_src.is_dir():
            raise RecipeError(f"缺少源仓库目录: {repo_src}")

        anc = run_git(repo_src, "merge-base", "--is-ancestor", base_commit, "HEAD", check=False)
        if anc.returncode != 0:
            raise RecipeError(f"源仓库 '{repo_name}' 中基线提交 {base_commit} 不是当前 HEAD 的祖先")

        ensure_clean_unstaged(repo_src, repo_name)
        tree_sha = run_git(repo_src, "write-tree").stdout.strip()
        if not SHA40_RE.match(tree_sha):
            raise RecipeError(f"无法获取源仓库 '{repo_name}' 的有效 write-tree: {tree_sha!r}")

        diff_proc = run_git(
            repo_src,
            "diff",
            "--cached",
            "--binary",
            "--full-index",
            "--no-renames",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            base_commit,
            "--",
            text=False,
        )
        patch_bytes: bytes = diff_proc.stdout
        patch_file = patches_dir / f"{repo_name}.patch"

        if patch_bytes:
            any_patch = True
            if patch_file.exists() and not args.allow_overwrite:
                raise RecipeError(f"补丁文件已存在（如需更新请加 --allow-overwrite）: {patch_file}")
            staged_patches[repo_name] = patch_bytes
            lock_data[repo_name] = {
                "commit": base_commit,
                "tree": tree_sha,
                "patch_sha256": sha256_bytes(patch_bytes),
            }
        else:
            if patch_file.exists() and not args.allow_overwrite:
                raise RecipeError(
                    f"源仓库 '{repo_name}' 当前无差异，但旧补丁仍存在（加 --allow-overwrite 可清理）: {patch_file}"
                )
            staged_patches[repo_name] = None
            lock_data[repo_name] = {
                "commit": base_commit,
                "tree": tree_sha,
                "patch_sha256": None,
            }

    # Phase 2: All repos validated; apply filesystem changes atomically.
    for repo_name, patch_bytes in staged_patches.items():
        patch_file = patches_dir / f"{repo_name}.patch"
        if patch_bytes is not None:
            patches_dir.mkdir(parents=True, exist_ok=True)
            patch_file.write_bytes(patch_bytes)
            repos[repo_name]["patch"] = f"patches/{repo_name}.patch"
        else:
            if patch_file.exists():
                patch_file.unlink()
            repos[repo_name]["patch"] = None

    if any_patch:
        patches_readme = patches_dir / "README.md"
        if not patches_readme.exists():
            tpl = root / "templates" / "_family" / "_model" / "framework-training-rollout-tag" / "patches" / "README.md"
            write_text_lf(patches_readme, tpl.read_text(encoding="utf-8"))
        write_text_lf(patches_dir / "lock.json", json.dumps(lock_data, indent=2, ensure_ascii=False))
    elif args.prune_empty_patches:
        if patches_dir.exists():
            shutil.rmtree(patches_dir)
    else:
        patches_dir.mkdir(parents=True, exist_ok=True)
        patches_readme = patches_dir / "README.md"
        if not patches_readme.exists():
            tpl = root / "templates" / "_family" / "_model" / "framework-training-rollout-tag" / "patches" / "README.md"
            write_text_lf(patches_readme, tpl.read_text(encoding="utf-8"))
        write_text_lf(patches_dir / "lock.json", json.dumps(lock_data, indent=2, ensure_ascii=False))

    write_text_lf(manifest_path, dump_manifest(manifest))
    write_text_lf(root / "models" / "README.md", render_index(root))

    patch_count = sum(1 for item in lock_data.values() if item["patch_sha256"] is not None)
    print(f"已完成快照: models/{recipe_rel}（共 {len(lock_data)} 个仓库，{patch_count} 个补丁）")
    return 0


def fetch_commit(target_dir: Path, source: str, commit: str) -> None:
    run_git(target_dir, "remote", "add", "origin", source)
    shallow = run_git(target_dir, "fetch", "--no-tags", "--depth=1", "origin", commit, check=False)
    if shallow.returncode != 0:
        full = run_git(target_dir, "fetch", "--no-tags", "origin", check=False)
        if full.returncode != 0:
            local_path = Path(source)
            if local_path.is_dir():
                # Pure native git object transfer fallback for restricted/offline local repos.
                pack = subprocess.run(
                    ["git", "-C", str(local_path), "pack-objects", "-q", "--revs", "--stdout"],
                    input=f"{commit}\n".encode("ascii"),
                    capture_output=True,
                )
                if pack.returncode != 0:
                    err = pack.stderr.decode("utf-8", errors="replace").strip()
                    raise RecipeError(f"从本地仓库打包提交 {commit} 失败 ({local_path}): {err}")
                unpack = subprocess.run(
                    ["git", "-C", str(target_dir), "unpack-objects", "-q"],
                    input=pack.stdout,
                    capture_output=True,
                )
                if unpack.returncode != 0:
                    err = unpack.stderr.decode("utf-8", errors="replace").strip()
                    raise RecipeError(f"解包提交 {commit} 失败: {err}")
            else:
                raise RecipeError(f"拉取远端提交失败 ({source} @ {commit}): {full.stderr.strip()}")
    run_git(target_dir, "checkout", "-q", "--detach", commit)


def cmd_restore(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    family, model, recipe_dir, _, _, _, _ = parse_recipe_id(args.recipe)
    recipe_rel = f"{family}/{model}/{recipe_dir}"
    recipe_path = root / "models" / recipe_rel
    manifest_path = recipe_path / "manifest.yaml"
    if not manifest_path.is_file():
        raise RecipeError(f"方案清单不存在: {manifest_path}")

    out_dir = Path(args.out).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RecipeError(f"目标输出目录非空，请选择全新目录: {out_dir}")

    manifest = load_yaml(manifest_path)
    repos = manifest.get("repos")
    if not isinstance(repos, dict) or not repos:
        raise RecipeError(f"manifest.yaml 中 repos 为空或格式错误: {manifest_path}")

    has_patches = any(spec.get("patch") is not None for spec in repos.values())
    lock_path = recipe_path / "patches" / "lock.json"
    lock_data: dict[str, Any] | None = None
    if lock_path.is_file():
        lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
        if set(lock_data) != set(repos):
            raise RecipeError(f"lock.json 仓库集合与 manifest.yaml 不一致: {lock_path}")
    elif has_patches:
        raise RecipeError(f"方案包含补丁，但缺少锁文件: {lock_path}")

    local_src = Path(args.local_src).resolve() if args.local_src else None
    out_dir.mkdir(parents=True, exist_ok=True)

    for repo_name, spec in repos.items():
        commit = spec.get("commit")
        url = spec.get("url")
        patch_rel = spec.get("patch")
        if not isinstance(commit, str) or not SHA40_RE.match(commit):
            raise RecipeError(f"repos.{repo_name}.commit 无效: {commit!r}")

        if lock_data is not None:
            lock_entry = lock_data[repo_name]
            if lock_entry.get("commit") != commit:
                raise RecipeError(f"repos.{repo_name} 基线提交与 lock.json 不一致")
        else:
            lock_entry = None

        source: str | None = None
        if local_src is not None and (local_src / repo_name).is_dir():
            source = str(local_src / repo_name)
        elif isinstance(url, str) and url.strip():
            source = url.strip()
        if not source:
            raise RecipeError(f"repos.{repo_name} 既无有效 url，也未在 --local-src 中找到本地仓库")

        repo_out = out_dir / repo_name
        repo_out.mkdir(parents=True)
        run_git(repo_out, "init", "-q")
        run_git(repo_out, "config", "core.autocrlf", "false")
        run_git(repo_out, "config", "core.longpaths", "true")
        fetch_commit(repo_out, source, commit)

        if patch_rel is not None:
            patch_file = recipe_path / patch_rel
            if not patch_file.is_file():
                raise RecipeError(f"补丁文件缺失: {patch_file}")
            actual_sha = sha256_file(patch_file)
            expected_sha = lock_entry["patch_sha256"] if lock_entry else None
            if actual_sha != expected_sha:
                raise RecipeError(
                    f"补丁 SHA-256 校验失败 ({patch_file}): 实际 {actual_sha} != 锁定 {expected_sha}"
                )
            run_git(repo_out, "apply", "--index", str(patch_file))

        actual_tree = run_git(repo_out, "write-tree").stdout.strip()
        if lock_entry is not None:
            expected_tree = lock_entry.get("tree")
            if actual_tree != expected_tree:
                raise RecipeError(
                    f"仓库 '{repo_name}' 恢复后文件树不匹配: 实际 {actual_tree} != 锁定 {expected_tree}"
                )

        diff_check = run_git(repo_out, "diff", "--quiet", "--", check=False)
        if diff_check.returncode != 0:
            raise RecipeError(f"仓库 '{repo_name}' 恢复后工作区与暂存区不一致")

    mode_label = "0-patch 纯上游" if not has_patches else "含补丁"
    print(f"恢复与校验通过 ({mode_label}): {out_dir}")
    return 0


def render_index(root: Path) -> str:
    models_root = root / "models"
    manifests = sorted(models_root.glob("*/*/*/manifest.yaml"))
    rows: list[tuple[str, str, str, dict[str, Any]]] = []
    for manifest_path in manifests:
        recipe_folder = manifest_path.parent
        rel = recipe_folder.relative_to(models_root).as_posix()
        family, model, recipe_dir = rel.split("/")
        data = load_yaml(manifest_path)
        rows.append((family, model, recipe_dir, data))

    unique_models = {(f, m) for f, m, _, _ in rows}
    lines: list[str] = [
        "# Ascend NPU RL Model Zoo",
        "",
        "<!-- 本文件由 `python -m tools.recipe index` 自动生成，禁止手工修改。 -->",
        "",
        "按模型系列与版本归档 Ascend NPU 上的 RL 适配方案（支持 0-patch 纯上游归档与带补丁归档）。",
        "新增方案请参考 [`templates/`](../templates/README.md) 或执行：",
        "",
        "```bash",
        "python -m tools.recipe init <Family>/<Model>/<framework>-<training>-<rollout>-<tag>",
        "```",
        "",
    ]

    if not rows:
        lines.append("**当前已归档 0 个模型、0 套方案。**")
    else:
        verified_cnt = sum(1 for _, _, _, d in rows if d.get("status") == "verified")
        lines.append(
            f"**当前共 {len(unique_models)} 个模型、{len(rows)} 套方案（已验证 {verified_cnt} 套，草稿 {len(rows) - verified_cnt} 套）。**"
        )

    lines.extend(
        [
            "",
            "## 模型索引",
            "",
            "| 系列 | 模型 | RL 框架 | 训练后端 | 推理后端 | Tag | 补丁数 | 状态 | 清单 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    if not rows:
        lines.append("| — | 暂无归档模型 | — | — | — | — | — | — | — |")
    else:
        for family, model, recipe_dir, data in rows:
            rel_model = f"{family}/{model}/README.md"
            rel_recipe = f"{family}/{model}/{recipe_dir}/README.md"
            rel_manifest = f"{family}/{model}/{recipe_dir}/manifest.yaml"
            repos = data.get("repos") or {}
            patch_cnt = sum(1 for s in repos.values() if isinstance(s, dict) and s.get("patch"))
            if patch_cnt == 0:
                patch_cell = "0（纯上游）"
            else:
                patch_cell = f"[{patch_cnt}]({family}/{model}/{recipe_dir}/patches/README.md)"
            status_label = "已验证" if data.get("status") == "verified" else "草稿"
            lines.append(
                f"| {family} | [{model}]({rel_model}) | `{data.get('framework')}` | `{data.get('training')}` "
                f"| `{data.get('rollout')}` | `{data.get('tag')}` | {patch_cell} "
                f"| [{status_label}]({rel_recipe}) | [manifest]({rel_manifest}) |"
            )

    lines.extend(
        [
            "",
            "## 特性支持矩阵",
            "",
            "以下能力自动汇总自各方案 `manifest.yaml` 的 `features` 字段（仅登记已验证通过的能力）。",
            "",
            "| 模型与训练方案 | " + " | ".join(label for _, label in FEATURE_COLUMNS) + " |",
            "| --- | " + " | ".join("---" for _ in FEATURE_COLUMNS) + " |",
        ]
    )

    if not rows:
        lines.append("| 暂无归档方案 | " + " | ".join("—" for _ in FEATURE_COLUMNS) + " |")
    else:
        for family, model, recipe_dir, data in rows:
            rel_recipe = f"{family}/{model}/{recipe_dir}/README.md"
            feats = {str(f).lower() for f in (data.get("features") or [])}
            cells = ["✓" if key in feats else "—" for key, _ in FEATURE_COLUMNS]
            label = f"[{model} · {data.get('framework')}/{data.get('training')}/{data.get('rollout')} ({data.get('tag')})]({rel_recipe})"
            lines.append(f"| {label} | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def cmd_index(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    expected = render_index(root)
    index_path = root / "models" / "README.md"
    if args.check:
        if not index_path.is_file():
            print("错误: 缺少 models/README.md，请运行 `python -m tools.recipe index` 生成。", file=sys.stderr)
            return 1
        actual = index_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if actual != expected:
            print("错误: models/README.md 与当前 models/ 清单不一致，请运行 `python -m tools.recipe index` 刷新。", file=sys.stderr)
            return 1
        print("models/README.md 索引一致。")
        return 0

    write_text_lf(index_path, expected)
    print("已更新 models/README.md。")
    return 0


# ---------------------------------------------------------------------------
# Validation & Linting (check)
# ---------------------------------------------------------------------------


def check_rl_v1_settings(cfg: dict[str, Any], rules: dict[str, Any], errors: list[str], prefix: str) -> None:
    task, grpo, rollout = rules["workload"], rules["grpo"], rules["rollout"]
    if cfg.get("protocol") != rules["protocol"]:
        errors.append(f"{prefix}: protocol 必须为 {rules['protocol']}")
    profile = cfg.get("profile")
    if profile not in rules["profiles"]:
        errors.append(f"{prefix}: 无效的 profile={profile!r}")
    phase_name = cfg.get("phase")
    if phase_name not in rules["phases"]:
        errors.append(f"{prefix}: 无效的 phase={phase_name!r}")
        return
    phase = rules["phases"][phase_name]
    if cfg.get("deviations") != []:
        errors.append(f"{prefix}: rl-v1 通过记录不允许存在 deviations")
    if (cfg.get("hardware") or {}).get("schedule") != grpo["schedule"]:
        errors.append(f"{prefix}: hardware.schedule 必须为 {grpo['schedule']}")

    train = cfg.get("training") or {}
    sampler = cfg.get("rollout") or {}
    evaluation = cfg.get("evaluation") or {}

    for key in ("algorithm", "prompts_per_step", "learning_rate", "weight_sync_interval_steps"):
        if train.get(key) != grpo[key]:
            errors.append(f"{prefix}: training.{key} 应为 {grpo[key]!r}，实际 {train.get(key)!r}")
    for key in ("seeds", "steps"):
        if train.get(key) != phase[key]:
            errors.append(f"{prefix}: training.{key} 应为 {phase[key]!r}，实际 {train.get(key)!r}")
    if train.get("dtype") != rules["precision"]["weights"]:
        errors.append(f"{prefix}: training.dtype 应为 {rules['precision']['weights']!r}")
    if train.get("reward_version") != task["scorer"]:
        errors.append(f"{prefix}: training.reward_version 应为 {task['scorer']!r}")
    if evaluation.get("scorer_version") != task["scorer"]:
        errors.append(f"{prefix}: evaluation.scorer_version 应为 {task['scorer']!r}")
    if train.get("dataset_revision") != task["revision"] or evaluation.get("dataset_revision") != task["revision"]:
        errors.append(f"{prefix}: dataset_revision 应锁定为 {task['revision']!r}")
    for key in ("dtype", "kv_cache_dtype", "temperature", "top_p", "top_k"):
        if sampler.get(key) != rollout[key]:
            errors.append(f"{prefix}: rollout.{key} 应为 {rollout[key]!r}，实际 {sampler.get(key)!r}")
    for key in ("max_prompt_tokens", "max_new_tokens"):
        if sampler.get(key) != task[key]:
            errors.append(f"{prefix}: rollout.{key} 应为 {task[key]!r}")
    if sampler.get("samples_per_prompt") != grpo["samples_per_prompt"]:
        errors.append(f"{prefix}: rollout.samples_per_prompt 应为 {grpo['samples_per_prompt']!r}")

    if phase_name == "standard":
        if evaluation.get("sample_count") != phase["eval_size"]:
            errors.append(f"{prefix}: evaluation.sample_count 应为 {phase['eval_size']}")
        if evaluation.get("decoding") != phase["eval_decoding"]:
            errors.append(f"{prefix}: evaluation.decoding 应为 {phase['eval_decoding']!r}")
        if evaluation.get("primary_metric") != phase["metric"]:
            errors.append(f"{prefix}: evaluation.primary_metric 应为 {phase['metric']!r}")
        if evaluation.get("checkpoint_steps") != phase["evaluate_at"]:
            errors.append(f"{prefix}: evaluation.checkpoint_steps 应为 {phase['evaluate_at']!r}")
        meas = cfg.get("measurement") or {}
        if [meas.get("first_step"), meas.get("last_step")] != phase["timing_steps_inclusive"]:
            errors.append(f"{prefix}: measurement 计时窗口应为 {phase['timing_steps_inclusive']!r}")


def check_rl_v1_coverage(cfg: dict[str, Any], rules: dict[str, Any], errors: list[str], prefix: str) -> None:
    precision = cfg.get("precision") or {}
    mx = rules["precision"]["mxfp8"]
    for key in ("element", "scale", "block_size", "block_axis", "accumulate", "output"):
        if precision.get(key) != mx[key]:
            errors.append(f"{prefix}: precision.{key} 应为 {mx[key]!r}")
    for key in ("target_modules", "scale_and_rounding", "kernel_evidence", "kept_high_precision"):
        if not precision.get(key):
            errors.append(f"{prefix}: precision.{key} 不能为空")

    profile = cfg.get("profile")
    targets = set(rules["profiles"][profile]["mxfp8_targets"])
    excluded = precision.get("not_applicable") or {}
    if not isinstance(excluded, dict) or not (set(excluded) <= targets) or not all(excluded.values()):
        errors.append(f"{prefix}: precision.not_applicable 仅可排除目标集内的模块且须写明原因")
        return
    targets -= set(excluded)
    if not (targets & {"dense_ffn", "shared_experts", "routed_experts"}):
        errors.append(f"{prefix}: MXFP8 至少需覆盖 FFN 或 MoE 专家模块")
    if profile == "mxfp8-linear" and not (targets & {"attention_qkv", "attention_out"}):
        errors.append(f"{prefix}: mxfp8-linear 必须覆盖注意力投影模块")

    expected = {(m, d) for m in targets for d in mx["gemms"]}
    for row in precision.get("coverage") or []:
        key = (row.get("module"), row.get("direction"))
        if key not in expected:
            errors.append(f"{prefix}: 意外或重复的覆盖项 {key}")
            continue
        expected.remove(key)
        if type(row.get("expected")) is not int or row["expected"] <= 0:
            errors.append(f"{prefix}: coverage {key} 的 expected 须为正整数")
        if type(row.get("actual")) is not int or row.get("actual") != row.get("expected"):
            errors.append(f"{prefix}: coverage {key} 的 actual 须等于 expected")
        if row.get("fallback") != rules["acceptance"]["mxfp8_fallback_count_max"]:
            errors.append(f"{prefix}: coverage {key} 的 fallback 不允许大于 {rules['acceptance']['mxfp8_fallback_count_max']}")
    if expected:
        errors.append(f"{prefix}: 缺少 MXFP8 覆盖记录: {sorted(expected)}")


def check_rl_v1_quality(
    cfg: dict[str, Any],
    baseline: dict[str, Any] | None,
    rules: dict[str, Any],
    errors: list[str],
    prefix: str,
) -> None:
    standard = rules["phases"]["standard"]
    limits = rules["acceptance"]
    total = standard["eval_size"]
    expected_seeds = sorted(standard["seeds"])

    for label, record in (("当前运行", cfg), ("基线运行", baseline)):
        if record is None:
            continue
        obs = record.get("observations") or []
        if sorted(row.get("seed") for row in obs) != expected_seeds:
            errors.append(f"{prefix}: {label} observations 种子列表须为 {expected_seeds}")
            return
        for row in obs:
            for key in ("initial_correct", "final_correct"):
                val = row.get(key)
                if type(val) is not int or not (0 <= val <= total):
                    errors.append(f"{prefix}: {label} seed={row.get('seed')} 的 {key} 无效: {val!r}")
                    return
            for key in ("response_tokens", "card_seconds"):
                val = row.get(key)
                if type(val) not in (int, float) or not math.isfinite(val) or val <= 0:
                    errors.append(f"{prefix}: {label} seed={row.get('seed')} 的 {key} 无效: {val!r}")
                    return

    def throughput(row: dict[str, Any]) -> float:
        return row["response_tokens"] / row["card_seconds"]

    deltas: list[float] = []
    ratios: list[float] = []
    for row in cfg["observations"]:
        reference = row["initial_correct"]
        if baseline is not None:
            pair = next(x for x in baseline["observations"] if x["seed"] == row["seed"])
            reference = pair["final_correct"]
            ratios.append(throughput(row) / throughput(pair))
        deltas.append(100.0 * (row["final_correct"] - reference) / total)

    mean_delta = sum(deltas) / len(deltas)
    if mean_delta < limits["min_mean_delta_pp"]:
        errors.append(f"{prefix}: 平均 EM 变化 {mean_delta:.2f} pp 低于门槛 {limits['min_mean_delta_pp']} pp")
    if min(deltas) < limits["min_per_seed_delta_pp"]:
        errors.append(f"{prefix}: 最差种子 EM 变化 {min(deltas):.2f} pp 低于门槛 {limits['min_per_seed_delta_pp']} pp")
    if ratios and median(ratios) < limits["min_median_paired_throughput_ratio"]:
        errors.append(
            f"{prefix}: 配对吞吐比中位数 {median(ratios):.3f} 低于门槛 {limits['min_median_paired_throughput_ratio']}"
        )


def check_links(md_path: Path, root: Path, errors: list[str]) -> None:
    text = md_path.read_text(encoding="utf-8")
    rel_src = md_path.relative_to(root).as_posix()
    for raw_target in extract_markdown_links(text):
        if raw_target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target_no_anchor = raw_target.split("#", 1)[0]
        if not target_no_anchor:
            continue
        resolved = (md_path.parent / target_no_anchor).resolve()
        if not resolved.exists():
            errors.append(f"{rel_src}: 失效的相对链接 '{raw_target}'")


def scan_sanitization(file_path: Path, root: Path, errors: list[str]) -> None:
    rel = file_path.relative_to(root).as_posix()
    try:
        text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return
    for line_no, line in enumerate(text.splitlines(), start=1):
        for label, pattern in SANITIZE_PATTERNS:
            if pattern.search(line):
                errors.append(f"{rel}:{line_no}: 检测到{label}")


def check_patches_readme_covers(patches_readme: Path, patch_names: list[str], root: Path, errors: list[str]) -> None:
    rel = patches_readme.relative_to(root).as_posix()
    body = strip_fenced_blocks(patches_readme.read_text(encoding="utf-8"))
    table_rows = [line for line in body.splitlines() if line.strip().startswith("|")]
    for patch_name in patch_names:
        matched_row = next((row for row in table_rows if patch_name in row), None)
        if matched_row is None:
            errors.append(f"{rel}: 补丁文件 '{patch_name}' 未在说明表格中登记")
            continue
        cells = [c.strip() for c in matched_row.strip().strip("|").split("|")]
        if len(cells) < 4 or any(c in ("", "—", "-") for c in cells[1:4]):
            errors.append(f"{rel}: 补丁 '{patch_name}' 缺少触发条件、改动原因或回退方式说明")


def validate_templates(root: Path, errors: list[str]) -> dict[str, Any]:
    tpl_root = root / "templates"
    rl_v1_path = tpl_root / "protocols" / "rl-v1.yaml"
    if not rl_v1_path.is_file():
        errors.append("缺少协议文件: templates/protocols/rl-v1.yaml")
        rules: dict[str, Any] = {}
    else:
        rules = load_yaml(rl_v1_path)

    model_tpl = tpl_root / "_family" / "_model"
    recipe_tpl = model_tpl / "framework-training-rollout-tag"
    required = [
        tpl_root / "README.md",
        model_tpl / "README.md",
        recipe_tpl / "README.md",
        recipe_tpl / "manifest.yaml",
        recipe_tpl / "Dockerfile",
        recipe_tpl / "Dockerfile.dockerignore",
        recipe_tpl / "patches" / "README.md",
        recipe_tpl / "scripts" / "train.sh",
        recipe_tpl / "results" / "README.md",
        recipe_tpl / "results" / "_experiment" / "YYYYMMDD-r01" / "README.md",
        recipe_tpl / "results" / "_experiment" / "YYYYMMDD-r01" / "config.yaml",
    ]
    for path in required:
        if not path.is_file():
            errors.append(f"缺少模板文件: {path.relative_to(root).as_posix()}")

    if (model_tpl / "README.md").is_file():
        h2 = extract_h2_headings((model_tpl / "README.md").read_text(encoding="utf-8"))
        if h2 != MODEL_HEADINGS:
            errors.append(f"模型模板章节不符: 实际 {h2} != 规范 {MODEL_HEADINGS}")
    if (recipe_tpl / "README.md").is_file():
        h2 = extract_h2_headings((recipe_tpl / "README.md").read_text(encoding="utf-8"))
        if h2 != RECIPE_HEADINGS:
            errors.append(f"方案模板章节不符: 实际 {h2} != 规范 {RECIPE_HEADINGS}")
    run_readme_tpl = recipe_tpl / "results" / "_experiment" / "YYYYMMDD-r01" / "README.md"
    if run_readme_tpl.is_file():
        h2 = extract_h2_headings(run_readme_tpl.read_text(encoding="utf-8"))
        if h2 != RUN_HEADINGS:
            errors.append(f"实验模板章节不符: 实际 {h2} != 规范 {RUN_HEADINGS}")
    if (recipe_tpl / "manifest.yaml").is_file():
        data = load_yaml(recipe_tpl / "manifest.yaml")
        if not isinstance(data, dict) or set(data) != MANIFEST_KEYS:
            errors.append("模板 manifest.yaml 顶层字段不符合规范")
        elif set(data.get("env") or {}) != ENV_KEYS:
            errors.append("模板 manifest.yaml env 字段不符合规范")
    return rules


def check_repo(
    root: Path,
    strict_index: bool = False,
    pr_files: list[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    rules = validate_templates(root, errors)

    models_root = root / "models"
    if not models_root.is_dir():
        errors.append("缺少 models/ 目录")
        return errors

    # Detect orphan recipe directories missing manifest.yaml.
    for family_dir in sorted(p for p in models_root.iterdir() if p.is_dir()):
        if not FAMILY_MODEL_RE.match(family_dir.name):
            errors.append(f"models/{family_dir.name}: 无效的系列目录名")
            continue
        for model_dir in sorted(p for p in family_dir.iterdir() if p.is_dir()):
            if not FAMILY_MODEL_RE.match(model_dir.name):
                errors.append(f"models/{family_dir.name}/{model_dir.name}: 无效的模型目录名")
                continue
            model_readme = model_dir / "README.md"
            if not model_readme.is_file():
                errors.append(f"{model_dir.relative_to(root).as_posix()}: 缺少模型级 README.md")
            else:
                h2 = extract_h2_headings(model_readme.read_text(encoding="utf-8"))
                if h2 != MODEL_HEADINGS:
                    errors.append(
                        f"{model_readme.relative_to(root).as_posix()}: 二级标题不符，实际 {h2}，应为 {MODEL_HEADINGS}"
                    )
                check_links(model_readme, root, errors)
                scan_sanitization(model_readme, root, errors)

            recipe_dirs = sorted(p for p in model_dir.iterdir() if p.is_dir())
            if not recipe_dirs:
                errors.append(f"{model_dir.relative_to(root).as_posix()}: 模型目录下没有任何方案目录")
            for recipe_dir in recipe_dirs:
                if not (recipe_dir / "manifest.yaml").is_file():
                    errors.append(f"{recipe_dir.relative_to(root).as_posix()}: 缺少 manifest.yaml")

    passed_rl_v1: dict[tuple[str, str, str], dict[str, Any]] = {}

    for manifest_path in sorted(models_root.glob("*/*/*/manifest.yaml")):
        folder = manifest_path.parent
        rel_recipe = folder.relative_to(models_root).as_posix()
        prefix = f"models/{rel_recipe}"

        # Required baseline files (patches/ is OPTIONAL for 0-patch recipes!).
        for req_file in ("README.md", "manifest.yaml", "Dockerfile", "Dockerfile.dockerignore"):
            if not (folder / req_file).is_file():
                errors.append(f"{prefix}: 缺少必需文件 {req_file}")
        if not (folder / "scripts").is_dir():
            errors.append(f"{prefix}: 缺少 scripts/ 目录")

        data = load_yaml(manifest_path)
        if not isinstance(data, dict):
            errors.append(f"{prefix}/manifest.yaml: 内容必须为 YAML 映射")
            continue

        if set(data) != MANIFEST_KEYS:
            missing = sorted(MANIFEST_KEYS - set(data))
            extra = sorted(set(data) - MANIFEST_KEYS)
            errors.append(f"{prefix}/manifest.yaml: 字段不符 (缺少={missing}, 多余={extra})")
            continue

        if data["model"] != folder.parent.name:
            errors.append(f"{prefix}/manifest.yaml: model={data['model']!r} 与目录名 {folder.parent.name!r} 不一致")
        if data["status"] not in VALID_STATUSES:
            errors.append(f"{prefix}/manifest.yaml: status 必须为 draft 或 verified")
        for role in ("framework", "training", "rollout", "tag"):
            val = data[role]
            if not isinstance(val, str) or not TOKEN_RE.match(val):
                errors.append(f"{prefix}/manifest.yaml: {role}={val!r} 命名不合法")
        expected_dir = f"{data['framework']}-{data['training']}-{data['rollout']}-{data['tag']}"
        if folder.name != expected_dir:
            errors.append(f"{prefix}: 目录名 '{folder.name}' 与清单 '{expected_dir}' 不一致")
        if not isinstance(data["features"], list):
            errors.append(f"{prefix}/manifest.yaml: features 必须为列表")

        env = data["env"]
        if not isinstance(env, dict) or set(env) != ENV_KEYS:
            errors.append(f"{prefix}/manifest.yaml: env 字段须严格包含 {sorted(ENV_KEYS)}")

        repos = data["repos"]
        if not isinstance(repos, dict) or not repos:
            errors.append(f"{prefix}/manifest.yaml: repos 必须为非空映射")
            continue
        for role in ("framework", "training", "rollout"):
            if data[role] not in repos:
                errors.append(f"{prefix}/manifest.yaml: {role}={data[role]!r} 未在 repos 中声明")

        declared_patches: dict[str, str] = {}
        for rname, spec in repos.items():
            if not isinstance(spec, dict) or set(spec) != REPO_KEYS:
                errors.append(f"{prefix}/manifest.yaml: repos.{rname} 须仅包含 {sorted(REPO_KEYS)}")
                continue
            url, commit, patch_rel = spec["url"], spec["commit"], spec["patch"]
            if url is not None and (not isinstance(url, str) or not ALLOWED_URL_RE.match(url) or URL_CRED_RE.search(url)):
                errors.append(f"{prefix}/manifest.yaml: repos.{rname}.url 格式不合法或含凭据: {url!r}")
            if commit is not None and (not isinstance(commit, str) or not SHA40_RE.match(commit)):
                errors.append(f"{prefix}/manifest.yaml: repos.{rname}.commit 须为 40 位小写十六进制 SHA")
            if patch_rel is not None:
                expected_patch = f"patches/{rname}.patch"
                if patch_rel != expected_patch:
                    errors.append(f"{prefix}/manifest.yaml: repos.{rname}.patch 应为 '{expected_patch}'，实际 {patch_rel!r}")
                else:
                    declared_patches[rname] = patch_rel

        entrypoints = data["entrypoints"]
        if not isinstance(entrypoints, dict):
            errors.append(f"{prefix}/manifest.yaml: entrypoints 必须为映射")
        else:
            for ep_name, ep in entrypoints.items():
                if not isinstance(ep, dict) or set(ep) != {"repo", "command"}:
                    errors.append(f"{prefix}/manifest.yaml: entrypoints.{ep_name} 须仅包含 repo 和 command")
                    continue
                if ep["repo"] != "." and ep["repo"] not in repos:
                    errors.append(f"{prefix}/manifest.yaml: entrypoints.{ep_name}.repo={ep['repo']!r} 须为 '.' 或 repos 中的键")
                if not isinstance(ep["command"], str) or not ep["command"].strip():
                    errors.append(f"{prefix}/manifest.yaml: entrypoints.{ep_name}.command 不能为空")

        # Patches & lock.json validation (0-patch first-class support!).
        patches_dir = folder / "patches"
        actual_patch_files = sorted(p.name for p in patches_dir.glob("*.patch")) if patches_dir.is_dir() else []
        expected_patch_files = sorted(f"{rname}.patch" for rname in declared_patches)
        if actual_patch_files != expected_patch_files:
            errors.append(
                f"{prefix}/patches: 实际补丁文件 {actual_patch_files} 与 manifest.yaml 声明 {expected_patch_files} 不一致"
            )
        for rname, patch_rel in declared_patches.items():
            pfile = folder / patch_rel
            if pfile.is_file() and pfile.stat().st_size == 0:
                errors.append(f"{prefix}/{patch_rel}: 不允许空补丁文件（无改动请设 patch: null）")

        if declared_patches:
            patches_readme = patches_dir / "README.md"
            if not patches_readme.is_file():
                errors.append(f"{prefix}: 存在补丁文件时必须提供 patches/README.md")
            else:
                check_patches_readme_covers(patches_readme, expected_patch_files, root, errors)
                check_links(patches_readme, root, errors)
                scan_sanitization(patches_readme, root, errors)
        elif (patches_dir / "README.md").is_file():
            check_links(patches_dir / "README.md", root, errors)
            scan_sanitization(patches_dir / "README.md", root, errors)

        lock_path = patches_dir / "lock.json"
        if lock_path.is_file():
            try:
                lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"{prefix}/patches/lock.json: JSON 解析失败: {exc}")
                lock_data = None
            if isinstance(lock_data, dict):
                if set(lock_data) != set(repos):
                    errors.append(f"{prefix}/patches/lock.json: 仓库键与 manifest.yaml 不一致")
                else:
                    for rname, lentry in lock_data.items():
                        spec = repos[rname]
                        if lentry.get("commit") != spec.get("commit"):
                            errors.append(f"{prefix}/patches/lock.json: {rname}.commit 与 manifest.yaml 不一致")
                        if not isinstance(lentry.get("tree"), str) or not SHA40_RE.match(lentry["tree"]):
                            errors.append(f"{prefix}/patches/lock.json: {rname}.tree 须为 40 位 SHA")
                        if spec.get("patch") is None:
                            if lentry.get("patch_sha256") is not None:
                                errors.append(f"{prefix}/patches/lock.json: 无补丁仓库 {rname} 的 patch_sha256 须为 null")
                        else:
                            pfile = folder / spec["patch"]
                            if pfile.is_file():
                                actual_sha = sha256_file(pfile)
                                if lentry.get("patch_sha256") != actual_sha:
                                    errors.append(f"{prefix}/patches/lock.json: {rname}.patch_sha256 与补丁内容不匹配")
        elif declared_patches and data["status"] == "verified":
            errors.append(f"{prefix}: 含补丁且 status=verified 的方案必须提供 patches/lock.json")

        # Recipe README heading, link, and sanitization checks.
        recipe_readme = folder / "README.md"
        if recipe_readme.is_file():
            readme_text = recipe_readme.read_text(encoding="utf-8")
            h2 = extract_h2_headings(readme_text)
            if h2 != RECIPE_HEADINGS:
                errors.append(f"{prefix}/README.md: 二级标题不符，实际 {h2}，应为 {RECIPE_HEADINGS}")
            check_links(recipe_readme, root, errors)
            scan_sanitization(recipe_readme, root, errors)

        # Sanitization scan on manifest, Dockerfile, and scripts/.
        scan_sanitization(manifest_path, root, errors)
        if (folder / "Dockerfile").is_file():
            scan_sanitization(folder / "Dockerfile", root, errors)
        if (folder / "scripts").is_dir():
            for script_file in sorted((folder / "scripts").rglob("*")):
                if script_file.is_file():
                    scan_sanitization(script_file, root, errors)

        # Verified strictness checks (anti-TBD guard).
        if data["status"] == "verified":
            if isinstance(env, dict):
                if not isinstance(env.get("image"), str) or not IMAGE_DIGEST_RE.search(env["image"]):
                    errors.append(f"{prefix}/manifest.yaml: verified 方案的 env.image 必须固定 @sha256:<64位十六进制>")
                for ekey in ("npu", "cann", "driver", "torch", "torch_npu"):
                    if not isinstance(env.get(ekey), str) or not env[ekey].strip():
                        errors.append(f"{prefix}/manifest.yaml: verified 方案的 env.{ekey} 不能为空")
            for rname, spec in repos.items():
                if not spec.get("url") or not spec.get("commit"):
                    errors.append(f"{prefix}/manifest.yaml: verified 方案的 repos.{rname} 必须锁定 url 和 commit")
            if not entrypoints:
                errors.append(f"{prefix}/manifest.yaml: verified 方案必须提供至少一个 entrypoints 入口")
            if (folder / "Dockerfile").is_file():
                dlines = (folder / "Dockerfile").read_text(encoding="utf-8").splitlines()
                if not any(DOCKER_PINNED_FROM_RE.match(line) for line in dlines):
                    errors.append(f"{prefix}/Dockerfile: verified 方案必须以带 @sha256 摘要的 FROM 指令固定基础镜像")
            for doc in [recipe_readme, *( [patches_dir / "README.md"] if (patches_dir / "README.md").is_file() else [] )]:
                if doc.is_file():
                    doc_body = strip_fenced_blocks(doc.read_text(encoding="utf-8"))
                    for marker in VERIFIED_FORBIDDEN_MARKERS:
                        if marker in doc_body:
                            errors.append(f"{doc.relative_to(root).as_posix()}: verified 方案不允许残留占位符 '{marker}'")

        # Results validation (optional directory).
        results_dir = folder / "results"
        if results_dir.is_dir():
            results_index = results_dir / "README.md"
            if not results_index.is_file():
                errors.append(f"{prefix}/results: 缺少索引文件 results/README.md")
                index_text = ""
            else:
                index_text = results_index.read_text(encoding="utf-8")
                check_links(results_index, root, errors)
                scan_sanitization(results_index, root, errors)

            run_cfgs = sorted(results_dir.glob("*/*/config.yaml"))
            run_readmes = sorted(results_dir.glob("*/*/README.md"))
            cfg_dirs = {p.parent for p in run_cfgs}
            readme_dirs = {p.parent for p in run_readmes}
            if cfg_dirs != readme_dirs:
                errors.append(f"{prefix}/results: 每次运行必须成对提供 README.md 和 config.yaml")

            for cfg_path in run_cfgs:
                run_dir = cfg_path.parent
                run_prefix = run_dir.relative_to(root).as_posix()
                run_readme = run_dir / "README.md"
                if run_readme.is_file():
                    h2 = extract_h2_headings(run_readme.read_text(encoding="utf-8"))
                    if h2[: len(RUN_HEADINGS)] != RUN_HEADINGS:
                        errors.append(f"{run_prefix}/README.md: 必选二级标题不符，应以 {RUN_HEADINGS} 开头，实际 {h2}")
                    check_links(run_readme, root, errors)
                    scan_sanitization(run_readme, root, errors)
                scan_sanitization(cfg_path, root, errors)

                cfg = load_yaml(cfg_path)
                if not isinstance(cfg, dict):
                    errors.append(f"{run_prefix}/config.yaml: 内容必须为 YAML 映射")
                    continue
                if cfg.get("recipe") != rel_recipe:
                    errors.append(f"{run_prefix}/config.yaml: recipe 应为 '{rel_recipe}'")
                if cfg.get("experiment_name") != run_dir.parent.name:
                    errors.append(f"{run_prefix}/config.yaml: experiment_name 与目录名不符")
                if cfg.get("run_id") != run_dir.name or not RUN_ID_RE.match(run_dir.name):
                    errors.append(f"{run_prefix}/config.yaml: run_id 无效或与目录名不符")
                if cfg.get("verdict") not in VALID_VERDICTS:
                    errors.append(f"{run_prefix}/config.yaml: verdict 必须为 pass / fail / unverified")
                protocol = cfg.get("protocol")
                if protocol not in VALID_PROTOCOLS:
                    errors.append(f"{run_prefix}/config.yaml: protocol 必须为 custom 或 rl-v1")

                for fname in ("README.md", "config.yaml"):
                    rel_link = (run_dir / fname).relative_to(results_dir).as_posix()
                    if index_text and f"({rel_link})" not in index_text:
                        errors.append(f"{prefix}/results/README.md: 缺少指向 '{rel_link}' 的链接")

                if cfg.get("verdict") == "pass":
                    if protocol == "custom":
                        if not isinstance(cfg.get("recipe_commit"), str) or not SHA40_RE.match(cfg["recipe_commit"]):
                            errors.append(f"{run_prefix}/config.yaml: pass 记录必须锁定 40 位 recipe_commit")
                        if not cfg.get("image_digest"):
                            errors.append(f"{run_prefix}/config.yaml: pass 记录必须填写 image_digest")
                        if not (cfg.get("hardware") or {}).get("npu"):
                            errors.append(f"{run_prefix}/config.yaml: pass 记录必须填写 hardware.npu")
                        tr = cfg.get("training") or {}
                        if not tr.get("dataset") or not isinstance(tr.get("steps"), int) or tr["steps"] <= 0:
                            errors.append(f"{run_prefix}/config.yaml: custom pass 记录必须填写 training.dataset 和正整数 steps")
                        if not (cfg.get("commands") or {}).get("launch"):
                            errors.append(f"{run_prefix}/config.yaml: pass 记录必须填写 commands.launch")
                    elif protocol == "rl-v1":
                        passed_rl_v1[(rel_recipe, run_dir.parent.name, run_dir.name)] = cfg

    # Cross-run validation for passed rl-v1 records.
    for key, cfg in passed_rl_v1.items():
        run_prefix = f"models/{key[0]}/results/{key[1]}/{key[2]}/config.yaml"
        check_rl_v1_settings(cfg, rules, errors, run_prefix)
        for field in ("protocol_commit", "recipe_commit"):
            val = cfg.get(field)
            if not isinstance(val, str) or not SHA40_RE.match(val):
                errors.append(f"{run_prefix}: {field} 须为 40 位十六进制 SHA")
        for field in (
            "weights_revision",
            "tokenizer_revision",
            "chat_template_revision",
            "image_digest",
            "effective_config_evidence",
        ):
            if not cfg.get(field):
                errors.append(f"{run_prefix}: {field} 不能为空")
        hw = cfg.get("hardware") or {}
        for field in ("npu", "nodes", "cards_per_node", "placement"):
            if not hw.get(field):
                errors.append(f"{run_prefix}: hardware.{field} 不能为空")
        tr = cfg.get("training") or {}
        ro = cfg.get("rollout") or {}
        if not tr.get("parallelism") or not ro.get("parallelism"):
            errors.append(f"{run_prefix}: training.parallelism 和 rollout.parallelism 不能为空")
        for field in ("micro_batch_per_device", "gradient_accumulation"):
            if not isinstance(tr.get(field), int) or tr[field] <= 0:
                errors.append(f"{run_prefix}: training.{field} 须为正整数")
        if tr.get("activation_recompute") is None:
            errors.append(f"{run_prefix}: training.activation_recompute 不能为空")
        if not isinstance(ro.get("concurrency"), int) or ro["concurrency"] <= 0:
            errors.append(f"{run_prefix}: rollout.concurrency 须为正整数")
        cmds = cfg.get("commands") or {}
        if not cmds.get("launch"):
            errors.append(f"{run_prefix}: commands.launch 不能为空")
        if cfg.get("phase") == "standard":
            if not cmds.get("evaluate"):
                errors.append(f"{run_prefix}: standard 阶段 commands.evaluate 不能为空")
            meas = cfg.get("measurement") or {}
            for field in ("counted_tokens", "timing_scope", "memory_source"):
                if not meas.get(field):
                    errors.append(f"{run_prefix}: measurement.{field} 不能为空")
        checks = cfg.get("checks") or {}
        for field in ("valid_update", "resampled_after_sync"):
            if checks.get(field) is not True:
                errors.append(f"{run_prefix}: checks.{field} 必须为 true")
        for field in ("nonfinite_count", "sync_mismatch_count", "skipped_optimizer_steps", "empty_responses"):
            if checks.get(field) != rules["acceptance"][field + "_max"]:
                errors.append(f"{run_prefix}: checks.{field} 须为 {rules['acceptance'][field + '_max']}")

        base_cfg: dict[str, Any] | None = None
        if cfg.get("profile") == "base":
            if (cfg.get("precision") or {}).get("target_modules"):
                errors.append(f"{run_prefix}: base 档 precision.target_modules 必须为空")
        else:
            check_rl_v1_coverage(cfg, rules, errors, run_prefix)
            ref = cfg.get("baseline") or {}
            base_key = (ref.get("recipe"), ref.get("experiment_name"), ref.get("run_id"))
            if base_key not in passed_rl_v1:
                errors.append(f"{run_prefix}: 低精档缺少已通过的同模型 BF16 对照运行 {base_key}")
            else:
                base_cfg = passed_rl_v1[base_key]
                if base_cfg.get("profile") != "base" or base_cfg.get("phase") != "standard":
                    errors.append(f"{run_prefix}: baseline 必须是已通过的 base standard 运行")
                if ref.get("recipe_commit") != base_cfg.get("recipe_commit"):
                    errors.append(f"{run_prefix}: baseline.recipe_commit 与对照运行不一致")
                if key[0].split("/")[:2] != base_cfg["recipe"].split("/")[:2]:
                    errors.append(f"{run_prefix}: baseline 必须来自同一模型")
                for field in (
                    "protocol_commit",
                    "hardware",
                    "runtime",
                    "weights_revision",
                    "tokenizer_revision",
                    "chat_template_revision",
                    "thinking_mode",
                    "rollout",
                ):
                    if cfg.get(field) != base_cfg.get(field):
                        errors.append(f"{run_prefix}: 字段 {field} 与 BF16 对照运行不一致")
                for field in ("parallelism", "micro_batch_per_device", "gradient_accumulation", "activation_recompute"):
                    if tr.get(field) != (base_cfg.get("training") or {}).get(field):
                        errors.append(f"{run_prefix}: training.{field} 与 BF16 对照运行不一致")
                if cfg.get("profile") == "mxfp8-linear" and not cfg.get("ffn_report"):
                    errors.append(f"{run_prefix}: mxfp8-linear 必须填写 ffn_report")
        if cfg.get("phase") == "standard":
            check_rl_v1_quality(cfg, base_cfg, rules, errors, run_prefix)

    # Index freshness check.
    if strict_index:
        index_path = models_root / "README.md"
        expected_index = render_index(root)
        if not index_path.is_file():
            errors.append("缺少 models/README.md，请运行 `python -m tools.recipe index`")
        elif index_path.read_text(encoding="utf-8").replace("\r\n", "\n") != expected_index:
            errors.append("models/README.md 与当前清单不同步，请运行 `python -m tools.recipe index`")

    # PR scope guard: model PRs must not silently modify framework/tests/templates/AGENTS.md.
    if pr_files:
        norm_files = [f.replace("\\", "/").lstrip("./") for f in pr_files if f.strip()]
        touches_models = any(f.startswith("models/") for f in norm_files)
        protected_hits = [
            f
            for f in norm_files
            if f in PROTECTED_FRAMEWORK_FILES or f.startswith(PROTECTED_FRAMEWORK_PREFIXES)
        ]
        if touches_models and protected_hits:
            errors.append(
                "PR 范围冲突: 模型归档 PR 不允许同时修改仓库框架/校验文件 "
                f"({', '.join(sorted(protected_hits))})；如需改框架请单独提 PR 或添加 allow-framework-change 标签"
            )

    return errors


def cmd_check(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    errors = check_repo(root, strict_index=args.strict_index, pr_files=args.pr_files)
    if errors:
        print(f"校验失败，共发现 {len(errors)} 项问题：", file=sys.stderr)
        for idx, err in enumerate(errors, start=1):
            print(f"  {idx}. {err}", file=sys.stderr)
        return 1
    print("全部校验通过。")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.recipe",
        description="Ascend NPU rl_recipe 归档、恢复、索引与校验工具",
    )
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help="仓库根目录路径（默认自动检测）")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="从 templates/ 初始化新模型方案")
    p_init.add_argument("recipe", help="方案 ID，如 GLM/GLM-5.4/verl-fsdpturbo-sglang-base")
    p_init.add_argument("--no-patches", action="store_true", help="0-patch 方案（不生成 patches/ 目录）")
    p_init.add_argument("--framework", help="显式指定 framework（目录名含多个连字符时使用）")
    p_init.add_argument("--training", help="显式指定 training")
    p_init.add_argument("--rollout", help="显式指定 rollout")
    p_init.add_argument("--tag", help="显式指定 tag")
    p_init.set_defaults(func=cmd_init)

    p_run = sub.add_parser("new-run", help="为已有方案创建新的实验记录目录")
    p_run.add_argument("recipe", help="方案 ID，如 GLM/GLM-5.4/verl-fsdpturbo-sglang-base")
    p_run.add_argument("experiment", help="实验名（小写标识，如 gsm8k-bf16）")
    p_run.add_argument("--run-id", help="运行编号，默认自动生成当天 UTC 编号 YYYYMMDD-rNN")
    p_run.add_argument("--protocol", choices=sorted(VALID_PROTOCOLS), default="custom")
    p_run.add_argument("--profile", choices=["base", "mxfp8-ffn", "mxfp8-linear"], default="base")
    p_run.add_argument("--phase", choices=["precheck", "standard", "exploratory"], default="precheck")
    p_run.set_defaults(func=cmd_new_run)

    p_snap = sub.add_parser("snapshot", help="从本地源仓库导出补丁并生成 patches/lock.json（支持 0-patch）")
    p_snap.add_argument("recipe", help="方案 ID")
    p_snap.add_argument("--src", required=True, help="各源仓库的共同父目录（<src>/<repo>）")
    p_snap.add_argument("--allow-overwrite", action="store_true", help="允许更新或清理已有补丁文件")
    p_snap.add_argument(
        "--prune-empty-patches",
        action="store_true",
        help="当所有仓库均无差异（0-patch）时自动删除 patches/ 目录",
    )
    p_snap.set_defaults(func=cmd_snapshot)

    p_rest = sub.add_parser("restore", help="按 manifest.yaml 与可选 lock.json 恢复并校验多仓源码")
    p_rest.add_argument("recipe", help="方案 ID")
    p_rest.add_argument("--out", required=True, help="全新目标输出目录（如 workspace/<recipe>）")
    p_rest.add_argument("--local-src", help="离线恢复时的本地源仓库父目录（优先于远端 URL）")
    p_rest.set_defaults(func=cmd_restore)

    p_idx = sub.add_parser("index", help="扫描 models/ 自动生成或校验 models/README.md")
    p_idx.add_argument("--check", action="store_true", help="仅校验是否一致，不改写文件")
    p_idx.set_defaults(func=cmd_index)

    p_chk = sub.add_parser("check", help="校验模板、模型结构、文档章节、补丁哈希、脱敏与实验协议")
    p_chk.add_argument("--strict-index", action="store_true", help="同时校验 models/README.md 与清单同步")
    p_chk.add_argument("--pr-files", nargs="*", help="PR 变更文件列表，用于校验模型 PR 未越权修改框架文件")
    p_chk.set_defaults(func=cmd_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except RecipeError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
