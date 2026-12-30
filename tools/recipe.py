"""Unified CLI for Ascend NPU RL recipe archiving, env capture, restore, indexing, and checks.

Supports both patched recipes (upstream commit + binary patches + lock.json) and
0-patch recipes (all adaptations merged upstream; only commits, NPU env snapshot,
launch scripts, and validation records are archived). No Dockerfile required.
"""

from __future__ import annotations

import argparse
import csv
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

from tools import report
from tools.env_probe import (
    capture_env_snapshot,
    collect_docker_diff,
    compute_freeze_diff,
    normalize_pkg_name,
    summarize_site_modifications,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

FAMILY_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}$")
IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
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
ENV_KEYS = {
    "mode",
    "image",
    "image_id",
    "os",
    "npu",
    "cann",
    "driver",
    "python",
    "torch",
    "torch_npu",
    "packages",
    "site_modifications",
}
VALID_ENV_MODES = {"image", "container", "host"}
REPO_KEYS = {"url", "commit", "patch", "upstream"}
VALID_STATUSES = {"draft", "verified"}
VALID_PROTOCOLS = {"custom", "rl-v1"}
VALID_VERDICTS = {"pass", "fail", "unverified"}
VALID_VERIFY_CELL_STATUSES = {"通过", "失败", "未执行", "不适用"}

MODEL_HEADINGS = ["支持的特性与后端", "模型共用约定", "已知问题与迁移提示"]
RECIPE_HEADINGS = ["实验概览", "精度与性能", "异常与结论边界"]
OVERVIEW_REQUIRED_ROWS = (
    "任务与协议",
    "硬件与并行",
    "训练进度",
    "精度结果",
    "性能与显存",
    "对照基线",
    "验收状态",
)
OVERVIEW_VERIFY_STAGES = ("源码恢复", "环境核验", "预检", "训练验证")
RUN_HEADINGS = ["实验目的与对照", "关键指标与结论", "复现与问题记录"]

AUTO_MODELS_START = "<!-- AUTO-MODELS:START -->"
AUTO_MODELS_END = "<!-- AUTO-MODELS:END -->"
AUTO_RECIPES_START = "<!-- AUTO-RECIPES:START -->"
AUTO_RECIPES_END = "<!-- AUTO-RECIPES:END -->"
MAX_RESULT_FILE_BYTES = 512 * 1024  # 512 KiB

# Official upstream prefixes for well-known RL & Ascend NPU repositories (looked up via normalized key).
# If a recipe points one of these repo keys to a personal/team fork, `upstream` must be specified.
KNOWN_OFFICIAL_PREFIXES: dict[str, tuple[str, ...]] = {
    "verl": ("https://github.com/verl-project/verl", "git@github.com:verl-project/verl"),
    "vllm": ("https://github.com/vllm-project/vllm", "git@github.com:vllm-project/vllm"),
    "vllm-ascend": ("https://github.com/vllm-project/vllm-ascend", "git@github.com:vllm-project/vllm-ascend"),
    "sglang": ("https://github.com/sgl-project/sglang", "git@github.com:sgl-project/sglang"),
    "sgl-kernel-npu": (
        "https://github.com/sgl-project/sgl-kernel-npu",
        "git@github.com:sgl-project/sgl-kernel-npu",
        "https://gitcode.com/Ascend/sgl-kernel-npu",
        "git@gitcode.com:Ascend/sgl-kernel-npu",
    ),
    "slime": ("https://github.com/THUDM/slime", "git@github.com:THUDM/slime"),
    "megatron": ("https://github.com/NVIDIA/Megatron-LM", "git@github.com:NVIDIA/Megatron-LM"),
    "transformers": ("https://github.com/huggingface/transformers", "git@github.com:huggingface/transformers"),
    "veomni": ("https://github.com/ByteDance-Seed/VeOmni", "git@github.com:ByteDance-Seed/VeOmni"),
    "triton-ascend": (
        "https://gitcode.com/Ascend/triton-ascend",
        "git@gitcode.com:Ascend/triton-ascend",
        "https://gitee.com/ascend/triton-ascend",
        "git@gitee.com:ascend/triton-ascend",
        "https://github.com/Ascend/triton-ascend",
        "git@github.com:Ascend/triton-ascend",
    ),
    "fsdpturbo": (
        "https://gitcode.com/Ascend/FSDPTurbo",
        "git@gitcode.com:Ascend/FSDPTurbo",
        "https://gitee.com/ascend/FSDPTurbo",
        "git@gitee.com:ascend/FSDPTurbo",
    ),
    "fsdp-turbo": (
        "https://gitcode.com/Ascend/FSDPTurbo",
        "git@gitcode.com:Ascend/FSDPTurbo",
        "https://gitee.com/ascend/FSDPTurbo",
        "git@gitee.com:ascend/FSDPTurbo",
    ),
    "torch-npu": (
        "https://gitcode.com/Ascend/pytorch",
        "git@gitcode.com:Ascend/pytorch",
        "https://gitee.com/ascend/pytorch",
        "git@gitee.com:ascend/pytorch",
        "https://github.com/Ascend/pytorch",
        "git@github.com:Ascend/pytorch",
    ),
    "mindspeed": (
        "https://gitee.com/ascend/MindSpeed",
        "git@gitee.com:ascend/MindSpeed",
        "https://gitcode.com/Ascend/MindSpeed",
        "git@gitcode.com:Ascend/MindSpeed",
    ),
    "mindspeed-rl": (
        "https://gitee.com/ascend/MindSpeed-RL",
        "git@gitee.com:ascend/MindSpeed-RL",
        "https://gitcode.com/Ascend/MindSpeed-RL",
        "git@gitcode.com:Ascend/MindSpeed-RL",
    ),
    "mindspeed-llm": (
        "https://gitee.com/ascend/MindSpeed-LLM",
        "git@gitee.com:ascend/MindSpeed-LLM",
        "https://gitcode.com/Ascend/MindSpeed-LLM",
        "git@gitcode.com:Ascend/MindSpeed-LLM",
    ),
    "mindspeed-mm": (
        "https://gitee.com/ascend/MindSpeed-MM",
        "git@gitee.com:ascend/MindSpeed-MM",
        "https://gitcode.com/Ascend/MindSpeed-MM",
        "git@gitcode.com:Ascend/MindSpeed-MM",
    ),
    "memfabric-hybrid": (
        "https://gitee.com/ascend/memfabric_hybrid",
        "git@gitee.com:ascend/memfabric_hybrid",
        "https://gitcode.com/Ascend/memfabric_hybrid",
        "git@gitcode.com:Ascend/memfabric_hybrid",
    ),
}

# Canonical feature rows displayed in each model README (one feature per row; unimplemented stays "—").
# Each tuple: (canonical_key, display_label, accepted_aliases)
FEATURE_SPECS: list[tuple[str, str, tuple[str, ...]]] = [
    ("base", "Base (BF16)", ("base", "bf16")),
    ("lora", "LoRA", ("lora",)),
    ("zero-diff", "Zero Diff", ("zero-diff", "0diff", "zerodiff")),
    ("lowp", "低精 (MXFP8/FP8)", ("mxfp8", "fp8", "lowp", "w8a8", "int8")),
    ("mtp", "MTP", ("mtp",)),
    ("eplb", "EPLB", ("eplb",)),
]
FEATURE_ALIAS_TO_KEY: dict[str, str] = {
    alias: key for key, _, aliases in FEATURE_SPECS for alias in aliases
}
FEATURE_KEY_TO_LABEL: dict[str, str] = {key: label for key, label, _ in FEATURE_SPECS}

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
]

SANITIZE_PATTERNS = [
    (
        "硬编码宿主机路径",
        re.compile(r"(?:^|[\s'\"(=])(?:/root/|/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\)"),
    ),
    ("URL 中包含凭据", URL_CRED_RE),
    (
        "疑似私钥或访问令牌",
        re.compile(
            r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
        ),
    ),
    (
        "疑似内网 IP 地址",
        re.compile(
            r"(?:https?://|@|\b)(?:192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?::\d+)?\b|https?://10\.\d{1,3}\.\d{1,3}\.\d{1,3}(?::\d+)?\b"
        ),
    ),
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


def extract_h2_section_body(markdown_text: str, heading: str) -> str | None:
    lines: list[str] = []
    in_fence = False
    fence_char = ""
    capturing = False
    found = False
    for line in markdown_text.splitlines():
        stripped = line.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_char = stripped[:3]
            if capturing:
                lines.append(line)
            continue
        if in_fence:
            if stripped.startswith(fence_char):
                in_fence = False
            if capturing:
                lines.append(line)
            continue
        if line.startswith("## "):
            if capturing:
                break
            if line[3:].strip() == heading:
                capturing = True
                found = True
                continue
        if capturing:
            lines.append(line)
    return "\n".join(lines) if found else None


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


def describe_patch_and_source(data: dict[str, Any], patch_readme_rel: str | None = None) -> str:
    repos = data.get("repos") or {}
    patch_cnt = sum(1 for s in repos.values() if isinstance(s, dict) and s.get("patch"))
    has_fork = any(isinstance(s, dict) and bool(s.get("upstream")) for s in repos.values())
    if patch_cnt == 0:
        return "0（含 Fork）" if has_fork else "0（纯上游）"
    count_part = f"[{patch_cnt}]({patch_readme_rel})" if patch_readme_rel else str(patch_cnt)
    return f"{count_part}（含 Fork）" if has_fork else count_part


def resolve_recipe_features(data: dict[str, Any]) -> list[str]:
    """Resolve canonical feature track(s) for a recipe from `features`, falling back to `tag` tokens."""
    resolved: list[str] = []
    raw_features = data.get("features") or []
    for raw in raw_features:
        token = normalize_pkg_name(str(raw))
        if not token:
            continue
        canonical = FEATURE_ALIAS_TO_KEY.get(token, token)
        if canonical not in resolved:
            resolved.append(canonical)
    if resolved:
        return resolved

    tag_raw = str(data.get("tag") or "").strip().lower()
    if tag_raw:
        norm_tag = normalize_pkg_name(tag_raw)
        if norm_tag in FEATURE_ALIAS_TO_KEY:
            return [FEATURE_ALIAS_TO_KEY[norm_tag]]
        for seg in re.split(r"[-_.]+", tag_raw):
            if seg in FEATURE_ALIAS_TO_KEY:
                canonical = FEATURE_ALIAS_TO_KEY[seg]
                if canonical not in resolved:
                    resolved.append(canonical)
    return resolved or ["other"]


def render_model_recipes_block(model_dir: Path) -> str:
    lines = [
        AUTO_RECIPES_START,
        "| 特性 | 后端与方案（性能与精度） | 状态 | 来源与补丁 | 清单 |",
        "| --- | --- | --- | --- | --- |",
    ]
    manifests = sorted(model_dir.glob("*/manifest.yaml"))
    grouped: dict[str, list[tuple[str, dict[str, Any]]]] = {key: [] for key, _, _ in FEATURE_SPECS}
    extra_keys: list[str] = []

    for manifest_path in manifests:
        recipe_dir = manifest_path.parent.name
        data = load_yaml(manifest_path)
        for fkey in resolve_recipe_features(data):
            if fkey not in grouped:
                grouped[fkey] = []
                extra_keys.append(fkey)
            grouped[fkey].append((recipe_dir, data))

    ordered_keys = [key for key, _, _ in FEATURE_SPECS] + extra_keys
    for fkey in ordered_keys:
        if fkey in FEATURE_KEY_TO_LABEL:
            label = FEATURE_KEY_TO_LABEL[fkey]
        elif fkey == "other":
            label = "其他"
        else:
            label = fkey
        entries = grouped.get(fkey) or []
        if not entries:
            lines.append(f"| **{label}** | — | — | — | — |")
            continue
        for recipe_dir, data in entries:
            status_label = "已验证" if data.get("status") == "verified" else "草稿"
            patch_cell = describe_patch_and_source(data, f"{recipe_dir}/patches/README.md")
            backend_label = (
                f"`{data.get('framework')}` + `{data.get('training')}` + `{data.get('rollout')}` (`{data.get('tag')}`)"
            )
            lines.append(
                f"| **{label}** | [{backend_label}]({recipe_dir}/README.md) | {status_label} "
                f"| {patch_cell} | [manifest]({recipe_dir}/manifest.yaml) |"
            )

    lines.append(AUTO_RECIPES_END)
    return "\n".join(lines)


def sync_model_readme_block(model_readme: Path, model_dir: Path, check_only: bool = False) -> bool:
    """Sync AUTO-RECIPES block in models/<Family>/<Model>/README.md. Returns True if in sync (or updated)."""
    text = model_readme.read_text(encoding="utf-8").replace("\r\n", "\n")
    if AUTO_RECIPES_START not in text or AUTO_RECIPES_END not in text:
        return False
    pattern = re.compile(
        re.escape(AUTO_RECIPES_START) + r".*?" + re.escape(AUTO_RECIPES_END),
        re.DOTALL,
    )
    expected_block = render_model_recipes_block(model_dir)
    updated = pattern.sub(expected_block, text, count=1)
    if check_only:
        return text == updated
    if text != updated:
        write_text_lf(model_readme, updated)
    return True


def render_root_models_block(root: Path) -> str:
    """Render concrete-model index table embedded in root README.md (no family column)."""
    models_root = root / "models"
    manifests = sorted(models_root.glob("*/*/*/manifest.yaml")) if models_root.is_dir() else []
    by_model: dict[str, dict[str, Any]] = {}
    total_recipes = 0
    total_verified = 0

    for manifest_path in manifests:
        recipe_folder = manifest_path.parent
        rel = recipe_folder.relative_to(models_root).as_posix()
        family, model, _ = rel.split("/")
        data = load_yaml(manifest_path)
        total_recipes += 1
        is_verified = data.get("status") == "verified"
        if is_verified:
            total_verified += 1
        entry = by_model.setdefault(
            model,
            {
                "rel_readme": f"models/{family}/{model}/README.md",
                "backends": [],
                "verified_features": set(),
                "verified_cnt": 0,
                "total_cnt": 0,
            },
        )
        entry["total_cnt"] += 1
        backend = f"`{data.get('framework')}` / `{data.get('training')}` / `{data.get('rollout')}`"
        if backend not in entry["backends"]:
            entry["backends"].append(backend)
        if is_verified:
            entry["verified_cnt"] += 1
            for fkey in resolve_recipe_features(data):
                if fkey != "other":
                    entry["verified_features"].add(fkey)

    lines = [AUTO_MODELS_START]
    if not by_model:
        lines.append("**当前已归档 0 个模型、0 套方案。**")
    else:
        lines.append(
            f"**当前共 {len(by_model)} 个模型、{total_recipes} 套方案"
            f"（已验证 {total_verified} 套，草稿 {total_recipes - total_verified} 套）。**"
        )
    lines.extend(
        [
            "",
            "| 模型 | 已支持框架与后端 | 已验证特性 | 方案状态（已验证 / 总数） |",
            "| --- | --- | --- | --- |",
        ]
    )
    if not by_model:
        lines.append("| 暂无归档模型 | — | — | — |")
    else:
        canonical_order = [key for key, _, _ in FEATURE_SPECS]
        for model_name in sorted(by_model, key=str.lower):
            info = by_model[model_name]
            backends_cell = " · ".join(info["backends"])
            vfeats = info["verified_features"]
            ordered_feats = [FEATURE_KEY_TO_LABEL[k] for k in canonical_order if k in vfeats]
            ordered_feats.extend(sorted(k for k in vfeats if k not in FEATURE_KEY_TO_LABEL))
            feats_cell = "、".join(ordered_feats) if ordered_feats else "—"
            lines.append(
                f"| [{model_name}]({info['rel_readme']}) | {backends_cell} | {feats_cell} "
                f"| {info['verified_cnt']} / {info['total_cnt']} |"
            )
    lines.append(AUTO_MODELS_END)
    return "\n".join(lines)


def sync_root_readme_block(root: Path, check_only: bool = False) -> bool:
    """Sync AUTO-MODELS block in repository root README.md. Returns True if in sync (or updated)."""
    root_readme = root / "README.md"
    if not root_readme.is_file():
        return False
    text = root_readme.read_text(encoding="utf-8").replace("\r\n", "\n")
    if text.count(AUTO_MODELS_START) != 1 or text.count(AUTO_MODELS_END) != 1:
        return False
    if text.index(AUTO_MODELS_START) >= text.index(AUTO_MODELS_END):
        return False
    pattern = re.compile(
        re.escape(AUTO_MODELS_START) + r".*?" + re.escape(AUTO_MODELS_END),
        re.DOTALL,
    )
    expected_block = render_root_models_block(root)
    updated = pattern.sub(expected_block, text, count=1)
    if check_only:
        return text == updated
    if text != updated:
        write_text_lf(root_readme, updated)
    return True


def sync_report(
    folder: Path, *, check_only: bool, update: str | None = None, new_run: dict | None = None
) -> bool:
    readme = folder / "README.md"
    text = readme.read_text(encoding="utf-8")
    files = sorted(folder.glob("run-*.yaml"))
    if report.START not in text and report.END not in text:
        if not files and not new_run and not update:
            return True  # Legacy recipe without inline reports.
        heading = "## 异常与结论边界"
        if check_only or text.count(heading) != 1:
            return False
        text = text.replace(heading, f"{report.START}\n{report.END}\n\n{heading}")
    section = extract_h2_section_body(text, "精度与性能") or ""
    if (text.count(report.START) != 1 or text.count(report.END) != 1
            or report.START not in section or report.END not in section
            or text.index(report.START) >= text.index(report.END)):
        raise RecipeError(f"{readme}: 精度与性能中须有唯一且有序的 AUTO-RUNS 标记")
    before, _, tail = text.partition(report.START)
    current, _, after = tail.partition(report.END)
    try:
        saved = report.saved_reports(current)
        runs = report.custom_runs(current)
    except ValueError as exc:
        raise RecipeError(f"{readme}: {exc}") from exc
    if len(re.findall(r"^### ", current, re.M)) > len(runs) + len(files):
        raise RecipeError(f"{readme}: 无法识别全部实验记录，请检查实验标题和脚本链接")
    if new_run:
        stem = f"run-{new_run['experiment_name']}-{new_run['run_id']}"
        if stem in runs:
            raise RecipeError(f"重复实验记录 {stem}")
        runs[stem] = new_run
    for path in files:
        if path.stat().st_size > MAX_RESULT_FILE_BYTES:
            raise RecipeError(f"{path.stem}: 结果附件超过单文件上限 512 KiB")
        cfg = load_yaml(path)
        if not isinstance(cfg, dict) or path.stem != f"run-{cfg.get('experiment_name')}-{cfg.get('run_id')}":
            raise RecipeError(f"{path.name}: 实验名或运行编号与文件名不符")
        if path.stem in runs:
            raise RecipeError(f"重复实验记录 {path.stem}")
        if "verdict" not in cfg:
            raise RecipeError(f"{path.name}: 缺少 verdict")
        runs[path.stem] = cfg
    if saved.keys() - runs.keys():
        raise RecipeError(f"{readme}: 报告缺少对应的实验记录")
    if update and update not in runs:
        raise RecipeError(f"找不到实验记录 {update}")
    blocks = []
    pending_svgs: dict[str, dict[str, str]] = {}
    for stem, cfg in sorted(runs.items()):
        try:
            rows = report.read_rows(sys.stdin) if update == stem else None
            if rows == []:
                raise ValueError("标准输入缺少实测数据行")
            rendered_block, generated_svgs = report.render_run(
                stem, cfg, saved.get(stem), rows, folder=folder
            )
            blocks.append(rendered_block)
            if generated_svgs is not None:
                pending_svgs[stem] = generated_svgs
        except (ValueError, csv.Error) as exc:
            raise RecipeError(f"{stem}: {exc}") from exc
    content = "\n\n".join(blocks) + "\n" if blocks else ""
    updated = f"{before}{report.START}\n{content}{report.END}{after}"
    if check_only:
        return text == updated
    # Sync generated SVG assets only after all validation & rendering succeed.
    if pending_svgs:
        assets_dir = folder / "assets"
        for stem, svgs in pending_svgs.items():
            for rel, svg_text in svgs.items():
                write_text_lf(folder / rel, svg_text)
            if assets_dir.is_dir():
                keep_names = {Path(rel).name for rel in svgs}
                for old in sorted(assets_dir.glob(f"{stem}-*.svg")):
                    if old.name not in keep_names:
                        old.unlink()
        if assets_dir.is_dir() and not any(assets_dir.iterdir()):
            assets_dir.rmdir()
    if text != updated:
        write_text_lf(readme, updated)
    return True


def sync_all_indexes(root: Path) -> None:
    models_root = root / "models"
    if models_root.is_dir():
        for readme in sorted(models_root.glob("*/*/*/README.md")):
            if not sync_report(readme.parent, check_only=False):
                raise RecipeError(f"{readme}: 无法定位实验报告区域")
        for model_readme in sorted(models_root.glob("*/*/README.md")):
            sync_model_readme_block(model_readme, model_readme.parent, check_only=False)
    if not sync_root_readme_block(root, check_only=False):
        raise RecipeError("根 README.md 缺失或缺少唯一的 AUTO-MODELS 起止标记")


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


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
        write_text_lf(model_readme, content)

    target_dir.mkdir(parents=True)
    (target_dir / "scripts").mkdir()

    for rel_file in ("README.md", "scripts/train.sh"):
        src = template_recipe_dir / rel_file
        rendered = render_placeholders(src.read_text(encoding="utf-8"), placeholders)
        write_text_lf(target_dir / rel_file, rendered)

    if not args.no_patches:
        (target_dir / "patches").mkdir()
        patches_readme = render_placeholders(
            (template_recipe_dir / "patches" / "README.md").read_text(encoding="utf-8"), placeholders
        )
        write_text_lf(target_dir / "patches" / "README.md", patches_readme)

    repos: dict[str, dict[str, Any]] = {}
    for repo_key in (fw, tr, ro):
        if repo_key not in repos:
            repos[repo_key] = {"url": None, "commit": None, "patch": None, "upstream": None}
    manifest_data = {
        "model": model,
        "status": "draft",
        "framework": fw,
        "training": tr,
        "rollout": ro,
        "tag": tg,
        "features": [],
        "env": {
            "mode": None,
            "image": None,
            "image_id": None,
            "os": None,
            "npu": None,
            "cann": None,
            "driver": None,
            "python": None,
            "torch": None,
            "torch_npu": None,
            "packages": {},
            "site_modifications": [],
        },
        "repos": repos,
        "entrypoints": {},
    }
    write_text_lf(target_dir / "manifest.yaml", dump_manifest(manifest_data))

    sync_all_indexes(root)
    print(f"已初始化方案: models/{recipe_rel}")
    return 0


def run_exists(folder: Path, experiment: str, run_id: str) -> bool:
    stem = f"run-{experiment}-{run_id}"
    heading = f"### {experiment} · {run_id}"
    return (heading in (folder / "README.md").read_text(encoding="utf-8").splitlines()
            or (folder / f"{stem}.yaml").exists()
            or (folder / "results" / experiment / run_id).exists())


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

    phase = args.phase or ("exploratory" if args.protocol == "custom" else "precheck")
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    index = 1
    while not args.run_id and run_exists(recipe_path, exp_name, f"{today}-r{index:02d}"):
        index += 1
    run_id = args.run_id or f"{today}-r{index:02d}"
    if not RUN_ID_RE.fullmatch(run_id):
        raise RecipeError(f"无效的 run_id '{run_id}'，应为 YYYYMMDD-rNN（如 20261229-r01）")
    if run_exists(recipe_path, exp_name, run_id):
        raise RecipeError(f"实验记录已存在: {exp_name}/{run_id}")
    if args.protocol == "custom":
        if args.cards is not None and args.cards < 1:
            raise RecipeError("--cards 须为正整数")
        run = dict(experiment_name=exp_name, run_id=run_id, protocol="custom",
                   profile=args.profile, phase=phase, cards=args.cards)
        if not sync_report(recipe_path, check_only=False, new_run=run):
            raise RecipeError("无法定位实验报告区域")
        print(f"已在方案 README 登记 {exp_name} {run_id}，训练参数见 scripts/train.sh")
        return 0

    if args.cards is not None:
        raise RecipeError("rl-v1 请在验收记录的 hardware 中填写节点和卡数")
    stem = f"run-{exp_name}-{run_id}"
    placeholders = {
        "<MODEL>": model,
        "<TAG>": tg,
        "<RECIPE>": recipe_rel,
        "<EXPERIMENT_NAME>": exp_name,
        "<RUN_ID>": run_id,
        "<PROTOCOL>": args.protocol,
        "<PROFILE>": args.profile,
        "<PHASE>": phase,
        "<DATE>": f"{run_id[:4]}-{run_id[4:6]}-{run_id[6:8]}",
    }

    template = root / "templates" / "protocols" / "rl-v1.record.yaml"
    cfg_text = render_placeholders(template.read_text(encoding="utf-8"), placeholders)
    cfg = yaml.safe_load(cfg_text)
    cfg["recipe_commit"] = try_git_head(root)
    rules = load_yaml(root / "templates" / "protocols" / "rl-v1.yaml")
    phase_rules = rules["phases"].get(phase)
    if phase_rules:
        cfg["training"]["seeds"] = list(phase_rules["seeds"])
        cfg["training"]["steps"] = phase_rules["steps"]
        if phase == "standard":
            cfg["evaluation"]["sample_count"] = phase_rules["eval_size"]
            cfg["evaluation"]["checkpoint_steps"] = list(phase_rules["evaluate_at"])
            cfg["evaluation"]["primary_metric"] = phase_rules["metric"]
            cfg["measurement"]["first_step"] = phase_rules["timing_steps_inclusive"][0]
            cfg["measurement"]["last_step"] = phase_rules["timing_steps_inclusive"][1]
    write_text_lf(recipe_path / f"{stem}.yaml", yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    try:
        if not sync_report(recipe_path, check_only=False):
            raise RecipeError("无法定位实验报告区域")
    except RecipeError:
        # Roll back only this invocation's new configuration on an invalid report block.
        (recipe_path / f"{stem}.yaml").unlink()
        raise
    print(f"已创建 models/{recipe_rel}/{stem}.yaml，填写后通过 report 导入实测摘要")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    family, model, recipe, *_ = parse_recipe_id(args.recipe)
    folder = Path(args.root).resolve() / "models" / family / model / recipe
    if not (folder / "README.md").is_file() or not TOKEN_RE.fullmatch(args.experiment) or not RUN_ID_RE.fullmatch(args.run_id):
        raise RecipeError("请检查方案、实验名和运行编号")
    if not sync_report(folder, check_only=False, update=f"run-{args.experiment}-{args.run_id}"):
        raise RecipeError("无法定位实验报告区域")
    print("已更新方案 README 与轻量 SVG 图表，未保存逐步输入。")
    return 0


def cmd_capture_env(args: argparse.Namespace) -> int:
    """Capture live Ascend NPU & Python env summary into manifest.yaml (no env/ archive files)."""
    root = Path(args.root).resolve()
    family, model, recipe_dir, _, _, _, _ = parse_recipe_id(args.recipe)
    recipe_rel = f"{family}/{model}/{recipe_dir}"
    recipe_path = root / "models" / recipe_rel
    manifest_path = recipe_path / "manifest.yaml"
    if not manifest_path.is_file():
        raise RecipeError(f"方案清单不存在: {manifest_path}")

    manifest = load_yaml(manifest_path)
    repos = manifest.get("repos") or {}
    env_cur = manifest.get("env") or {}

    base_snapshot_data: dict[str, Any] | None = None
    inferred_base_freeze: Path | None = None
    if args.base_snapshot:
        bs_path = Path(args.base_snapshot)
        if not bs_path.is_file():
            raise RecipeError(f"基准环境快照文件不存在: {bs_path}")
        try:
            base_snapshot_data = json.loads(bs_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RecipeError(f"基准环境快照 JSON 解析失败 ({bs_path}): {exc}") from exc
        sibling_freeze = bs_path.parent / "pip-freeze.txt"
        if not args.base_freeze and sibling_freeze.is_file():
            inferred_base_freeze = sibling_freeze

    search_paths = args.site_path if args.site_path else None
    verify_only = {normalize_pkg_name(p) for p in args.verify_packages} if args.verify_packages else None
    snapshot, freeze_text = capture_env_snapshot(
        manifest_repos=repos,
        mode=args.mode or env_cur.get("mode"),
        image=args.image or env_cur.get("image"),
        image_id=args.image_id or env_cur.get("image_id"),
        npu=args.npu,
        cards=args.cards,
        cann=args.cann,
        driver=args.driver,
        base_snapshot=base_snapshot_data,
        search_paths=search_paths,
        verify_records=not args.no_record_verify,
        verify_only_packages=verify_only,
        skip_system_probe=args.skip_system_probe,
    )

    # Live PEP 610 cross-check: ensure every editable source repo is tracked & consistent with manifest.yaml.
    norm_repos = {normalize_pkg_name(k): (k, v) for k, v in repos.items()}
    commit_to_repo = {
        v.get("commit"): k for k, v in repos.items() if isinstance(v, dict) and isinstance(v.get("commit"), str)
    }
    editable_norm_names: set[str] = set()
    for ed in snapshot.get("editable_packages") or []:
        pkg = str(ed.get("package") or "<unknown>")
        editable_norm_names.add(normalize_pkg_name(pkg))
        if not ed.get("git"):
            raise RecipeError(f"检测到非 Git 管理的 editable 包 '{pkg}'，无法可复现归档")
        rkey = ed.get("repo_key")
        if rkey not in repos:
            matched = norm_repos.get(normalize_pkg_name(pkg))
            rkey = matched[0] if matched else commit_to_repo.get(ed.get("commit"))
        if not rkey or rkey not in repos:
            raise RecipeError(
                f"检测到未在 manifest.yaml repos 登记的 editable 源码包 '{pkg}'（commit={ed.get('commit')}），"
                "请先在 manifest.yaml 中补充该仓库条目"
            )
        spec = repos[rkey]
        if spec.get("commit") is None and ed.get("commit"):
            spec["commit"] = ed["commit"]
        elif spec.get("commit") and ed.get("commit") and spec["commit"] != ed["commit"]:
            raise RecipeError(
                f"editable 包 '{pkg}' 的实测 commit ({ed['commit']}) 与 manifest.yaml repos.{rkey}.commit ({spec['commit']}) 不一致"
            )
        if ed.get("dirty") and spec.get("patch") is None:
            raise RecipeError(
                f"editable 包 '{pkg}' 存在未提交改动 (dirty=true)，禁止将 manifest.yaml repos.{rkey}.patch 设为 null（请先提交上游或导出补丁）"
            )

    # Optional incremental diff against base freeze (merges real added/changed packages into manifest.yaml env.packages).
    diff_payload: dict[str, Any] = {}
    base_freeze_path = Path(args.base_freeze) if args.base_freeze else inferred_base_freeze
    if base_freeze_path is not None:
        if not base_freeze_path.is_file():
            raise RecipeError(f"基准 freeze 文件不存在: {base_freeze_path}")
        diff_payload["pip_diff"] = compute_freeze_diff(base_freeze_path.read_text(encoding="utf-8"), freeze_text)
    if args.container:
        try:
            diff_payload["container_fs_diff"] = collect_docker_diff(args.container)
        except RuntimeError as exc:
            raise RecipeError(str(exc)) from exc

    # Optional external debug dump (never written inside models/<recipe>/).
    if args.dump_dir:
        dump_dir = Path(args.dump_dir).resolve()
        try:
            dump_dir.relative_to(recipe_path)
            raise RecipeError(f"--dump-dir 不能指向方案目录内部 ({dump_dir})，请输出到仓库外临时目录")
        except ValueError:
            pass
        dump_dir.mkdir(parents=True, exist_ok=True)
        write_text_lf(dump_dir / "snapshot.json", json.dumps(snapshot, indent=2, ensure_ascii=False))
        write_text_lf(dump_dir / "pip-freeze.txt", freeze_text)
        if diff_payload:
            write_text_lf(dump_dir / "env-diff.json", json.dumps(diff_payload, indent=2, ensure_ascii=False))

    # Consolidate concise, high-signal environment facts directly into manifest.yaml.
    env_block = dict(env_cur)
    env_block["mode"] = snapshot["mode"]
    if snapshot["mode"] == "host":
        env_block["image"] = None
        env_block["image_id"] = None
    else:
        if snapshot["image"].get("name"):
            env_block["image"] = snapshot["image"]["name"]
        if snapshot["image"].get("id"):
            env_block["image_id"] = snapshot["image"]["id"]

    os_val = args.os or (snapshot.get("host") or {}).get("os")
    if os_val:
        env_block["os"] = os_val
    for key in ("npu", "cann", "driver"):
        if snapshot["ascend"].get(key):
            env_block[key] = snapshot["ascend"][key]
    if snapshot.get("python"):
        env_block["python"] = snapshot["python"]

    key_pkgs = snapshot.get("key_packages") or {}
    norm_key_pkgs = {normalize_pkg_name(k): (k, v) for k, v in key_pkgs.items()}
    if "torch" in norm_key_pkgs:
        env_block["torch"] = norm_key_pkgs["torch"][1]
    if "torch-npu" in norm_key_pkgs:
        env_block["torch_npu"] = norm_key_pkgs["torch-npu"][1]

    packages: dict[str, str] = {}
    for norm_k, (orig_k, ver) in sorted(norm_key_pkgs.items()):
        if norm_k in ("torch", "torch-npu") or norm_k in editable_norm_names:
            continue
        packages[orig_k] = ver
    pip_diff = diff_payload.get("pip_diff") or {}
    for pkg, ver in (pip_diff.get("added") or {}).items():
        if pkg not in ("torch", "torch-npu") and pkg not in editable_norm_names and pkg not in {normalize_pkg_name(k) for k in packages}:
            packages[pkg] = ver
    for pkg, chg in (pip_diff.get("changed") or {}).items():
        if pkg not in ("torch", "torch-npu") and pkg not in editable_norm_names:
            packages[pkg] = chg["to"]
    env_block["packages"] = dict(sorted(packages.items(), key=lambda kv: kv[0].lower()))

    if "new_site_modifications" in snapshot:
        active_mods = snapshot["new_site_modifications"]
    else:
        active_mods = snapshot["modified_site_packages"]
    env_block["site_modifications"] = summarize_site_modifications(active_mods)

    ordered_env = {
        k: env_block.get(k, {} if k == "packages" else ([] if k == "site_modifications" else None))
        for k in (
            "mode",
            "image",
            "image_id",
            "os",
            "npu",
            "cann",
            "driver",
            "python",
            "torch",
            "torch_npu",
            "packages",
            "site_modifications",
        )
    }
    manifest["env"] = ordered_env
    write_text_lf(manifest_path, dump_manifest(manifest))
    sync_all_indexes(root)

    ed_cnt = len(snapshot["editable_packages"])
    mod_summary = env_block["site_modifications"]
    if "new_site_modifications" in snapshot:
        inh_cnt = len(snapshot.get("inherited_site_modifications") or [])
        print(
            f"已将环境摘要写入 models/{recipe_rel}/manifest.yaml（mode={snapshot['mode']}，"
            f"editable 仓 {ed_cnt} 个已核验，新增 site-packages 改动 {len(mod_summary)} 包，底座固有 {inh_cnt} 处）"
        )
    else:
        print(
            f"已将环境摘要写入 models/{recipe_rel}/manifest.yaml（mode={snapshot['mode']}，"
            f"editable 仓 {ed_cnt} 个已核验，site-packages 改动 {len(mod_summary)} 包）"
        )
    if mod_summary:
        print(
            f"警告: 检测到 site-packages RECORD 差异 ({', '.join(mod_summary)})；"
            "若为底座固有覆盖请传 --base-snapshot 过滤！",
            file=sys.stderr,
        )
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

    # Phase 1: Validate all repos and collect patches in memory before touching disk.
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

    # Phase 2: Atomic write.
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
    sync_all_indexes(root)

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

    mode_label = "0-patch" if not has_patches else "含补丁"
    print(f"恢复与校验通过 ({mode_label}): {out_dir}")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    if args.check:
        if not sync_root_readme_block(root, check_only=True):
            print("错误: 根 README.md 的模型列表与清单不一致或缺少 AUTO-MODELS 标记，请运行 `python -m tools.recipe index`。", file=sys.stderr)
            return 1
        for model_readme in sorted((root / "models").glob("*/*/README.md")):
            if not sync_model_readme_block(model_readme, model_readme.parent, check_only=True):
                rel = model_readme.relative_to(root).as_posix()
                print(
                    f"错误: {rel} 的「支持的特性与后端」与清单不一致或缺少 AUTO-RECIPES 标记，请运行 `python -m tools.recipe index`。",
                    file=sys.stderr,
                )
                return 1
        for path in sorted((root / "models").glob("*/*/*/README.md")):
            if not sync_report(path.parent, check_only=True):
                raise RecipeError(f"{path}: 实验报告不同步，请运行 python -m tools.recipe index")
        print("首页模型列表、模型页特性表和实验报告一致。")
        return 0

    sync_all_indexes(root)
    print("已更新首页模型列表、模型页特性表和实验报告。")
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
            errors.append(
                f"{prefix}: coverage {key} 的 fallback 不允许大于 {rules['acceptance']['mxfp8_fallback_count_max']}"
            )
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


def parse_verification_status_cell(cell_text: str) -> tuple[dict[str, str], list[str]]:
    """Parse '源码恢复：通过 · 环境核验：通过 · 预检：未执行 · 训练验证：未执行'."""
    stages: dict[str, str] = {}
    problems: list[str] = []
    parts = [p.strip() for p in re.split(r"[·；;，,]+", cell_text) if p.strip()]
    for part in parts:
        match = re.match(r"^(.+?)[：:]\s*(.+)$", part)
        if not match:
            problems.append(f"无法解析验收状态片段 '{part}'（应为 '<阶段>：<状态>'）")
            continue
        stage = match.group(1).strip().strip("*` ")
        raw_val = match.group(2).strip().strip("*` ")
        status_token = re.sub(r"[（(][^）)]*[）)]$", "", raw_val).strip().strip("*` ")
        if stage in stages:
            problems.append(f"验收状态重复填写阶段 '{stage}'")
            continue
        if status_token not in VALID_VERIFY_CELL_STATUSES:
            problems.append(
                f"验收状态 '{stage}：{raw_val}' 无效，仅允许 {sorted(VALID_VERIFY_CELL_STATUSES)}"
            )
        stages[stage] = status_token
    missing_stages = [s for s in OVERVIEW_VERIFY_STAGES if s not in stages]
    if missing_stages:
        problems.append(f"验收状态缺少必选阶段 {missing_stages}")
    return stages, problems


def check_overview_table(
    readme_path: Path,
    root: Path,
    errors: list[str],
    *,
    status: str | None = None,
) -> None:
    rel = readme_path.relative_to(root).as_posix()
    body = extract_h2_section_body(readme_path.read_text(encoding="utf-8"), "实验概览")
    if body is None:
        return
    table_lines = [ln.strip() for ln in strip_fenced_blocks(body).splitlines() if ln.strip().startswith("|")]
    if len(table_lines) < 3:
        errors.append(f"{rel}: '## 实验概览' 必须包含带数据行的 Markdown 表格，禁止改为纯散文")
        return
    rows: dict[str, str] = {}
    for row in table_lines[2:]:
        cells = [c.strip() for c in row.strip("|").split("|")]
        if len(cells) < 2:
            errors.append(f"{rel}: '## 实验概览' 表格每行须包含 2 列（项目 | 实测摘要）")
            continue
        key = cells[0].strip("*` ")
        val = cells[1].strip()
        if not val:
            errors.append(f"{rel}: '## 实验概览' 的 '{key}' 行不能为空")
        rows[key] = val

    missing = [k for k in OVERVIEW_REQUIRED_ROWS if k not in rows]
    if missing:
        errors.append(f"{rel}: '## 实验概览' 表格缺少必选行 {missing}")
    if "验收状态" not in rows:
        return

    stages, problems = parse_verification_status_cell(rows["验收状态"])
    for problem in problems:
        errors.append(f"{rel}: '## 实验概览' {problem}")

    if status == "verified" and not problems:
        failed = [s for s, v in stages.items() if v == "失败"]
        if failed:
            errors.append(f"{rel}: verified 方案不允许存在失败的验收阶段 {failed}")
        for required_pass in ("源码恢复", "环境核验", "训练验证"):
            if stages.get(required_pass) != "通过":
                errors.append(
                    f"{rel}: verified 方案的验收状态 '{required_pass}' 必须为「通过」（当前为 '{stages.get(required_pass)}'）"
                )


def check_env_archive(
    folder: Path,
    data: dict[str, Any],
    errors: list[str],
    prefix: str,
) -> None:
    """Validate consolidated manifest.yaml env metadata and forbid bloated env/ dumps."""
    if (folder / "env").exists():
        errors.append(f"{prefix}/env: 不再归档独立 env/ 目录，请通过 capture-env 将环境摘要写入 manifest.yaml")

    env_block = data.get("env") or {}
    site_mods = env_block.get("site_modifications") or []
    if site_mods:
        if data["status"] == "verified":
            errors.append(
                f"{prefix}/manifest.yaml: env.site_modifications 非空 ({', '.join(site_mods)})，"
                "verified 方案禁止包含未归档的 site-packages 原地改动（若为底座固有覆盖请通过 --base-snapshot 过滤）"
            )
        elif (folder / "README.md").is_file():
            limits_body = extract_h2_section_body((folder / "README.md").read_text(encoding="utf-8"), "异常与结论边界") or ""
            for item in site_mods:
                pkg = str(item).split(" ", 1)[0].strip()
                if pkg and pkg not in limits_body:
                    errors.append(
                        f"{prefix}/manifest.yaml: env.site_modifications 包含 '{item}'，必须在 README.md 的 '## 异常与结论边界' 中说明"
                    )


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
        recipe_tpl / "patches" / "README.md",
        recipe_tpl / "scripts" / "train.sh",
        tpl_root / "protocols" / "rl-v1.record.yaml",
    ]
    for path in required:
        if not path.is_file():
            errors.append(f"缺少模板文件: {path.relative_to(root).as_posix()}")

    if (model_tpl / "README.md").is_file():
        txt = (model_tpl / "README.md").read_text(encoding="utf-8")
        h2 = extract_h2_headings(txt)
        if h2 != MODEL_HEADINGS:
            errors.append(f"模型模板章节不符: 实际 {h2} != 规范 {MODEL_HEADINGS}")
        if AUTO_RECIPES_START not in txt or AUTO_RECIPES_END not in txt:
            errors.append("模型模板缺少 AUTO-RECIPES 起止标记")
    if (recipe_tpl / "README.md").is_file():
        txt = (recipe_tpl / "README.md").read_text(encoding="utf-8")
        h2 = extract_h2_headings(txt)
        if h2 != RECIPE_HEADINGS:
            errors.append(f"方案模板章节不符: 实际 {h2} != 规范 {RECIPE_HEADINGS}")
        check_overview_table(recipe_tpl / "README.md", root, errors)
        perf_section = extract_h2_section_body(txt, "精度与性能") or ""
        if (
            txt.count(report.START) != 1
            or txt.count(report.END) != 1
            or report.START not in perf_section
            or report.END not in perf_section
            or txt.index(report.START) > txt.index(report.END)
        ):
            errors.append("方案模板的 '## 精度与性能' 缺少唯一且有序的 AUTO-RUNS 起止标记")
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
    if (models_root / "README.md").exists():
        errors.append("models/README.md: 已取消独立模型总索引，请删除该文件并运行 `python -m tools.recipe index` 同步根 README.md")

    seen_models: dict[str, str] = {}
    for family_dir in sorted(p for p in models_root.iterdir() if p.is_dir()):
        if not FAMILY_MODEL_RE.match(family_dir.name):
            errors.append(f"models/{family_dir.name}: 无效的系列目录名")
            continue
        if (family_dir / "README.md").exists():
            errors.append(f"models/{family_dir.name}/README.md: 模型系列目录不建 README，请直接维护具体模型 README")
        for model_dir in sorted(p for p in family_dir.iterdir() if p.is_dir()):
            if not FAMILY_MODEL_RE.match(model_dir.name):
                errors.append(f"models/{family_dir.name}/{model_dir.name}: 无效的模型目录名")
                continue
            model_key = model_dir.name.lower()
            model_rel = f"{family_dir.name}/{model_dir.name}"
            if model_key in seen_models:
                errors.append(
                    f"models/{model_rel}: 模型名 '{model_dir.name}' 与 'models/{seen_models[model_key]}' 重复，首页索引要求模型名全仓唯一"
                )
            else:
                seen_models[model_key] = model_rel
            model_readme = model_dir / "README.md"
            if not model_readme.is_file():
                errors.append(f"{model_dir.relative_to(root).as_posix()}: 缺少模型级 README.md")
            else:
                txt = model_readme.read_text(encoding="utf-8")
                h2 = extract_h2_headings(txt)
                if h2 != MODEL_HEADINGS:
                    errors.append(
                        f"{model_readme.relative_to(root).as_posix()}: 二级标题不符，实际 {h2}，应为 {MODEL_HEADINGS}"
                    )
                if strict_index and not sync_model_readme_block(model_readme, model_dir, check_only=True):
                    errors.append(
                        f"{model_readme.relative_to(root).as_posix()}: '## 支持的特性与后端' 与清单不同步或缺少 AUTO-RECIPES 标记，请运行 `python -m tools.recipe index`"
                    )
                check_links(model_readme, root, errors)
                scan_sanitization(model_readme, root, errors)

            recipe_dirs = sorted(p for p in model_dir.iterdir() if p.is_dir())
            if not recipe_dirs:
                errors.append(f"{model_dir.relative_to(root).as_posix()}: 模型目录下没有任何方案目录")
            for recipe_dir in recipe_dirs:
                if not (recipe_dir / "manifest.yaml").is_file():
                    errors.append(f"{recipe_dir.relative_to(root).as_posix()}: 缺少 manifest.yaml")

    run_paths: dict[tuple[str, str, str], str] = {}
    passed_rl_v1: dict[tuple[str, str, str], dict[str, Any]] = {}

    for manifest_path in sorted(models_root.glob("*/*/*/manifest.yaml")):
        folder = manifest_path.parent
        rel_recipe = folder.relative_to(models_root).as_posix()
        prefix = f"models/{rel_recipe}"

        # Required baseline files (NO Dockerfile required; patches/ optional for 0-patch).
        for req_file in ("README.md", "manifest.yaml"):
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
        else:
            if env.get("mode") is not None and env["mode"] not in VALID_ENV_MODES:
                errors.append(f"{prefix}/manifest.yaml: env.mode 须为 {sorted(VALID_ENV_MODES)} 之一")
            if env.get("image_id") is not None and (
                not isinstance(env["image_id"], str) or not IMAGE_ID_RE.match(env["image_id"])
            ):
                errors.append(f"{prefix}/manifest.yaml: env.image_id 须为 sha256:<64位小写十六进制>")
            if not isinstance(env.get("packages"), dict):
                errors.append(f"{prefix}/manifest.yaml: env.packages 必须为映射")
            site_mods = env.get("site_modifications")
            if not isinstance(site_mods, list) or any(not isinstance(x, str) or not x.strip() for x in site_mods):
                errors.append(f"{prefix}/manifest.yaml: env.site_modifications 必须为非空字符串列表")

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
            url, commit, patch_rel, upstream = spec["url"], spec["commit"], spec["patch"], spec["upstream"]
            if url is not None and (not isinstance(url, str) or not ALLOWED_URL_RE.match(url) or URL_CRED_RE.search(url)):
                errors.append(f"{prefix}/manifest.yaml: repos.{rname}.url 格式不合法或含凭据: {url!r}")
            if upstream is not None and (
                not isinstance(upstream, str) or not ALLOWED_URL_RE.match(upstream) or URL_CRED_RE.search(upstream)
            ):
                errors.append(f"{prefix}/manifest.yaml: repos.{rname}.upstream 格式不合法或含凭据: {upstream!r}")
            norm_rname = normalize_pkg_name(rname)
            if url is not None and norm_rname in KNOWN_OFFICIAL_PREFIXES:
                official_prefixes = KNOWN_OFFICIAL_PREFIXES[norm_rname]
                if not any(url.lower().startswith(p.lower()) for p in official_prefixes) and upstream is None:
                    errors.append(
                        f"{prefix}/manifest.yaml: repos.{rname}.url ({url}) 为非官方组织仓库，请填写 repos.{rname}.upstream 标明官方上游地址"
                    )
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

        # Patches & lock.json validation (0-patch first-class support).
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

        # Recipe README heading, H1, overview/verification table, link, and sanitization checks.
        recipe_readme = folder / "README.md"
        if recipe_readme.is_file():
            readme_text = recipe_readme.read_text(encoding="utf-8")
            first_non_empty = next((ln.strip() for ln in readme_text.splitlines() if ln.strip()), "")
            expected_h1_prefix = f"# {data['model']} · "
            if not first_non_empty.startswith(expected_h1_prefix):
                errors.append(f"{prefix}/README.md: 一级标题须以 '{expected_h1_prefix}' 开头")
            h2 = extract_h2_headings(readme_text)
            if h2 != RECIPE_HEADINGS:
                errors.append(f"{prefix}/README.md: 二级标题不符，实际 {h2}，应为 {RECIPE_HEADINGS}")
            check_overview_table(recipe_readme, root, errors, status=data["status"])
            check_links(recipe_readme, root, errors)
            scan_sanitization(recipe_readme, root, errors)

        # Consolidated manifest.yaml env & site_modifications checks (forbids bloated env/ dir).
        check_env_archive(folder, data, errors, prefix)

        # Sanitization scan on manifest and scripts/.
        scan_sanitization(manifest_path, root, errors)
        if (folder / "scripts").is_dir():
            for script_file in sorted((folder / "scripts").rglob("*")):
                if script_file.is_file():
                    scan_sanitization(script_file, root, errors)

        # Verified strictness checks (supports image / container / self-installed host environments).
        if data["status"] == "verified":
            if isinstance(env, dict):
                mode = env.get("mode")
                has_reg_digest = isinstance(env.get("image"), str) and bool(IMAGE_DIGEST_RE.search(env["image"]))
                has_local_id = isinstance(env.get("image_id"), str) and bool(IMAGE_ID_RE.match(env["image_id"]))
                if mode == "host":
                    if not isinstance(env.get("os"), str) or not env["os"].strip():
                        errors.append(f"{prefix}/manifest.yaml: env.mode=host 的 verified 方案须填写 env.os")
                elif mode == "image":
                    if not has_reg_digest:
                        errors.append(
                            f"{prefix}/manifest.yaml: env.mode=image 的 verified 方案须在 env.image 固定 @sha256 摘要"
                        )
                elif mode == "container":
                    if not (has_reg_digest or has_local_id):
                        errors.append(
                            f"{prefix}/manifest.yaml: env.mode=container 的 verified 方案须固定 env.image_id 或 env.image(@sha256)"
                        )
                else:
                    errors.append(
                        f"{prefix}/manifest.yaml: verified 方案必须填写 env.mode（{sorted(VALID_ENV_MODES)}）"
                    )
                for ekey in ("npu", "cann", "driver", "python", "torch", "torch_npu"):
                    if not isinstance(env.get(ekey), str) or not env[ekey].strip():
                        errors.append(f"{prefix}/manifest.yaml: verified 方案的 env.{ekey} 不能为空")
            for rname, spec in repos.items():
                if not spec.get("url") or not spec.get("commit"):
                    errors.append(f"{prefix}/manifest.yaml: verified 方案的 repos.{rname} 必须锁定 url 和 commit")
            if not entrypoints:
                errors.append(f"{prefix}/manifest.yaml: verified 方案必须提供至少一个 entrypoints 入口")
            docs_to_scan = [recipe_readme]
            if (patches_dir / "README.md").is_file():
                docs_to_scan.append(patches_dir / "README.md")
            for doc in docs_to_scan:
                if doc.is_file():
                    doc_body = strip_fenced_blocks(doc.read_text(encoding="utf-8"))
                    for marker in VERIFIED_FORBIDDEN_MARKERS:
                        if marker in doc_body:
                            errors.append(f"{doc.relative_to(root).as_posix()}: verified 方案不允许残留占位符 '{marker}'")

        configs = [(path, None, None) for path in sorted(folder.glob("run-*.yaml"))]
        for attachment in folder.iterdir():
            name = attachment.name.lower()
            if attachment.is_file() and (name.startswith("metrics.") or (name.startswith("run-") and name.endswith(".csv"))):
                errors.append(f"{prefix}/{attachment.name}: 方案根目录不保留指标文件，请通过 report 导入")
        for attachment in folder.glob("run-*"):
            if attachment.is_file():
                if attachment.stat().st_size > MAX_RESULT_FILE_BYTES:
                    errors.append(f"{prefix}/{attachment.name}: 结果附件超过单文件上限 512 KiB")
                else:
                    scan_sanitization(attachment, root, errors)
        if recipe_readme.is_file():
            try:
                if not sync_report(folder, check_only=True) and strict_index:
                    errors.append(f"{prefix}/README.md: 实验报告不同步，请运行 python -m tools.recipe index")
            except RecipeError as exc:
                errors.append(str(exc))

        assets_dir = folder / "assets"
        if assets_dir.is_dir():
            referenced_svgs = set(report.extract_svg_refs(recipe_readme.read_text(encoding="utf-8"))) if recipe_readme.is_file() else set()
            for asset_path in sorted(assets_dir.rglob("*")):
                if not asset_path.is_file():
                    continue
                rel_asset = asset_path.relative_to(folder).as_posix()
                if asset_path.parent != assets_dir or asset_path.suffix.lower() != ".svg":
                    errors.append(f"{prefix}/{rel_asset}: assets/ 仅允许存放由 report 生成的 .svg 矢量图")
                    continue
                if asset_path.stat().st_size > MAX_RESULT_FILE_BYTES:
                    errors.append(f"{prefix}/{rel_asset}: 图表文件超过单文件上限 {MAX_RESULT_FILE_BYTES // 1024} KiB")
                else:
                    scan_sanitization(asset_path, root, errors)
                if rel_asset not in referenced_svgs:
                    errors.append(f"{prefix}/{rel_asset}: 未被 README.md 引用的孤立图表文件，请清理或重新运行 report")

        # Continue validating archived runs created before inline reports.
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

            # Enforce size limit and sanitization on ALL files under results/ (e.g. metrics.csv).
            for res_file in sorted(results_dir.rglob("*")):
                if not res_file.is_file():
                    continue
                if res_file.stat().st_size > MAX_RESULT_FILE_BYTES:
                    rel_f = res_file.relative_to(root).as_posix()
                    errors.append(f"{rel_f}: 结果附件超过单文件上限 {MAX_RESULT_FILE_BYTES // 1024} KiB，禁止提交原始日志或大文件")
                scan_sanitization(res_file, root, errors)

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

                for fname in ("README.md", "config.yaml"):
                    rel_link = (run_dir / fname).relative_to(results_dir).as_posix()
                    if index_text and f"({rel_link})" not in index_text:
                        errors.append(f"{prefix}/results/README.md: 缺少指向 '{rel_link}' 的链接")

                configs.append((cfg_path, run_dir.parent.name, run_dir.name))

        for cfg_path, legacy_exp, legacy_id in configs:
            if cfg_path.stat().st_size > MAX_RESULT_FILE_BYTES:
                continue
            run_prefix = cfg_path.relative_to(root).as_posix()
            cfg = load_yaml(cfg_path)
            if not isinstance(cfg, dict):
                errors.append(f"{run_prefix}: 内容必须为 YAML 映射")
                continue
            summary = cfg.get("summary")
            if not legacy_exp and ("metrics_file" in cfg or (isinstance(summary, dict) and "metrics_file" in summary)):
                errors.append(f"{run_prefix}: 不保留 metrics_file，请通过 report 导入")
            exp_name = legacy_exp or cfg.get("experiment_name")
            run_id = legacy_id or cfg.get("run_id")
            if not isinstance(exp_name, str) or not TOKEN_RE.fullmatch(exp_name) or not isinstance(run_id, str):
                errors.append(f"{run_prefix}: 无效的实验名或运行编号")
                continue
            key = (rel_recipe, exp_name, run_id)
            if key in run_paths:
                errors.append(f"{run_prefix}: 重复实验记录 {key}")
            run_paths[key] = run_prefix
            if cfg.get("recipe") != rel_recipe:
                errors.append(f"{run_prefix}: recipe 应为 '{rel_recipe}'")
            if cfg.get("experiment_name") != exp_name:
                errors.append(f"{run_prefix}: experiment_name 与记录标识不符")
            if cfg.get("run_id") != run_id or not RUN_ID_RE.match(run_id):
                errors.append(f"{run_prefix}: run_id 无效或与记录标识不符")
            if cfg.get("verdict") not in VALID_VERDICTS:
                errors.append(f"{run_prefix}: verdict 必须为 pass / fail / unverified")
            protocol = cfg.get("protocol")
            if protocol not in VALID_PROTOCOLS:
                errors.append(f"{run_prefix}: protocol 必须为 custom 或 rl-v1")

            if cfg.get("verdict") == "pass":
                if protocol == "custom":
                    if not isinstance(cfg.get("recipe_commit"), str) or not SHA40_RE.match(cfg["recipe_commit"]):
                        errors.append(f"{run_prefix}: pass 记录必须锁定 40 位 recipe_commit")
                    if not (cfg.get("image") or cfg.get("image_id") or cfg.get("image_digest")):
                        errors.append(f"{run_prefix}: pass 记录必须填写 image 或 image_id")
                    if not (cfg.get("hardware") or {}).get("npu"):
                        errors.append(f"{run_prefix}: pass 记录必须填写 hardware.npu")
                    tr = cfg.get("training") or {}
                    steps_done = tr.get("steps_completed") if "steps_completed" in tr else tr.get("steps")
                    if not tr.get("dataset") or not isinstance(steps_done, int) or steps_done <= 0:
                        errors.append(
                            f"{run_prefix}: custom pass 记录必须填写 training.dataset 和正整数 steps_completed"
                        )
                    if not (cfg.get("commands") or {}).get("launch"):
                        errors.append(f"{run_prefix}: pass 记录必须填写 commands.launch")
                elif protocol == "rl-v1":
                    passed_rl_v1[(rel_recipe, exp_name, run_id)] = cfg

    # Cross-run validation for passed rl-v1 records.
    for key, cfg in passed_rl_v1.items():
        run_prefix = run_paths[key]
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

    # Root README index freshness check.
    root_readme = root / "README.md"
    if not root_readme.is_file():
        errors.append("缺少仓库根 README.md")
    else:
        root_txt = root_readme.read_text(encoding="utf-8")
        if (
            root_txt.count(AUTO_MODELS_START) != 1
            or root_txt.count(AUTO_MODELS_END) != 1
            or root_txt.index(AUTO_MODELS_START) >= root_txt.index(AUTO_MODELS_END)
        ):
            errors.append("根 README.md 缺少唯一且有序的 AUTO-MODELS 起止标记")
        elif strict_index and not sync_root_readme_block(root, check_only=True):
            errors.append("根 README.md 的模型列表与当前清单不同步，请运行 `python -m tools.recipe index`")

    # PR scope guard: model archive PRs (touching models/<Family>/<Model>/...) must not edit framework files.
    if pr_files:
        norm_files = [f.replace("\\", "/").lstrip("./") for f in pr_files if f.strip()]
        touches_models = any(
            f.startswith("models/") and f not in {"models/README.md", "models/.gitkeep"}
            for f in norm_files
        )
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
        description="Ascend NPU rl_recipe 归档、环境捕获、恢复、索引与校验工具",
    )
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help="仓库根目录路径（默认自动检测）")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="从 templates/ 初始化新模型方案")
    p_init.add_argument("recipe", help="方案 ID，如 Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base")
    p_init.add_argument("--no-patches", action="store_true", help="0-patch 方案（不生成 patches/ 目录）")
    p_init.add_argument("--framework", help="显式指定 framework")
    p_init.add_argument("--training", help="显式指定 training")
    p_init.add_argument("--rollout", help="显式指定 rollout")
    p_init.add_argument("--tag", help="显式指定 tag")
    p_init.set_defaults(func=cmd_init)

    p_env = sub.add_parser("capture-env", help="在实测 NPU 环境自动核验 PEP610/376 并将精简环境摘要写入 manifest.yaml")
    p_env.add_argument("recipe", help="方案 ID")
    p_env.add_argument("--mode", choices=sorted(VALID_ENV_MODES), help="环境形态：image（可拉取镜像）/ container（离线镜像或容器）/ host（宿主机自装）")
    p_env.add_argument("--image", help="镜像名/tag 或 @sha256 仓库摘要（mode=host 时可省略）")
    p_env.add_argument("--image-id", help="离线镜像/容器场景下的本地 sha256:<64位> Image ID")
    p_env.add_argument("--os", help="显式指定操作系统标识（如 Ubuntu 22.04.5 LTS）")
    p_env.add_argument("--npu", help="显式指定 NPU 型号（如 Ascend 950DT）")
    p_env.add_argument("--cards", type=int, help="显式指定 NPU 卡数")
    p_env.add_argument("--cann", help="显式指定 CANN 版本")
    p_env.add_argument("--driver", help="显式指定驱动/HDK 版本")
    p_env.add_argument("--base-snapshot", help="基准环境的 snapshot.json（过滤底座固有 RECORD 差异，并自动寻找同目录 pip-freeze.txt）")
    p_env.add_argument("--base-freeze", help="基准环境的 pip freeze / pip list --format=json / env_probe pip-freeze.txt 路径")
    p_env.add_argument("--container", help="宿主机上传入运行中的容器 ID/名称，附加过滤后的 docker diff（仅随 --dump-dir 导出）")
    p_env.add_argument("--dump-dir", help="可选：将全量 snapshot.json / pip-freeze.txt / env-diff.json 导出到仓库外目录供本地排查")
    p_env.add_argument("--site-path", nargs="*", help="指定扫描的 site-packages 路径（默认当前 Python 环境）")
    p_env.add_argument("--verify-packages", nargs="*", help="仅对指定包执行 PEP 376 RECORD 完整性校验")
    p_env.add_argument("--no-record-verify", action="store_true", help="跳过 PEP 376 RECORD 哈希校验")
    p_env.add_argument("--skip-system-probe", action="store_true", help="跳过 npu-smi 与本地 CANN 文件系统探测")
    p_env.set_defaults(func=cmd_capture_env)

    p_run = sub.add_parser("new-run", help="在方案 README 登记实验")
    p_run.add_argument("recipe", help="方案 ID")
    p_run.add_argument("experiment", help="实验名（小写标识，如 geo3k-grpo）")
    p_run.add_argument("--run-id", help="运行编号，默认自动生成当天 UTC 编号 YYYYMMDD-rNN")
    p_run.add_argument("--cards", type=int, help="custom 实测总卡数，用于计算单卡吞吐")
    p_run.add_argument("--protocol", choices=sorted(VALID_PROTOCOLS), default="custom")
    p_run.add_argument("--profile", choices=["base", "mxfp8-ffn", "mxfp8-linear"], default="base")
    p_run.add_argument("--phase", choices=["precheck", "standard", "exploratory"], default=None)
    p_run.set_defaults(func=cmd_new_run)

    p_report = sub.add_parser("report", help="从标准输入读取脱敏数值，在方案 README 生成轻量 SVG 曲线与统计表")
    p_report.add_argument("recipe", help="方案 ID")
    p_report.add_argument("experiment", help="实验名")
    p_report.add_argument("run_id", help="运行编号 YYYYMMDD-rNN")
    p_report.set_defaults(func=cmd_report)

    p_snap = sub.add_parser("snapshot", help="从本地源仓库导出补丁并生成 patches/lock.json（支持 0-patch）")
    p_snap.add_argument("recipe", help="方案 ID")
    p_snap.add_argument("--src", required=True, help="各源仓库的共同父目录（<src>/<repo>）")
    p_snap.add_argument("--allow-overwrite", action="store_true", help="允许更新或清理已有补丁文件")
    p_snap.add_argument("--prune-empty-patches", action="store_true", help="0-patch 时自动删除 patches/ 目录")
    p_snap.set_defaults(func=cmd_snapshot)

    p_rest = sub.add_parser("restore", help="按 manifest.yaml 与可选 lock.json 恢复并校验多仓源码")
    p_rest.add_argument("recipe", help="方案 ID")
    p_rest.add_argument("--out", required=True, help="全新目标输出目录（如 workspace/<recipe>）")
    p_rest.add_argument("--local-src", help="离线恢复时的本地源仓库父目录")
    p_rest.set_defaults(func=cmd_restore)

    p_idx = sub.add_parser("index", help="扫描 models/ 同步首页模型列表、模型页特性表与实验报告")
    p_idx.add_argument("--check", action="store_true", help="仅校验是否一致，不改写文件")
    p_idx.set_defaults(func=cmd_index)

    p_chk = sub.add_parser("check", help="校验模板、结构、文档表格、环境快照交叉一致性、补丁哈希、脱敏与协议")
    p_chk.add_argument("--strict-index", action="store_true", help="同时校验首页模型列表、模型页特性表和实验报告同步")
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
