"""Pure-stdlib Ascend NPU & Python environment snapshot probe.

Works identically across pullable registry images, offline Docker containers,
and bare-metal / Conda / venv self-installed NPU hosts (zero third-party deps):
  1. Ascend NPU / CANN / Driver versions + lightweight OS/glibc/python_env info.
  2. Full Python package freeze + PEP 610 direct_url discovery (editable git
     repos with commit/dirty status, local wheels, VCS installs).
  3. PEP 376 dist-info/RECORD SHA-256 verification to catch in-place edits
     inside site-packages (.py / .so / .pyd), optionally diffed against a base
     snapshot to separate inherited baseline overlays from new edits.
  4. Whitelisted NPU/RL runtime env vars (auto-stripped of paths/IPs/secrets).
  5. Clean incremental diff against base freeze (raw `pip freeze`, `pip list
     --format=json`, or `env_probe` output) and optional host `docker diff`.

Can also be invoked standalone without PyYAML to capture a baseline snapshot:
  python -m tools.env_probe --out /tmp/base-env
"""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import hashlib
import importlib.metadata as importlib_metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

KEY_PACKAGES_DEFAULT = (
    "torch",
    "torch-npu",
    "torch_npu",
    "triton",
    "triton-ascend",
    "transformers",
    "ray",
    "verl",
    "vllm",
    "vllm-ascend",
    "sglang",
    "sgl-kernel-npu",
    "fsdp-turbo",
    "fsdp_turbo",
    "fsdpturbo",
    "mindspeed",
    "mindspeed-rl",
    "mindspeed-llm",
    "mindspeed-mm",
    "mindspeed-core-ms",
    "memfabric-hybrid",
    "mindie",
    "torchair",
    "flag-gems",
    "flaggems",
    "deep-ep",
    "deepep",
    "accelerate",
    "peft",
    "datasets",
    "tokenizers",
    "safetensors",
    "causal-conv1d",
)

# High-signal Ascend/NPU ecosystem keywords automatically captured into manifest.yaml env.packages
# (deliberately avoids matching internal CANN compiler wheels such as asc-op-*, auto-tune, te).
ASCEND_PACKAGE_KEYWORDS = (
    "ascend",
    "npu",
    "mindspeed",
    "mindie",
    "memfabric",
    "torchair",
    "fsdpturbo",
    "fsdp-turbo",
)

LOADED_MODULES_DEFAULT = (
    "torch",
    "torch_npu",
    "triton",
    "triton_ascend",
    "transformers",
    "ray",
    "verl",
    "fsdp_turbo",
    "vllm",
    "vllm_ascend",
    "sglang",
    "mindspeed",
)

ENV_VAR_ALLOW_PREFIXES = (
    "ASCEND_",
    "HCCL_",
    "TORCH_NPU_",
    "PYTORCH_NPU_",
    "VLLM_",
    "SGLANG_",
    "RAY_",
    "TASK_QUEUE_",
    "ATB_",
    "MINDIE_",
    "NPU_",
    "ACL_",
    "TBE_",
    "TE_",
    "LCCL_",
    "COMBINED_ENABLE",
    "CPU_AFFINITY_CONF",
)

ENV_VAR_DENY_SUBSTRINGS = (
    "TOKEN",
    "KEY",
    "SECRET",
    "PASS",
    "AUTH",
    "CRED",
    "COOKIE",
    "IP",
    "ADDR",
    "HOST",
    "ENDPOINT",
    "PROXY",
    "USER",
    "HOME",
    "PATH",
    "DIR",
    "FILE",
)

LOCAL_PATH_RE = re.compile(r"(?:/root/|/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\)")
PRIVATE_IP_RE = re.compile(
    r"(?:192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3})"
)
URL_CRED_RE = re.compile(r"(https?://)[^/\s:@]+:[^/\s:@]+@")
SDIST_VER_RE = re.compile(r"-([0-9][A-Za-z0-9.+_-]*)$")

DOCKER_DIFF_CRITICAL_MARKERS = (
    "/usr/local/Ascend/",
    "/usr/local/lib/",
    "site-packages/",
    "dist-packages/",
    "/opt/",
)
DOCKER_DIFF_IGNORE_MARKERS = (
    "__pycache__",
    ".pyc",
    "/.git/",
    "/logs/",
    "/tmp/",
    "/root/",
    "/home/",
    "/.cache/",
)

RECORD_CHECK_SUFFIXES = (".py", ".so", ".pyd")
MAX_RECORD_FILE_BYTES = 256 * 1024 * 1024


def normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def is_key_package(name: str, key_set: set[str] | None = None) -> bool:
    norm = normalize_pkg_name(name)
    lookup = key_set if key_set is not None else {normalize_pkg_name(p) for p in KEY_PACKAGES_DEFAULT}
    if norm in lookup:
        return True
    return any(kw in norm for kw in ASCEND_PACKAGE_KEYWORDS)


def sanitize_url(url: str | None) -> str | None:
    if not url:
        return None
    cleaned = URL_CRED_RE.sub(r"\1", url.strip())
    if LOCAL_PATH_RE.search(cleaned):
        return None
    return cleaned


def file_url_to_path(url: str) -> Path | None:
    parsed = urlparse(url)
    if parsed.scheme != "file":
        return None
    raw = url2pathname(parsed.path)
    if parsed.netloc and parsed.netloc != "localhost":
        raw = f"//{parsed.netloc}{raw}"
    return Path(raw)


def extract_version_from_archive(filename: str) -> str | None:
    """Extract package version from a PEP 427 wheel or standard sdist filename."""
    clean = unquote(filename).strip()
    if clean.endswith(".whl"):
        parts = clean[:-4].split("-")
        # PEP 427: {distribution}-{version}(-{build})?-{py}-{abi}-{platform}.whl
        if len(parts) >= 5 and parts[1]:
            return parts[1]
        return None
    for suffix in (".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".zip"):
        if clean.endswith(suffix):
            stem = clean[: -len(suffix)]
            m = SDIST_VER_RE.search(stem)
            return m.group(1) if m else None
    return None


def _git_output(directory: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(directory), *args],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def inspect_git_dir(directory: Path) -> dict[str, Any]:
    top = _git_output(directory, "rev-parse", "--show-toplevel")
    if not top:
        return {"git": False, "remote_url": None, "commit": None, "dirty": True, "dirty_files": []}
    repo_root = Path(top)
    commit = _git_output(repo_root, "rev-parse", "HEAD")
    remote_url = sanitize_url(_git_output(repo_root, "remote", "get-url", "origin"))
    porcelain = _git_output(repo_root, "status", "--porcelain", "--untracked-files=all") or ""
    dirty_files: list[str] = []
    for line in porcelain.splitlines():
        if not line.strip():
            continue
        entry = line[3:].strip() if len(line) > 3 else line.strip()
        if entry and not LOCAL_PATH_RE.search(entry):
            dirty_files.append(entry)
    return {
        "git": True,
        "repo_dir_name": repo_root.name,
        "remote_url": remote_url,
        "commit": commit,
        "dirty": bool(dirty_files),
        "dirty_files": dirty_files[:20],
    }


def compute_pep376_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return "sha256=" + base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode("ascii")


def verify_distribution_records(
    distributions: list[importlib_metadata.Distribution],
    editable_names: set[str],
    only_packages: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Verify PEP 376 RECORD SHA-256 hashes for non-editable site-packages."""
    modified: list[dict[str, Any]] = []
    seen_pkgs: set[str] = set()

    for dist in distributions:
        raw_name = dist.metadata.get("Name") if dist.metadata else None
        if not raw_name:
            continue
        norm = normalize_pkg_name(raw_name)
        if norm in seen_pkgs or norm in editable_names:
            continue
        seen_pkgs.add(norm)
        if only_packages is not None and norm not in only_packages:
            continue

        record_text = dist.read_text("RECORD")
        if not record_text:
            continue
        base_dir = Path(str(dist.locate_file("")))
        if not base_dir.is_dir():
            continue

        for row in csv.reader(record_text.splitlines()):
            if len(row) < 2:
                continue
            rel_path, hash_spec = row[0].strip(), row[1].strip()
            if not rel_path or not hash_spec.startswith("sha256="):
                continue
            rel_posix = rel_path.replace("\\", "/")
            if "__pycache__/" in rel_posix or rel_posix.endswith((".pyc", "RECORD")):
                continue
            if not rel_posix.endswith(RECORD_CHECK_SUFFIXES):
                continue
            if rel_posix.startswith("..") or Path(rel_posix).is_absolute():
                continue

            file_path = base_dir / rel_posix
            if not file_path.is_file():
                modified.append(
                    {
                        "package": raw_name,
                        "version": dist.version,
                        "file": rel_posix,
                        "reason": "missing",
                    }
                )
                continue
            try:
                if file_path.stat().st_size > MAX_RECORD_FILE_BYTES:
                    continue
                actual = compute_pep376_sha256(file_path)
            except OSError:
                continue
            if actual != hash_spec:
                modified.append(
                    {
                        "package": raw_name,
                        "version": dist.version,
                        "file": rel_posix,
                        "reason": "hash_mismatch",
                    }
                )

    modified.sort(key=lambda item: (item["package"].lower(), item["file"]))
    return modified


def split_site_modifications(
    current_mods: list[dict[str, Any]],
    base_mods: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split RECORD modifications into (inherited_from_base, newly_introduced)."""
    base_keys = {
        (normalize_pkg_name(str(item.get("package") or "")), str(item.get("file") or ""), str(item.get("reason") or ""))
        for item in base_mods
        if isinstance(item, dict)
    }
    inherited: list[dict[str, Any]] = []
    new_mods: list[dict[str, Any]] = []
    for item in current_mods:
        key = (
            normalize_pkg_name(str(item.get("package") or "")),
            str(item.get("file") or ""),
            str(item.get("reason") or ""),
        )
        if key in base_keys:
            inherited.append(item)
        else:
            new_mods.append(item)
    return inherited, new_mods


def summarize_site_modifications(mods: list[dict[str, Any]]) -> list[str]:
    """Summarize PEP 376 RECORD modifications into concise per-package lines for manifest.yaml."""
    counts: dict[str, int] = {}
    for item in mods:
        if not isinstance(item, dict):
            continue
        pkg = str(item.get("package") or "").strip()
        if not pkg:
            continue
        counts[pkg] = counts.get(pkg, 0) + 1
    summary: list[str] = []
    for pkg in sorted(counts, key=str.lower):
        cnt = counts[pkg]
        unit = "file" if cnt == 1 else "files"
        summary.append(f"{pkg} ({cnt} {unit})")
    return summary


def inspect_distributions(
    search_paths: list[str] | None = None,
    manifest_repos: dict[str, Any] | None = None,
    verify_records: bool = True,
    verify_only_packages: set[str] | None = None,
) -> dict[str, Any]:
    """Scan installed Python distributions using PEP 610 + PEP 376."""
    kwargs = {"path": search_paths} if search_paths is not None else {}
    dists = list(importlib_metadata.distributions(**kwargs))

    repo_lookup: dict[str, str] = {}
    url_lookup: dict[str, str] = {}
    if manifest_repos:
        for rkey, spec in manifest_repos.items():
            repo_lookup[normalize_pkg_name(rkey)] = rkey
            if isinstance(spec, dict) and isinstance(spec.get("url"), str):
                url_clean = spec["url"].rstrip("/").removesuffix(".git").lower()
                url_lookup[url_clean] = rkey

    all_packages: dict[str, str] = {}
    key_packages: dict[str, str] = {}
    editable_packages: list[dict[str, Any]] = []
    direct_url_packages: list[dict[str, Any]] = []
    freeze_lines: list[str] = []
    editable_names: set[str] = set()
    key_set = {normalize_pkg_name(p) for p in KEY_PACKAGES_DEFAULT}

    seen_norms: set[str] = set()
    sorted_dists = sorted(
        dists,
        key=lambda d: normalize_pkg_name((d.metadata.get("Name") if d.metadata else None) or ""),
    )

    for dist in sorted_dists:
        raw_name = dist.metadata.get("Name") if dist.metadata else None
        if not raw_name:
            continue
        norm = normalize_pkg_name(raw_name)
        if norm in seen_norms:
            continue
        seen_norms.add(norm)
        version = dist.version or "0.0.0"
        all_packages[raw_name] = version
        if is_key_package(norm, key_set):
            key_packages[raw_name] = version

        direct_raw = dist.read_text("direct_url.json")
        if not direct_raw:
            freeze_lines.append(f"{raw_name}=={version}")
            continue

        try:
            direct = json.loads(direct_raw)
        except json.JSONDecodeError:
            freeze_lines.append(f"{raw_name}=={version}")
            continue

        url = str(direct.get("url") or "")
        if "dir_info" in direct:
            editable_names.add(norm)
            local_dir = file_url_to_path(url)
            git_info = (
                inspect_git_dir(local_dir)
                if local_dir and local_dir.is_dir()
                else {"git": False, "remote_url": None, "commit": None, "dirty": True, "dirty_files": []}
            )
            matched_key = repo_lookup.get(norm)
            if not matched_key and git_info.get("repo_dir_name"):
                matched_key = repo_lookup.get(normalize_pkg_name(git_info["repo_dir_name"]))
            if not matched_key and git_info.get("remote_url"):
                url_clean = git_info["remote_url"].rstrip("/").removesuffix(".git").lower()
                matched_key = url_lookup.get(url_clean)

            entry = {
                "package": raw_name,
                "version": version,
                "editable": bool((direct.get("dir_info") or {}).get("editable", False)),
                "repo_key": matched_key,
                "git": git_info["git"],
                "remote_url": git_info.get("remote_url"),
                "commit": git_info.get("commit"),
                "dirty": git_info["dirty"],
                "dirty_files": git_info["dirty_files"],
            }
            editable_packages.append(entry)
            if entry["git"] and entry["commit"]:
                freeze_lines.append(
                    f"{raw_name}=={version}  # editable git:{entry['commit'][:12]} dirty={str(entry['dirty']).lower()}"
                )
            else:
                freeze_lines.append(f"{raw_name}=={version}  # editable local-unversioned")
        elif "vcs_info" in direct:
            vcs_info = direct["vcs_info"] or {}
            clean_url = sanitize_url(url)
            commit_id = vcs_info.get("commit_id")
            direct_url_packages.append(
                {
                    "package": raw_name,
                    "version": version,
                    "source_type": "vcs",
                    "vcs": vcs_info.get("vcs"),
                    "url": clean_url,
                    "commit": commit_id,
                }
            )
            freeze_lines.append(f"{raw_name}=={version}  # vcs:{clean_url or 'unknown'}@{commit_id or 'unknown'}")
        elif "archive_info" in direct:
            arch = direct["archive_info"] or {}
            parsed_path = urlparse(url).path
            fname = unquote(Path(parsed_path).name) if parsed_path else "archive"
            arch_hash = arch.get("hash")
            if not arch_hash and isinstance(arch.get("hashes"), dict):
                first_k = sorted(arch["hashes"])[0] if arch["hashes"] else None
                if first_k:
                    arch_hash = f"{first_k}={arch['hashes'][first_k]}"
            direct_url_packages.append(
                {
                    "package": raw_name,
                    "version": version,
                    "source_type": "wheel",
                    "archive_filename": fname,
                    "archive_hash": arch_hash,
                }
            )
            freeze_lines.append(f"{raw_name}=={version}  # wheel:{fname}")
        else:
            freeze_lines.append(f"{raw_name}=={version}")

    modified_site = (
        verify_distribution_records(sorted_dists, editable_names, only_packages=verify_only_packages)
        if verify_records
        else []
    )

    return {
        "all_packages": all_packages,
        "key_packages": key_packages,
        "editable_packages": editable_packages,
        "direct_url_packages": direct_url_packages,
        "modified_site_packages": modified_site,
        "freeze_lines": freeze_lines,
    }


def probe_loaded_modules(modules: tuple[str, ...] = LOADED_MODULES_DEFAULT) -> dict[str, dict[str, Any]]:
    """Inspect where key Python modules actually resolve from (site-packages vs editable)."""
    result: dict[str, dict[str, Any]] = {}
    for mod_name in modules:
        try:
            spec = importlib.util.find_spec(mod_name)
        except (ImportError, ValueError, ModuleNotFoundError):
            continue
        if spec is None or not spec.origin:
            continue
        origin_posix = str(spec.origin).replace("\\", "/")
        if "site-packages" in origin_posix or "dist-packages" in origin_posix:
            origin_type = "site-packages"
        elif origin_posix == "built-in":
            origin_type = "built-in"
        else:
            origin_type = "external-source"
        result[mod_name] = {"origin_type": origin_type}
    return result


def capture_whitelisted_env_vars(environ: dict[str, str] | None = None) -> dict[str, str]:
    src = environ if environ is not None else dict(os.environ)
    captured: dict[str, str] = {}
    for key in sorted(src):
        upper = key.upper()
        if not any(upper.startswith(p) for p in ENV_VAR_ALLOW_PREFIXES):
            continue
        if any(deny in upper for deny in ENV_VAR_DENY_SUBSTRINGS):
            continue
        val = str(src[key]).strip()
        if not val or LOCAL_PATH_RE.search(val) or PRIVATE_IP_RE.search(val):
            continue
        captured[key] = val
    return captured


def detect_host_runtime(environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Capture sanitized OS, glibc, and Python env type (for host/bare-metal & container clarity)."""
    src = environ if environ is not None else dict(os.environ)
    os_name: str | None = None
    os_release = Path("/etc/os-release")
    if os_release.is_file():
        try:
            for line in os_release.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("PRETTY_NAME="):
                    os_name = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
        except OSError:
            pass
    if not os_name:
        os_name = f"{platform.system()} {platform.release()}".strip()

    libc_name, libc_ver = platform.libc_ver()
    glibc = libc_ver if libc_name == "glibc" and libc_ver else None

    if src.get("CONDA_PREFIX"):
        py_env = "conda"
    elif src.get("VIRTUAL_ENV") or sys.prefix != sys.base_prefix:
        py_env = "venv"
    else:
        py_env = "system"

    return {
        "os": os_name,
        "glibc": glibc,
        "python_env": py_env,
    }


def parse_npu_smi_output(text: str) -> dict[str, Any]:
    """Parse desensitized chip model, card count, and driver version from `npu-smi info`."""
    driver: str | None = None
    m_drv = re.search(r"Version:\s*([A-Za-z0-9._-]+)", text)
    if m_drv:
        driver = m_drv.group(1)
    chips = re.findall(r"\|\s*\d+\s+(910[A-Za-z0-9_-]*|950[A-Za-z0-9_-]*|310[A-Za-z0-9_-]*|Ascend[A-Za-z0-9_-]*)\s*\|", text)
    npu_name = None
    if chips:
        chip = chips[0]
        npu_name = chip if chip.lower().startswith("ascend") else f"Ascend {chip}"
    return {
        "npu": npu_name,
        "cards": len(chips) if chips else None,
        "driver": driver,
    }


def detect_cann_info(toolkit_home: Path | None = None) -> dict[str, Any]:
    candidates: list[Path] = []
    if toolkit_home:
        candidates.append(toolkit_home)
    env_home = os.environ.get("ASCEND_TOOLKIT_HOME") or os.environ.get("ASCEND_HOME_PATH")
    if env_home:
        candidates.append(Path(env_home))
    candidates.append(Path("/usr/local/Ascend/ascend-toolkit/latest"))

    cann_version: str | None = None
    components: dict[str, str] = {}

    for root in candidates:
        if not root.is_dir():
            continue
        for info_name in ("version.cfg", "version.info", "ascend_toolkit_install.info"):
            for candidate in (root / info_name, *root.glob(f"*/{info_name}")):
                if not candidate.is_file():
                    continue
                try:
                    content = candidate.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for line in content.splitlines():
                    line = line.strip()
                    if "=" not in line or line.startswith("#"):
                        continue
                    k, v = (part.strip() for part in line.split("=", 1))
                    if not v:
                        continue
                    if k.lower() in ("version", "package_version", "runtime_running_version") and not cann_version:
                        cann_version = v.strip("[]")
                    elif len(components) < 12:
                        components[k] = v.strip("[]")
        if cann_version or components:
            break

    return {"cann": cann_version, "components": components}


def detect_ascend_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "npu": None,
        "cards": None,
        "driver": None,
        "cann": None,
        "components": {},
    }
    try:
        proc = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=10)
        if proc.returncode == 0 and proc.stdout:
            info.update(parse_npu_smi_output(proc.stdout))
    except (OSError, subprocess.SubprocessError):
        pass

    cann_data = detect_cann_info()
    info["cann"] = cann_data["cann"]
    info["components"] = cann_data["components"]
    return info


def parse_freeze_lines(text: str) -> tuple[dict[str, str | None], dict[str, str]]:
    """Parse pip-freeze / pip-list JSON / env_probe freeze text into (pkg -> version, pkg -> non-pypi marker).

    Supports:
      - `pip list --format=json` (`[{"name": "...", "version": "..."}]`)
      - `capture-env` lines (`pkg==ver  # wheel:foo-1.0-py3-none-any.whl`)
      - raw `pip freeze` direct-URL lines (`pkg @ file:///.../foo-1.0-py3-none-any.whl#sha256=...`)
      - raw `pip freeze` VCS / editable lines (`pkg @ git+https://...@sha`, `-e git+...#egg=pkg`)
    """
    stripped = text.lstrip()
    if stripped.startswith("["):
        try:
            items = json.loads(stripped)
        except json.JSONDecodeError:
            items = None
        if isinstance(items, list):
            versions: dict[str, str | None] = {}
            for row in items:
                if isinstance(row, dict) and row.get("name") and row.get("version"):
                    versions[normalize_pkg_name(str(row["name"]))] = str(row["version"]).strip()
            return versions, {}

    versions = {}
    markers: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        # Handle editable lines emitted by legacy `pip freeze`: `-e git+https://...@sha#egg=pkg`
        if line.startswith(("-e ", "--editable ")):
            spec = line.split(None, 1)[1].strip()
            m_egg = re.search(r"[#&]egg=([A-Za-z0-9._-]+)", spec)
            if m_egg:
                norm = normalize_pkg_name(m_egg.group(1))
                versions[norm] = None
                m_sha = re.search(r"@([0-9a-f]{7,40})(?:[#&]|$)", spec)
                markers[norm] = f"editable git:{m_sha.group(1)[:12]}" if m_sha else "editable"
            continue

        # Split trailing comment only when preceded by whitespace (preserve URL `#sha256=...` fragments).
        comment = ""
        m_comment = re.search(r"\s+#\s*(.*)$", line)
        if m_comment:
            comment = unquote(m_comment.group(1).strip())
            line = line[: m_comment.start()].strip()

        if "==" in line:
            name, ver = line.split("==", 1)
            norm = normalize_pkg_name(name.strip())
            versions[norm] = ver.strip()
            if comment:
                markers[norm] = comment
        elif " @ " in line:
            name, url_raw = line.split(" @ ", 1)
            norm = normalize_pkg_name(name.strip())
            url_clean = url_raw.strip()
            parsed = urlparse(url_clean)
            if parsed.scheme.startswith("git+") or url_clean.startswith("git+"):
                base_url = url_clean.split("#", 1)[0]
                if "@" in base_url:
                    repo_part, sha_part = base_url.rsplit("@", 1)
                    clean_repo = sanitize_url(repo_part.removeprefix("git+")) or "unknown"
                    markers[norm] = f"vcs:{clean_repo}@{sha_part}"
                else:
                    markers[norm] = f"vcs:{sanitize_url(base_url.removeprefix('git+')) or 'unknown'}"
                versions[norm] = None
            else:
                fname = unquote(Path(parsed.path).name) if parsed.path else ""
                wheel_ver = extract_version_from_archive(fname) if fname else None
                if fname and (fname.endswith((".whl", ".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".zip"))):
                    versions[norm] = wheel_ver
                    markers[norm] = f"wheel:{fname}"
                else:
                    versions[norm] = None
                    markers[norm] = "editable"
    return versions, markers


def compute_freeze_diff(base_freeze_text: str, current_freeze_text: str) -> dict[str, Any]:
    """Compute clean incremental package diff between base env and current env."""
    base_vers, base_markers = parse_freeze_lines(base_freeze_text)
    cur_vers, cur_markers = parse_freeze_lines(current_freeze_text)

    added = {pkg: (cur_vers[pkg] or cur_markers.get(pkg, "unknown")) for pkg in sorted(set(cur_vers) - set(base_vers))}
    removed = {
        pkg: (base_vers[pkg] or base_markers.get(pkg, "unknown")) for pkg in sorted(set(base_vers) - set(cur_vers))
    }

    changed: dict[str, dict[str, str]] = {}
    for pkg in sorted(set(cur_vers) & set(base_vers)):
        b_mark = base_markers.get(pkg)
        c_mark = cur_markers.get(pkg)
        # Identical wheel/VCS/editable marker means the exact same artifact was inherited unchanged.
        if b_mark and c_mark and b_mark == c_mark:
            continue
        b_ver = base_vers[pkg]
        c_ver = cur_vers[pkg]
        if b_ver is not None and c_ver is not None and b_ver != c_ver:
            changed[pkg] = {"from": b_ver, "to": c_ver}

    # Only report non-PyPI packages that are NEW or CHANGED relative to base (eliminates base CANN wheel noise).
    non_pypi_overrides = {
        pkg: cur_markers[pkg]
        for pkg in sorted(cur_markers)
        if base_markers.get(pkg) != cur_markers[pkg]
    }
    return {
        "added": added,
        "removed": removed,
        "changed": changed,
        "non_pypi_overrides": non_pypi_overrides,
    }


def filter_docker_diff_lines(raw_text: str) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {"added": [], "modified": [], "deleted": []}
    code_map = {"A": "added", "C": "modified", "D": "deleted"}
    for line in raw_text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or parts[0] not in code_map:
            continue
        path = parts[1].strip()
        if any(ig in path for ig in DOCKER_DIFF_IGNORE_MARKERS):
            continue
        if not any(m in path for m in DOCKER_DIFF_CRITICAL_MARKERS):
            continue
        buckets[code_map[parts[0]]].append(path)
    for k in buckets:
        buckets[k] = sorted(set(buckets[k]))[:200]
    return buckets


def collect_docker_diff(container_id: str) -> dict[str, list[str]]:
    proc = subprocess.run(["docker", "diff", container_id], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"docker diff {container_id} 失败: {proc.stderr.strip()}")
    return filter_docker_diff_lines(proc.stdout)


def capture_env_snapshot(
    manifest_repos: dict[str, Any] | None = None,
    *,
    mode: str | None = None,
    image: str | None = None,
    image_id: str | None = None,
    npu: str | None = None,
    cards: int | None = None,
    cann: str | None = None,
    driver: str | None = None,
    base_snapshot: dict[str, Any] | None = None,
    search_paths: list[str] | None = None,
    verify_records: bool = True,
    verify_only_packages: set[str] | None = None,
    environ: dict[str, str] | None = None,
    skip_system_probe: bool = False,
) -> tuple[dict[str, Any], str]:
    """Build sanitized (snapshot_dict, pip_freeze_text) tuple."""
    dist_info = inspect_distributions(
        search_paths=search_paths,
        manifest_repos=manifest_repos,
        verify_records=verify_records,
        verify_only_packages=verify_only_packages,
    )
    ascend = (
        {"npu": None, "cards": None, "driver": None, "cann": None, "components": {}}
        if skip_system_probe
        else detect_ascend_info()
    )
    if npu is not None:
        ascend["npu"] = npu
    if cards is not None:
        ascend["cards"] = cards
    if cann is not None:
        ascend["cann"] = cann
    if driver is not None:
        ascend["driver"] = driver

    effective_mode = mode
    if not effective_mode:
        if image and "@sha256:" in image:
            effective_mode = "image"
        elif image or image_id:
            effective_mode = "container"
        else:
            effective_mode = "host"

    snapshot: dict[str, Any] = {
        "schema_version": 1,
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": effective_mode,
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
        "host": (
            {"os": None, "glibc": None, "python_env": "system"}
            if skip_system_probe
            else detect_host_runtime(environ=environ)
        ),
        "image": {
            "name": image,
            "id": image_id,
        },
        "ascend": ascend,
        "key_packages": dist_info["key_packages"],
        "editable_packages": dist_info["editable_packages"],
        "direct_url_packages": dist_info["direct_url_packages"],
        "modified_site_packages": dist_info["modified_site_packages"],
        "loaded_modules": {} if skip_system_probe else probe_loaded_modules(),
        "env_vars": capture_whitelisted_env_vars(environ=environ),
    }

    if base_snapshot is not None:
        base_mods = base_snapshot.get("modified_site_packages") or []
        inherited, new_mods = split_site_modifications(dist_info["modified_site_packages"], base_mods)
        snapshot["inherited_site_modifications"] = inherited
        snapshot["new_site_modifications"] = new_mods

    freeze_text = "\n".join(dist_info["freeze_lines"]) + ("\n" if dist_info["freeze_lines"] else "")
    return snapshot, freeze_text


def _standalone_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.env_probe",
        description="零第三方依赖的 Ascend NPU 基准环境探针（输出 snapshot.json 与 pip-freeze.txt）",
    )
    parser.add_argument("--out", required=True, help="输出目录（写入 snapshot.json 和 pip-freeze.txt）")
    parser.add_argument("--mode", choices=["image", "container", "host"], help="环境形态")
    parser.add_argument("--image", help="镜像名/tag 或 @sha256 摘要")
    parser.add_argument("--image-id", help="本地镜像 ID (sha256:...)")
    parser.add_argument("--npu", help="显式指定 NPU 型号")
    parser.add_argument("--cards", type=int, help="显式指定 NPU 卡数")
    parser.add_argument("--cann", help="显式指定 CANN 版本")
    parser.add_argument("--driver", help="显式指定驱动版本")
    parser.add_argument("--site-path", nargs="*", help="指定扫描的 site-packages 路径")
    parser.add_argument("--no-record-verify", action="store_true", help="跳过 PEP 376 RECORD 哈希校验")
    parser.add_argument("--skip-system-probe", action="store_true", help="跳过 npu-smi 与系统探测")
    args = parser.parse_args(argv)

    snapshot, freeze_text = capture_env_snapshot(
        mode=args.mode,
        image=args.image,
        image_id=args.image_id,
        npu=args.npu,
        cards=args.cards,
        cann=args.cann,
        driver=args.driver,
        search_paths=args.site_path if args.site_path else None,
        verify_records=not args.no_record_verify,
        skip_system_probe=args.skip_system_probe,
    )
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "snapshot.json").write_bytes((json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    (out_dir / "pip-freeze.txt").write_bytes(freeze_text.encode("utf-8"))
    print(f"已导出基准环境快照: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_standalone_main())
