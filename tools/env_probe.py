"""Pure-stdlib Ascend NPU & Python environment snapshot probe.

Captures reproducible, sanitized environment facts directly from a live NPU
container so Agents never rely on memory or manual transcription:
  1. Ascend NPU / CANN / Driver versions (desensitized).
  2. Full Python package freeze + PEP 610 direct_url discovery (editable git
     repos with commit/dirty status, local wheels, VCS installs).
  3. PEP 376 dist-info/RECORD SHA-256 verification to catch in-place edits
     inside site-packages (.py / .so / .pyd) even without a base image.
  4. Whitelisted NPU/RL runtime env vars (auto-stripped of paths/IPs/secrets).
  5. Optional base-image pip-freeze diff and host `docker diff` filtering.
"""

from __future__ import annotations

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
from urllib.parse import urlparse
from urllib.request import url2pathname

KEY_PACKAGES_DEFAULT = (
    "torch",
    "torch-npu",
    "torch_npu",
    "transformers",
    "ray",
    "verl",
    "vllm",
    "vllm-ascend",
    "sglang",
    "sgl-kernel-npu",
    "fsdp-turbo",
    "fsdp_turbo",
    "mindspeed",
    "triton",
    "accelerate",
    "peft",
    "datasets",
    "tokenizers",
    "safetensors",
    "causal-conv1d",
)

LOADED_MODULES_DEFAULT = (
    "torch",
    "torch_npu",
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
        # Only keep git-relative filename (never host path).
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
        if norm in key_set:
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
            fname = Path(parsed_path).name if parsed_path else "archive"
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


def parse_freeze_lines(text: str) -> tuple[dict[str, str], dict[str, str]]:
    """Parse pip-freeze.txt into (pkg -> version, pkg -> non-pypi marker comment)."""
    versions: dict[str, str] = {}
    markers: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        comment = ""
        if "#" in line:
            line, comment = line.split("#", 1)
            line = line.strip()
            comment = comment.strip()
        if "==" in line:
            name, ver = line.split("==", 1)
            norm = normalize_pkg_name(name.strip())
            versions[norm] = ver.strip()
            if comment:
                markers[norm] = comment
        elif " @ " in line:
            name, rest = line.split(" @ ", 1)
            norm = normalize_pkg_name(name.strip())
            versions[norm] = "direct"
            markers[norm] = rest.strip()
    return versions, markers


def compute_freeze_diff(base_freeze_text: str, current_freeze_text: str) -> dict[str, Any]:
    base_vers, _ = parse_freeze_lines(base_freeze_text)
    cur_vers, cur_markers = parse_freeze_lines(current_freeze_text)

    added = {pkg: cur_vers[pkg] for pkg in sorted(set(cur_vers) - set(base_vers))}
    removed = {pkg: base_vers[pkg] for pkg in sorted(set(base_vers) - set(cur_vers))}
    changed = {
        pkg: {"from": base_vers[pkg], "to": cur_vers[pkg]}
        for pkg in sorted(set(cur_vers) & set(base_vers))
        if base_vers[pkg] != cur_vers[pkg]
    }
    non_pypi_overrides = {pkg: cur_markers[pkg] for pkg in sorted(cur_markers)}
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
    image: str | None = None,
    image_id: str | None = None,
    npu: str | None = None,
    cards: int | None = None,
    cann: str | None = None,
    driver: str | None = None,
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

    snapshot: dict[str, Any] = {
        "schema_version": 1,
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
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
    freeze_text = "\n".join(dist_info["freeze_lines"]) + ("\n" if dist_info["freeze_lines"] else "")
    return snapshot, freeze_text
