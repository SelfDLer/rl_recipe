"""Shared manifest and Git operations for the recipe commands."""

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import yaml


ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile("[a-z0-9][a-z0-9._-]*")
SHA = re.compile("[0-9a-f]{40}")


def valid_name(value):
    return isinstance(value, str) and NAME.fullmatch(value)


def valid_url(value):
    if not isinstance(value, str) or any(c.isspace() for c in value):
        return False
    if re.fullmatch("git@[A-Za-z0-9][A-Za-z0-9.-]*:[A-Za-z0-9._/-]+", value):
        return True
    url = urlsplit(value)
    return (
        url.scheme in ("https", "ssh")
        and url.hostname
        and url.path
        and url.password is None
        and not url.query
        and not url.fragment
        and (url.scheme == "ssh" or url.username is None)
    )


def load_recipe(recipe):
    parts = recipe.split("/")
    if len(parts) != 2 or not all(map(valid_name, parts)):
        raise ValueError("Expected a recipe ID like demo/vllm-veomni-lowp")
    folder = ROOT / "models" / recipe
    data = yaml.safe_load((folder / "manifest.yaml").read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("model") != parts[0]:
        raise ValueError("manifest.model must match the model directory")
    variants = data.get("variants", [])
    if not isinstance(variants, list) or not all(map(valid_name, variants)):
        raise ValueError("variants must be a list of names")
    repos = data.get("repos")
    if not isinstance(repos, dict) or not repos:
        raise ValueError("repos must be a non-empty mapping")
    for name, spec in repos.items():
        if not valid_name(name) or not isinstance(spec, dict):
            raise ValueError(f"Invalid repository entry: {name}")
        if not valid_url(spec.get("url")):
            raise ValueError(f"{name}: use an HTTPS or SSH URL without credentials")
        sha = spec.get("commit")
        if not isinstance(sha, str) or not SHA.fullmatch(sha):
            raise ValueError(f"{name}: commit must be a full, lowercase Git SHA-1")
    for role in ("rollout", "training"):
        if not valid_name(data.get(role)) or data[role] not in repos:
            raise ValueError(f"{role} must name a repository in repos")
    entries = data.get("entrypoints", {})
    if not isinstance(entries, dict):
        raise ValueError("entrypoints must be a mapping")
    for key, entry in entries.items():
        repo = entry.get("repo") if isinstance(entry, dict) else None
        if not valid_name(repo) or repo not in repos:
            raise ValueError(f"Unknown repository in entrypoint {key}")
        if not isinstance(entry.get("command"), str) or not entry["command"].strip():
            raise ValueError(f"Missing command in entrypoint {key}")
    return folder, data


def git(path, *args, payload=None):
    result = subprocess.run(
        ["git", "-C", str(path), *args], input=payload, capture_output=True
    )
    if result.returncode:
        reason = result.stderr.decode(errors="replace").strip()
        if args[0] == "merge-base" and result.returncode == 1:
            reason = "Base commit is not an ancestor of HEAD. Check the base or fetch more history."
        raise ValueError(f"{path.name}: git {args[0]} failed. {reason}")
    return result.stdout


def run(main):
    try:
        main()
    except (ValueError, OSError, yaml.YAMLError) as error:
        sys.exit(f"Error: {error}")
