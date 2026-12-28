"""Restore a recipe in a new workspace and check every Git tree."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from recipe import ROOT, SHA, git, load_recipe, run


def read_lock(folder, repos):
    patches = folder / "patches"
    lock = json.loads((patches / "lock.json").read_text(encoding="utf-8"))
    if not isinstance(lock, dict) or lock.keys() != repos.keys():
        raise ValueError("Repository list differs from patches/lock.json")
    expected = set()
    for name, spec in repos.items():
        row = lock[name]
        if not isinstance(row, dict) or row.get("commit") != spec["commit"]:
            raise ValueError(f"{name}: base commit differs from patches/lock.json")
        if not SHA.fullmatch(str(row.get("tree"))) or "patch_sha256" not in row:
            raise ValueError(f"{name}: invalid lock entry")
        if row["patch_sha256"] is not None:
            expected.add(f"{name}.patch")
    if expected != {p.name for p in patches.glob("*.patch")}:
        raise ValueError("Missing or unexpected patch files")
    return lock


def restore(folder, repos, target, source):
    if target.exists() or target.is_symlink():
        raise ValueError(f"Destination already exists: {target}")
    lock = read_lock(folder, repos)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "checkout"
        staging.mkdir()
        for name, spec in repos.items():
            row = lock[name]
            patch = None
            if row["patch_sha256"] is not None:
                patch = (folder / "patches" / f"{name}.patch").read_bytes()
                if hashlib.sha256(patch).hexdigest() != row["patch_sha256"]:
                    raise ValueError(f"{name}: patch checksum mismatch")

            repo = staging / name
            repo.mkdir()
            git(repo, "init", "--quiet")
            git(repo, "config", "core.autocrlf", "false")
            git(repo, "config", "core.longpaths", "true")
            git(repo, "remote", "add", "origin", spec["url"])
            remote = (source / name).resolve(strict=True).as_posix() if source else "origin"
            git(repo, "fetch", "--no-tags", "--depth=1", remote, spec["commit"])
            git(repo, "checkout", "--quiet", "--detach", spec["commit"])
            if patch is not None:
                git(repo, "apply", "--index", "--whitespace=nowarn", "-", payload=patch)
            tree = git(repo, "write-tree").decode().strip()
            if tree != row["tree"]:
                raise ValueError(f"{name}: restored tree {tree} differs from archive")
            # The index can match even when checkout could not write some paths.
            changed = git(repo, "diff", "--no-ext-diff", "--name-only", "-z", "--")
            if changed:
                first = changed.split(b"\0", 1)[0].decode(errors="replace")
                raise ValueError(f"{name}: incomplete checkout or changed file: {first}")
            print(f"{name}: verified {tree}")
        staging.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", help="model/recipe")
    parser.add_argument("--source", type=Path, help="fetch from local repositories")
    parser.add_argument("--output", type=Path, help="destination, must not exist")
    args = parser.parse_args()
    folder, data = load_recipe(args.recipe)
    target = args.output or ROOT / "workspace" / args.recipe
    restore(folder, data["repos"], target, args.source)
    print(f"Restored {args.recipe} in {target.as_posix()}")
    for key, entry in data.get("entrypoints", {}).items():
        print(f"{key} (from {entry['repo']}): {entry['command']}")


if __name__ == "__main__":
    run(main)
