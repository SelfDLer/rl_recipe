"""Archive committed and staged changes without editing the source checkouts."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from recipe import ROOT, git, load_recipe, run


def snapshot(source, base, output):
    if git(source, "rev-parse", "--show-prefix").strip():
        raise ValueError(f"Expected a Git repository root at {source}")
    status = git(
        source, "status", "--porcelain=v1", "-z", "--no-renames",
        "--untracked-files=normal", "--ignore-submodules=none",
    )
    if any(item and item[1:2] != b" " for item in status.split(b"\0")):
        raise ValueError(f"{source.name}: review unstaged or untracked files first")
    git(source, "merge-base", "--is-ancestor", base, "HEAD")
    tree = git(source, "write-tree").decode().strip()
    patch = git(
        source, "diff", "--binary", "--full-index", "--no-ext-diff", "--no-color",
        "--no-textconv", "--no-renames", "--src-prefix=a/", "--dst-prefix=b/",
        "--ignore-submodules=none", base, tree, "--",
    )
    if patch:
        (output / f"{source.name}.patch").write_bytes(patch)
    return {
        "commit": base,
        "tree": tree,
        "patch_sha256": hashlib.sha256(patch).hexdigest() if patch else None,
    }


def export(folder, repos, source, replace):
    dest = folder / "patches"
    if dest.is_symlink():
        raise ValueError("Refusing to write through a patches symlink")
    if dest.exists() and any(dest.iterdir()):
        if not replace:
            raise ValueError("Archive exists. Review it and pass --replace to update")
        lock_file = dest / "lock.json"
        previous = json.loads(lock_file.read_text(encoding="utf-8")) if lock_file.is_file() else None
        if not isinstance(previous, dict):
            raise ValueError("Refusing to replace an unmanaged patches directory")
        managed = {"lock.json"} | {f"{name}.patch" for name in previous}
        if any(not p.is_file() or p.name not in managed for p in dest.iterdir()):
            raise ValueError("Refusing to replace an unmanaged patches directory")

    # Finish every repository before swapping the archive into place.
    with TemporaryDirectory(dir=folder) as tmp:
        new = Path(tmp) / "new"
        old = Path(tmp) / "old"
        new.mkdir()
        lock = {}
        for name, spec in repos.items():
            lock[name] = snapshot(source / name, spec["commit"], new)
            print(f"{name}: {lock[name]['tree']}")
        (new / "lock.json").write_bytes((json.dumps(lock, indent=2) + "\n").encode())
        if dest.exists():
            dest.rename(old)
        try:
            new.rename(dest)
        except OSError:
            if old.exists():
                old.rename(dest)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", help="model/recipe")
    parser.add_argument("--source", type=Path, help="parent of the source repositories")
    parser.add_argument("--replace", action="store_true", help="replace a generated archive")
    args = parser.parse_args()
    folder, data = load_recipe(args.recipe)
    source = args.source or ROOT / "workspace" / args.recipe
    export(folder, data["repos"], source, args.replace)
    print(f"Archived {args.recipe}. Review patches before sharing.")


if __name__ == "__main__":
    run(main)
