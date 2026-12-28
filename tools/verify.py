"""Reconstruct the archive in a temporary directory, then discard it."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from recipe import load_recipe, run
from setup import restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", help="model/recipe")
    parser.add_argument("--source", type=Path, help="fetch from local repositories")
    args = parser.parse_args()
    folder, data = load_recipe(args.recipe)
    with TemporaryDirectory() as tmp:
        restore(folder, data["repos"], Path(tmp) / "workspace", args.source)
    print(f"Verified {args.recipe}")


if __name__ == "__main__":
    run(main)
