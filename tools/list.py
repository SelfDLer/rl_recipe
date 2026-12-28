"""List recipes, optionally filtered by model."""

import argparse

from recipe import ROOT, load_recipe, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?")
    args = parser.parse_args()
    models = ROOT / "models"
    print("RECIPE  ROLLOUT  TRAINING  VARIANTS  ARCHIVED")
    for path in sorted(models.glob("*/*/manifest.yaml")):
        recipe = path.parent.relative_to(models).as_posix()
        if args.model and recipe.split("/")[0] != args.model:
            continue
        folder, data = load_recipe(recipe)
        variants = ",".join(data.get("variants", [])) or "baseline"
        archived = "yes" if (folder / "patches" / "lock.json").is_file() else "no"
        print(recipe, data["rollout"], data["training"], variants, archived, sep="  ")


if __name__ == "__main__":
    run(main)
