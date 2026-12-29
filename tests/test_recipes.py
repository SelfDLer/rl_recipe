"""Check template/model layout consistency and run demo CPU entrypoints offline."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEMO_SPECS = [
    (
        "Demo/Demo-1.0/verl-veomni-vllm-base",
        "base",
        [],
        [("smoke", 1, 0.5302364826202393), ("train", 32, 0.920434832572937)],
    ),
    (
        "Demo/Demo-1.0/verl-veomni-vllm-lowp",
        "lowp",
        ["lowp"],
        [("smoke", 1, 0.5302734375), ("train", 32, 0.92041015625)],
    ),
]
TAG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
MANIFEST_KEYS = {
    "model",
    "status",
    "framework",
    "training",
    "rollout",
    "tag",
    "features",
    "repos",
    "entrypoints",
}
REPO_KEYS = {"url", "commit", "patch"}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args]).decode().strip()


class TemplateTest(unittest.TestCase):
    def assert_recipe_layout(self, folder, require_dockerignore=False):
        self.assertTrue((folder.parent / "README.md").is_file(), f"Missing model README for {folder}")
        self.assertTrue((folder / "README.md").is_file(), f"Missing recipe README in {folder}")
        self.assertTrue((folder / "manifest.yaml").is_file(), f"Missing manifest.yaml in {folder}")
        self.assertTrue((folder / "Dockerfile").is_file(), f"Missing Dockerfile in {folder}")
        self.assertTrue((folder / "patches/README.md").is_file(), f"Missing patches/README.md in {folder}")
        self.assertTrue((folder / "scripts").is_dir(), f"Missing scripts/ in {folder}")
        if require_dockerignore:
            self.assertTrue((folder / "Dockerfile.dockerignore").is_file())

    def test_demo_templates_match_model_layout(self):
        for recipe, expected_tag, expected_features, _ in DEMO_SPECS:
            folder = ROOT / "templates" / recipe
            with self.subTest(recipe=recipe):
                self.assert_recipe_layout(folder, require_dockerignore=True)

                data = yaml.safe_load((folder / "manifest.yaml").read_bytes())
                self.assertEqual(set(data), MANIFEST_KEYS)
                self.assertEqual(data["model"], folder.parent.name)
                self.assertEqual(data["status"], "verified")
                self.assertEqual(data["framework"], "verl")
                self.assertEqual(data["training"], "veomni")
                self.assertEqual(data["rollout"], "vllm")
                self.assertEqual(data["tag"], expected_tag)
                self.assertRegex(data["tag"], TAG_RE)
                self.assertEqual(data["features"], expected_features)
                expected_dir = f"{data['framework']}-{data['training']}-{data['rollout']}-{data['tag']}"
                self.assertEqual(folder.name, expected_dir)

                self.assertEqual(set(data["repos"]), {"verl", "vllm", "veomni"})
                for name, spec in data["repos"].items():
                    self.assertEqual(set(spec), REPO_KEYS)
                    self.assertEqual(spec["patch"], f"patches/{name}.patch")
                    self.assertTrue((folder / spec["patch"]).is_file())
                self.assertEqual(set(data["entrypoints"]), {"smoke", "train"})

                readme = (folder / "README.md").read_text(encoding="utf-8")
                for name, spec in data["repos"].items():
                    self.assertIn(f"{name} {spec['url']} {spec['commit']}", readme.splitlines())

                dockerfile = (folder / "Dockerfile").read_text(encoding="utf-8")
                self.assertRegex(dockerfile, r"^FROM python:[^@]+@sha256:[a-f0-9]{64}\n")

    def test_demo_experiment_results(self):
        for recipe, *_ in DEMO_SPECS:
            results = ROOT / "templates" / recipe / "results"
            with self.subTest(recipe=recipe):
                index = (results / "README.md").read_text(encoding="utf-8")
                for name in ("README.md", "config.yaml"):
                    self.assertTrue((results / "_template" / name).is_file())
                    self.assertIn(f"(_template/{name})", index)
                template = yaml.safe_load((results / "_template/config.yaml").read_bytes())
                for key in ("experiment_name", "run_id"):
                    self.assertIsNone(template[key])
                reports = {p.parent for p in results.glob("*/*/README.md")}
                configs = {p.parent for p in results.glob("*/*/config.yaml")}
                self.assertEqual(reports, configs)
                for run in sorted(reports):
                    config = yaml.safe_load((run / "config.yaml").read_bytes())
                    self.assertEqual(config["recipe"], recipe)
                    self.assertEqual(config["experiment_name"], run.parent.name)
                    self.assertEqual(config["run_id"], run.name)
                    for name in ("README.md", "config.yaml"):
                        self.assertIn(f"({(run / name).relative_to(results).as_posix()})", index)

    def test_models_follow_unified_layout(self):
        manifests = sorted((ROOT / "models").glob("*/*/*/manifest.yaml"))
        self.assertTrue(manifests, "Missing model manifests")
        for manifest_path in manifests:
            folder = manifest_path.parent
            with self.subTest(recipe=folder.relative_to(ROOT / "models").as_posix()):
                self.assert_recipe_layout(folder)
                data = yaml.safe_load(manifest_path.read_bytes())
                self.assertEqual(set(data), MANIFEST_KEYS)
                self.assertEqual(data["model"], folder.parent.name)
                self.assertIsInstance(data["tag"], str)
                self.assertRegex(data["tag"], TAG_RE)
                expected_dir = f"{data['framework']}-{data['training']}-{data['rollout']}-{data['tag']}"
                self.assertEqual(folder.name, expected_dir)
                for role in ("framework", "training", "rollout"):
                    self.assertIn(data[role], data["repos"])
                for spec in data["repos"].values():
                    self.assertEqual(set(spec), REPO_KEYS)

    def test_example_patches_run_offline(self):
        # Only the sample's new files are needed. Full tree checks require upstream checkouts.
        for recipe, _, _, cases in DEMO_SPECS:
            folder = ROOT / "templates" / recipe
            with self.subTest(recipe=recipe):
                data = yaml.safe_load((folder / "manifest.yaml").read_bytes())
                patches = folder / "patches"
                lock = json.loads((patches / "lock.json").read_bytes())
                self.assertEqual(set(lock), set(data["repos"]))
                self.assertEqual({p.stem for p in patches.glob("*.patch")}, set(lock))
                with TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    for name, spec in data["repos"].items():
                        patch = folder / spec["patch"]
                        self.assertRegex(spec["commit"], r"^[0-9a-f]{40}$")
                        self.assertRegex(lock[name]["tree"], r"^[0-9a-f]{40}$")
                        self.assertEqual(spec["commit"], lock[name]["commit"])
                        digest = hashlib.sha256(patch.read_bytes()).hexdigest()
                        self.assertEqual(digest, lock[name]["patch_sha256"])
                        repo = root / name
                        (repo / name).mkdir(parents=True)
                        (repo / name / "__init__.py").touch()
                        git(repo, "init", "-q")
                        git(repo, "apply", str(patch))

                    for key, steps, expected in cases:
                        entry = data["entrypoints"][key]
                        shell, script, *args = entry["command"].split()
                        self.assertEqual((shell, script), ("sh", "examples/rl_recipe/train.sh"))
                        cwd = root / entry["repo"]
                        self.assertTrue((cwd / script).is_file())
                        command = [shell, script]
                        if not shutil.which(shell):
                            command = [sys.executable, "-B", "examples/rl_recipe/train.py"]
                        result = subprocess.check_output([*command, *args], cwd=cwd)
                        metrics = {"steps": steps, "initial": 0.5, "final": expected}
                        self.assertEqual(json.loads(result), metrics)
