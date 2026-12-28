"""Check template/model layout consistency and run both demo CPU entrypoints offline."""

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
DEMO_RECIPE = "Demo/Demo-1.0/verl-veomni-vllm-lowp"
DEMO_TEMPLATE = ROOT / "templates" / DEMO_RECIPE
DRAFT_TEMPLATE = ROOT / "templates/draft/Model/framework-training-rollout-base"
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

    def test_demo_template_matches_model_layout(self):
        self.assertTrue((ROOT / "templates/README.md").is_file())
        self.assert_recipe_layout(DEMO_TEMPLATE, require_dockerignore=True)

        data = yaml.safe_load((DEMO_TEMPLATE / "manifest.yaml").read_bytes())
        self.assertEqual(set(data), MANIFEST_KEYS)
        self.assertEqual(data["model"], DEMO_TEMPLATE.parent.name)
        self.assertEqual(data["status"], "verified")
        self.assertEqual(data["framework"], "verl")
        self.assertEqual(data["training"], "veomni")
        self.assertEqual(data["rollout"], "vllm")
        self.assertEqual(data["tag"], "lowp")
        self.assertRegex(data["tag"], TAG_RE)
        self.assertEqual(data["features"], ["lowp"])
        expected_dir = f"{data['framework']}-{data['training']}-{data['rollout']}-{data['tag']}"
        self.assertEqual(DEMO_TEMPLATE.name, expected_dir)

        self.assertEqual(set(data["repos"]), {"verl", "vllm", "veomni"})
        for name, spec in data["repos"].items():
            self.assertEqual(set(spec), REPO_KEYS)
            self.assertEqual(spec["patch"], f"patches/{name}.patch")
            self.assertTrue((DEMO_TEMPLATE / spec["patch"]).is_file())
        self.assertEqual(set(data["entrypoints"]), {"smoke", "train"})

        readme = (DEMO_TEMPLATE / "README.md").read_text(encoding="utf-8")
        for name, spec in data["repos"].items():
            self.assertIn(f"{name} {spec['url']} {spec['commit']}", readme.splitlines())

        dockerfile = (DEMO_TEMPLATE / "Dockerfile").read_text(encoding="utf-8")
        self.assertRegex(dockerfile, r"^FROM python:[^@]+@sha256:[a-f0-9]{64}\n")

    def test_draft_template_matches_model_layout(self):
        self.assert_recipe_layout(DRAFT_TEMPLATE, require_dockerignore=True)
        self.assertTrue((DRAFT_TEMPLATE / "scripts/.gitkeep").is_file())
        self.assertFalse((DRAFT_TEMPLATE / "patches/lock.json").exists())
        self.assertEqual(list((DRAFT_TEMPLATE / "patches").glob("*.patch")), [])

        data = yaml.safe_load((DRAFT_TEMPLATE / "manifest.yaml").read_bytes())
        self.assertEqual(set(data), MANIFEST_KEYS)
        self.assertEqual(data["status"], "draft")
        self.assertEqual(data["tag"], "base")
        self.assertRegex(data["tag"], TAG_RE)
        for role in ("framework", "training", "rollout"):
            self.assertIn(data[role], data["repos"])
        for spec in data["repos"].values():
            self.assertEqual(set(spec), REPO_KEYS)

    def test_models_follow_unified_layout(self):
        manifests = sorted((ROOT / "models").glob("*/*/*/manifest.yaml"))
        self.assertEqual(len(manifests), 5)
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
        data = yaml.safe_load((DEMO_TEMPLATE / "manifest.yaml").read_bytes())
        patches = DEMO_TEMPLATE / "patches"
        lock = json.loads((patches / "lock.json").read_bytes())
        self.assertEqual(set(lock), set(data["repos"]))
        self.assertEqual({p.stem for p in patches.glob("*.patch")}, set(lock))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, spec in data["repos"].items():
                patch = DEMO_TEMPLATE / spec["patch"]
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

            cases = [("smoke", 1, 0.5302734375), ("train", 32, 0.92041015625)]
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
