"""Check the published demo and run both CPU entrypoints offline."""

import hashlib
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


ROOT = Path(__file__).resolve().parents[1]
RECIPE = "demo/vllm-veomni-lowp"
TEMPLATE = ROOT / "templates" / RECIPE


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args]).decode().strip()


class TemplateTest(unittest.TestCase):
    def test_complete_template(self):
        data = yaml.safe_load((TEMPLATE / "manifest.yaml").read_bytes())
        self.assertEqual(data["model"], TEMPLATE.parent.name)
        self.assertEqual(data["rollout"], "vllm")
        self.assertEqual(data["training"], "veomni")
        self.assertEqual(data["variants"], ["lowp"])
        self.assertEqual(set(data["repos"]), {"verl", "vllm", "veomni"})
        self.assertEqual(set(data["entrypoints"]), {"smoke", "train"})
        readme = (TEMPLATE.parent / "README.md").read_text(encoding="utf-8")
        for name, spec in data["repos"].items():
            self.assertIn(f"{name} {spec['url']} {spec['commit']}", readme.splitlines())
        self.assertTrue((TEMPLATE / "Dockerfile.dockerignore").is_file())
        dockerfile = (TEMPLATE / "Dockerfile").read_text(encoding="utf-8")
        self.assertRegex(dockerfile, r"^FROM python:[^@]+@sha256:[a-f0-9]{64}\n")

    def test_example_patches_run_offline(self):
        # Only the sample's new files are needed. Full tree checks require upstream checkouts.
        data = yaml.safe_load((TEMPLATE / "manifest.yaml").read_bytes())
        patches = TEMPLATE / "patches"
        lock = json.loads((patches / "lock.json").read_bytes())
        self.assertEqual(set(lock), set(data["repos"]))
        self.assertEqual({p.stem for p in patches.glob("*.patch")}, set(lock))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, spec in data["repos"].items():
                patch = patches / f"{name}.patch"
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
