"""Exercise the public CLI with disposable Git repositories and no network."""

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
LONG_PATH = Path("vllm/model_executor/layers/quantization/utils/configs") / (
    "N=24576,K=7168,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,block_shape=[128,128].json"
)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args]).decode().strip()


class TemplateTest(unittest.TestCase):
    def test_complete_template(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT / "tools", root / "tools")
            shutil.copytree(ROOT / "templates/demo", root / "models/demo")
            listing = subprocess.check_output(
                [sys.executable, root / "tools/list.py", "demo"], text=True
            )
            self.assertIn(f"{RECIPE}  vllm  veomni  lowp  yes", listing)
        dockerfile = (TEMPLATE / "Dockerfile").read_text(encoding="utf-8")
        self.assertRegex(dockerfile, r"^FROM python:[^@]+@sha256:[a-f0-9]{64}\n")

    def test_example_patches_run_offline(self):
        # Only the sample's new files are needed. Full Git trees are verified by setup.
        data = yaml.safe_load((TEMPLATE / "manifest.yaml").read_bytes())
        patches = TEMPLATE / "patches"
        lock = json.loads((patches / "lock.json").read_bytes())
        self.assertEqual(set(lock), set(data["repos"]))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, spec in data["repos"].items():
                patch = patches / f"{name}.patch"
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


class RecipeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.source = cls.root / "source repos"
        cls.folder = cls.root / "models" / RECIPE
        cls.patches = cls.folder / "patches"
        shutil.copytree(ROOT / "tools", cls.root / "tools")
        cls.folder.mkdir(parents=True)
        manifest = cls.folder / "manifest.yaml"
        data = yaml.safe_load((TEMPLATE / "manifest.yaml").read_bytes())
        for name, spec in data["repos"].items():
            repo = cls.source / name
            repo.mkdir(parents=True)
            git(repo, "init", "-q")
            git(repo, "config", "user.name", "Test")
            git(repo, "config", "user.email", "test@example.invalid")
            git(repo, "config", "commit.gpgSign", "false")
            git(repo, "config", "core.autocrlf", "false")
            git(repo, "config", "core.longpaths", "true")
            if name == "vllm":
                (repo / LONG_PATH).parent.mkdir(parents=True)
                (repo / LONG_PATH).write_bytes(b"{}\n")
                git(repo, "--literal-pathspecs", "add", LONG_PATH.as_posix())
            (repo / "base").write_bytes(b"base\n")
            git(repo, "add", "base")
            git(repo, "commit", "-qm", "base")
            spec["commit"] = git(repo, "rev-parse", "HEAD")
            spec["url"] = f"https://example.invalid/org/{name}.git"
        manifest.write_bytes(yaml.safe_dump(data, sort_keys=False).encode())

        verl = cls.source / "verl"
        (verl / "examples").mkdir()
        launcher = verl / "examples/train.sh"
        launcher.write_bytes(b"#!/bin/sh\necho train\n")
        launcher.chmod(0o755)
        git(verl, "add", "--chmod=+x", "examples/train.sh")
        git(verl, "commit", "-qm", "add launcher")
        (verl / "base").unlink()
        git(verl, "add", "-u")
        vllm = cls.source / "vllm"
        (vllm / "binary").write_bytes(bytes(range(256)))
        git(vllm, "add", "binary")
        cls.cli("export", RECIPE, "--source", cls.source)

    @classmethod
    def cli(cls, tool, *args, error=None):
        result = subprocess.run(
            [sys.executable, cls.root / "tools" / f"{tool}.py", *args],
            cwd=cls.root, text=True, capture_output=True,
        )
        if error is None and result.returncode:
            raise AssertionError(result.stderr)
        if error and (not result.returncode or error not in result.stderr):
            raise AssertionError(f"Expected {error!r}, got {result.stderr!r}")
        return result.stdout

    def test_restore(self):
        self.assertIn(RECIPE, self.cli("list", "demo"))
        self.assertNotIn(RECIPE, self.cli("list", "other"))
        self.assertFalse((self.patches / "veomni.patch").exists())
        self.cli("verify", RECIPE, "--source", self.source)
        dest = self.root / "workspace" / RECIPE
        self.assertFalse(dest.exists())
        self.cli("setup", RECIPE, "--source", self.source)
        for repo in self.source.iterdir():
            actual = dest / repo.name
            self.assertEqual(git(actual, "write-tree"), git(repo, "write-tree"))
        self.assertEqual((dest / "vllm/binary").read_bytes(), bytes(range(256)))
        self.assertEqual((dest / "vllm" / LONG_PATH).read_bytes(), b"{}\n")
        self.assertFalse((dest / "verl/base").exists())
        listing = git(dest / "verl", "ls-files", "-s", "examples/train.sh")
        self.assertTrue(listing.startswith("100755"))
        self.cli("setup", RECIPE, "--source", self.source, error="already exists")

    def test_export_protects_archive(self):
        lock = self.patches / "lock.json"
        before = lock.read_bytes()
        self.cli("export", RECIPE, "--source", self.source, error="--replace")
        extra = self.source / "veomni/untracked"
        extra.write_bytes(b"review me")
        try:
            self.cli("export", RECIPE, "--source", self.source, "--replace", error="untracked")
        finally:
            extra.unlink()
        self.assertEqual(lock.read_bytes(), before)
        self.cli("export", RECIPE, "--source", self.source, "--replace")
        self.assertEqual(lock.read_bytes(), before)

    def test_reject_corrupt_patch(self):
        patch = self.patches / "vllm.patch"
        before = patch.read_bytes()
        try:
            patch.write_bytes(before + b"tampered")
            self.cli("verify", RECIPE, "--source", self.source, error="checksum mismatch")
            patch.unlink()
            self.cli("verify", RECIPE, "--source", self.source, error="Missing or unexpected")
        finally:
            patch.write_bytes(before)

    def test_tree_mismatch_leaves_no_partial_workspace(self):
        dest = self.root / "partial"
        lock = self.patches / "lock.json"
        before = lock.read_bytes()
        try:
            data = json.loads(before)
            data["veomni"]["tree"] = "0" * 40
            lock.write_bytes(json.dumps(data).encode())
            self.cli("setup", RECIPE, "--source", self.source, "--output", dest, error="differs")
            self.assertFalse(dest.exists())
        finally:
            lock.write_bytes(before)

    def test_invalid_recipe_id(self):
        self.cli("setup", "../escape", error="Expected a recipe ID")

    def test_manifest_validation(self):
        manifest = self.folder / "manifest.yaml"
        before = manifest.read_bytes()
        cases = [
            ("commit", "main", "Git SHA-1"),
            ("url", "https://user@example.invalid/source.git", "credentials"),
            ("commit", "a" * 40, "base commit differs"),
        ]
        try:
            for key, value, error in cases:
                with self.subTest(key=key):
                    data = yaml.safe_load(before)
                    data["repos"]["verl"][key] = value
                    manifest.write_bytes(yaml.safe_dump(data).encode())
                    self.cli("verify", RECIPE, "--source", self.source, error=error)
        finally:
            manifest.write_bytes(before)
