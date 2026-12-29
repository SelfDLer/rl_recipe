"""End-to-end offline tests for tools/recipe.py CLI workflows and guards."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from tools.recipe import check_repo, main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_DIGEST = "a" * 64


def git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def init_dummy_git_repo(repo_dir: Path, filename: str = "README.md", content: str = "hello\n") -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    git(repo_dir, "init", "-q")
    git(repo_dir, "config", "user.name", "tester")
    git(repo_dir, "config", "user.email", "tester@example.com")
    git(repo_dir, "config", "core.autocrlf", "false")
    (repo_dir / filename).write_bytes(content.encode("utf-8"))
    git(repo_dir, "add", filename)
    git(repo_dir, "commit", "-q", "-m", "initial")
    return git(repo_dir, "rev-parse", "HEAD")


def make_temp_workspace(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "templates", root / "templates")
    (root / "models").mkdir(parents=True)
    assert cli_main(["--root", str(root), "index"]) == 0
    return root


def fill_verified_recipe_fields(recipe_dir: Path, commits: dict[str, str], zero_patch: bool = False) -> None:
    manifest_path = recipe_dir / "manifest.yaml"
    data = yaml.safe_load(manifest_path.read_bytes())
    data["status"] = "verified"
    data["features"] = ["bf16"]
    data["env"] = {
        "image": f"registry.example.com/ascend/rl:v1@sha256:{VALID_DIGEST}",
        "npu": "Ascend 910B",
        "cann": "8.1.RC1",
        "driver": "24.1.0",
        "torch": "2.5.1",
        "torch_npu": "2.5.1",
    }
    for name, sha in commits.items():
        data["repos"][name]["url"] = f"https://github.com/example/{name}.git"
        data["repos"][name]["commit"] = sha
    data["entrypoints"] = {
        "train": {"repo": ".", "command": "bash scripts/train.sh"},
    }
    manifest_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    (recipe_dir / "Dockerfile").write_text(
        f"FROM registry.example.com/ascend/rl:v1@sha256:{VALID_DIGEST}\nWORKDIR /opt/rl\n",
        encoding="utf-8",
    )
    patch_desc = "0-patch（全部改动已合入上游基线）" if zero_patch else "见 [patches/README.md](patches/README.md)"
    (recipe_dir / "README.md").write_text(
        "# Qwen3-32B · verl + fsdpturbo + sglang (base)\n\n"
        "[模型说明](../README.md) · [组件清单](manifest.yaml) · [启动脚本](scripts/)\n\n"
        "## 环境与运行条件\n\n"
        "Ascend 910B，2 节点 × 8 卡。\n\n"
        "## 源码与补丁说明\n\n"
        f"- 补丁状态：{patch_desc}。\n\n"
        "## 复现步骤\n\n"
        "```bash\n"
        "export MODEL_PATH=/models/qwen3-32b\n"
        "bash models/Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base/scripts/train.sh\n"
        "```\n\n"
        "## 验证结论\n\n"
        "| 验证阶段 | 状态 | 关键输出 / 实测指标 | 证据链接 |\n"
        "| --- | --- | --- | --- |\n"
        "| 源码恢复与校验 | 通过 | 3 仓校验通过 | — |\n\n"
        "## 已知限制与回退\n\n"
        "- 无已知阻断问题。\n",
        encoding="utf-8",
    )


class CliWorkflowTest(unittest.TestCase):
    def test_zero_patch_full_lifecycle_without_patches_dir_or_lock(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = make_temp_workspace(tmp_path)
            src = tmp_path / "src"
            commits = {
                name: init_dummy_git_repo(src / name, f"{name}.py", f"VERSION = '{name}'\n")
                for name in ("verl", "fsdpturbo", "sglang")
            }

            recipe = "Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base"
            self.assertEqual(cli_main(["--root", str(root), "init", recipe, "--no-patches"]), 0)

            recipe_dir = root / "models" / recipe
            self.assertFalse((recipe_dir / "patches").exists())

            fill_verified_recipe_fields(recipe_dir, commits, zero_patch=True)
            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)

            index_text = (root / "models" / "README.md").read_text(encoding="utf-8")
            self.assertIn("0（纯上游）", index_text)
            self.assertIn("已验证", index_text)

            # Check must pass with NO patches/ directory and NO lock.json for verified 0-patch recipe.
            self.assertEqual(check_repo(root, strict_index=True), [])

            # Restore must succeed directly from manifest.yaml commits without lock.json.
            out_dir = tmp_path / "restored"
            self.assertEqual(
                cli_main(["--root", str(root), "restore", recipe, "--out", str(out_dir), "--local-src", str(src)]),
                0,
            )
            for name, sha in commits.items():
                self.assertEqual(git(out_dir / name, "rev-parse", "HEAD"), sha)
                self.assertEqual((out_dir / name / f"{name}.py").read_text(encoding="utf-8"), f"VERSION = '{name}'\n")

            # Snapshot with --prune-empty-patches should keep patches/ absent when all repos have 0 diff.
            self.assertEqual(
                cli_main(["--root", str(root), "snapshot", recipe, "--src", str(src), "--prune-empty-patches"]),
                0,
            )
            self.assertFalse((recipe_dir / "patches").exists())
            self.assertEqual(check_repo(root, strict_index=True), [])

    def test_patched_snapshot_restore_and_tamper_detection(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = make_temp_workspace(tmp_path)
            src = tmp_path / "src"
            commits = {
                name: init_dummy_git_repo(src / name, f"{name}.py", f"VAL = 1\n")
                for name in ("verl", "fsdpturbo", "sglang")
            }

            # Modify only 'verl' (leave fsdpturbo and sglang 0-patch).
            (src / "verl" / "verl.py").write_bytes(b"VAL = 2\n")
            (src / "verl" / "npu_hook.py").write_bytes(b"NPU = True\n")
            git(src / "verl", "add", "verl.py", "npu_hook.py")

            recipe = "Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base"
            self.assertEqual(cli_main(["--root", str(root), "init", recipe]), 0)
            recipe_dir = root / "models" / recipe
            fill_verified_recipe_fields(recipe_dir, commits, zero_patch=False)

            # Unstaged file should be rejected by snapshot.
            (src / "sglang" / "stray.tmp").write_text("junk", encoding="utf-8")
            self.assertEqual(cli_main(["--root", str(root), "snapshot", recipe, "--src", str(src)]), 1)
            (src / "sglang" / "stray.tmp").unlink()

            # Snapshot succeeds now.
            self.assertEqual(cli_main(["--root", str(root), "snapshot", recipe, "--src", str(src)]), 0)
            lock = json.loads((recipe_dir / "patches" / "lock.json").read_text(encoding="utf-8"))
            self.assertIsNotNone(lock["verl"]["patch_sha256"])
            self.assertIsNone(lock["fsdpturbo"]["patch_sha256"])
            self.assertIsNone(lock["sglang"]["patch_sha256"])
            self.assertTrue((recipe_dir / "patches" / "verl.patch").is_file())
            self.assertFalse((recipe_dir / "patches" / "sglang.patch").exists())

            # Undocumented patch must fail check.
            errors = check_repo(root, strict_index=True)
            self.assertTrue(any("verl.patch" in err for err in errors), errors)

            # Document patch in patches/README.md -> check passes!
            (recipe_dir / "patches" / "README.md").write_text(
                "# 组件补丁说明\n\n"
                "| 补丁文件 | 触发条件 / 原始报错 | 改动文件与原因 | 回退方式 |\n"
                "| --- | --- | --- | --- |\n"
                "| `verl.patch` | NPU 权重同步报错 | 修改 `verl.py` 并新增 `npu_hook.py` | 上游合入后移除 |\n",
                encoding="utf-8",
            )
            self.assertEqual(check_repo(root, strict_index=True), [])

            # Restore into fresh directory and verify exact file tree & content.
            out_dir = tmp_path / "restored"
            self.assertEqual(
                cli_main(["--root", str(root), "restore", recipe, "--out", str(out_dir), "--local-src", str(src)]),
                0,
            )
            self.assertEqual((out_dir / "verl" / "verl.py").read_text(encoding="utf-8"), "VAL = 2\n")
            self.assertEqual((out_dir / "verl" / "npu_hook.py").read_text(encoding="utf-8"), "NPU = True\n")

            # Tamper with patch bytes -> both check and restore must fail.
            patch_path = recipe_dir / "patches" / "verl.patch"
            patch_path.write_bytes(patch_path.read_bytes() + b"\n")
            self.assertTrue(any("patch_sha256" in err for err in check_repo(root)))
            self.assertEqual(
                cli_main(["--root", str(root), "restore", recipe, "--out", str(tmp_path / "restored2"), "--local-src", str(src)]),
                1,
            )

    def test_doc_heading_sanitization_tbd_and_pr_scope_guards(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = make_temp_workspace(tmp_path)
            recipe = "GLM/GLM-5.4/verl-megatron-sglang-base"
            self.assertEqual(cli_main(["--root", str(root), "init", recipe, "--no-patches"]), 0)
            recipe_dir = root / "models" / recipe

            # Draft freshly created by init must pass check.
            self.assertEqual(check_repo(root, strict_index=True), [])

            # Break a required heading -> caught.
            readme_path = recipe_dir / "README.md"
            original_readme = readme_path.read_text(encoding="utf-8")
            readme_path.write_text(original_readme.replace("## 复现步骤", "## 随便改个标题"), encoding="utf-8")
            self.assertTrue(any("二级标题不符" in e for e in check_repo(root)))
            readme_path.write_text(original_readme, encoding="utf-8")

            # Hardcoded local path / internal IP / token -> caught.
            script_path = recipe_dir / "scripts" / "train.sh"
            script_path.write_text(
                "#!/usr/bin/env bash\n"
                "MODEL_PATH=/home/alice/qwen\n"
                "MASTER_ADDR=192.168.10.25\n"
                "TOKEN=ghp_1234567890abcdefghijklmno\n",
                encoding="utf-8",
            )
            errs = check_repo(root)
            self.assertTrue(any("宿主机路径" in e for e in errs), errs)
            self.assertTrue(any("内网 IP" in e for e in errs), errs)
            self.assertTrue(any("私钥或访问令牌" in e for e in errs), errs)

            # PR scope guard: touching models/ + tests/ together must fail.
            pr_errs = check_repo(
                root,
                pr_files=[f"models/{recipe}/manifest.yaml", "tests/test_recipes.py"],
            )
            self.assertTrue(any("PR 范围冲突" in e for e in pr_errs), pr_errs)

    def test_new_run_supports_custom_protocol_without_rl_v1_constraints(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = make_temp_workspace(tmp_path)
            recipe = "DeepSeek/DeepSeek-R1/verl-megatron-sglang-base"
            self.assertEqual(cli_main(["--root", str(root), "init", recipe, "--no-patches"]), 0)
            self.assertEqual(
                cli_main(
                    [
                        "--root",
                        str(root),
                        "new-run",
                        recipe,
                        "code-rl-smoke",
                        "--run-id",
                        "20261229-r01",
                        "--protocol",
                        "custom",
                    ]
                ),
                0,
            )

            cfg_path = root / "models" / recipe / "results" / "code-rl-smoke" / "20261229-r01" / "config.yaml"
            cfg = yaml.safe_load(cfg_path.read_bytes())
            cfg["verdict"] = "pass"
            cfg["recipe_commit"] = "b" * 40
            cfg["image_digest"] = f"registry.example.com/ascend/rl:v1@sha256:{VALID_DIGEST}"
            cfg["hardware"]["npu"] = "Ascend 910B"
            cfg["training"]["dataset"] = "livecodebench-v5"
            cfg["training"]["steps"] = 50
            cfg["commands"]["launch"] = "bash scripts/train.sh"
            cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

            self.assertEqual(check_repo(root, strict_index=True), [])


if __name__ == "__main__":
    unittest.main()
