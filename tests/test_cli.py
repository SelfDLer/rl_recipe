"""End-to-end offline tests for tools/recipe.py CLI workflows and v2 guards."""

import io
import json
from unittest.mock import patch
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from tools.recipe import check_repo, main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_DIGEST = "a" * 64
VALID_IMAGE_ID = f"sha256:{VALID_DIGEST}"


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


def fill_verified_recipe_fields(
    root: Path,
    recipe: str,
    commits: dict[str, str],
    *,
    zero_patch: bool = False,
    use_fork_urls: bool = False,
) -> None:
    recipe_dir = root / "models" / recipe
    manifest_path = recipe_dir / "manifest.yaml"
    data = yaml.safe_load(manifest_path.read_bytes())
    data["status"] = "verified"
    data["features"] = ["bf16"]
    data["env"] = {
        "image": "ascend-rl:v1",
        "image_id": VALID_IMAGE_ID,
        "npu": "Ascend 950DT",
        "cann": "9.3.0.P253",
        "driver": "25.1.rc3.2",
        "torch": "2.13.0+cpu",
        "torch_npu": "2.13.0.post1",
        "packages": {"transformers": "5.26.0"},
    }
    official = {
        "verl": "https://github.com/verl-project/verl.git",
        "fsdpturbo": "https://gitcode.com/Ascend/FSDPTurbo.git",
        "sglang": "https://github.com/sgl-project/sglang.git",
        "vllm": "https://github.com/vllm-project/vllm.git",
    }
    for name, sha in commits.items():
        if use_fork_urls and name == "verl":
            data["repos"][name]["url"] = "https://github.com/personal-fork/verl.git"
            data["repos"][name]["upstream"] = official["verl"]
        else:
            data["repos"][name]["url"] = official.get(name, f"https://github.com/example/{name}.git")
            data["repos"][name]["upstream"] = None
        data["repos"][name]["commit"] = sha
    data["entrypoints"] = {
        "train": {"repo": ".", "command": "bash scripts/train.sh"},
    }
    manifest_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # Capture a clean empty-site env snapshot so verified check has env/snapshot.json + pip-freeze.txt.
    empty_site = recipe_dir.parent.parent.parent / "_empty_site"
    empty_site.mkdir(exist_ok=True)
    assert (
        cli_main(
            [
                "--root",
                str(root),
                "capture-env",
                recipe,
                "--image",
                "ascend-rl:v1",
                "--image-id",
                VALID_IMAGE_ID,
                "--npu",
                "Ascend 950DT",
                "--cann",
                "9.3.0.P253",
                "--driver",
                "25.1.rc3.2",
                "--site-path",
                str(empty_site),
                "--skip-system-probe",
            ]
        )
        == 0
    )
    shutil.rmtree(empty_site)

    patch_desc = "0-patch（全部改动已合入上游基线）" if zero_patch else "见 [patches/README.md](patches/README.md)"
    (recipe_dir / "README.md").write_text(
        f"# {data['model']} · {data['framework']} + {data['training']} + {data['rollout']} ({data['tag']})\n\n"
        "[模型说明](../README.md) · [组件清单](manifest.yaml) · [启动脚本](scripts/)\n\n"
        "## 环境与运行条件\n\n"
        "Ascend 950DT，单机 8 卡，完整环境见 [env/snapshot.json](env/snapshot.json)。\n\n"
        "## 源码与补丁说明\n\n"
        f"- 补丁状态：{patch_desc}。\n\n"
        "## 复现步骤\n\n"
        "```bash\n"
        "export MODEL_PATH=/models/qwen3-32b\n"
        f"bash models/{recipe}/scripts/train.sh\n"
        "```\n\n"
        "## 验证结论\n\n"
        "| 验证阶段 | 状态 | 关键输出 / 实测指标 | 证据链接 |\n"
        "| --- | --- | --- | --- |\n"
        "| 源码恢复与校验 | 通过 | 3 仓校验通过 | — |\n"
        "| 环境快照与依赖核验 | 通过 | 无未登记改动 | [snapshot](env/snapshot.json) |\n\n"
        "## 已知限制与回退\n\n"
        "- 无已知阻断问题。\n",
        encoding="utf-8",
    )


class CliWorkflowTest(unittest.TestCase):
    def test_zero_patch_full_lifecycle_without_dockerfile_or_patches(self):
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
            self.assertFalse((recipe_dir / "Dockerfile").exists())

            fill_verified_recipe_fields(root, recipe, commits, zero_patch=True)
            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)

            index_text = (root / "models" / "README.md").read_text(encoding="utf-8")
            self.assertIn("0（纯上游）", index_text)
            self.assertIn("已验证", index_text)
            self.assertIn("[快照]", index_text)
            self.assertEqual(check_repo(root, strict_index=True), [])

            out_dir = tmp_path / "restored"
            self.assertEqual(
                cli_main(["--root", str(root), "restore", recipe, "--out", str(out_dir), "--local-src", str(src)]),
                0,
            )
            for name, sha in commits.items():
                self.assertEqual(git(out_dir / name, "rev-parse", "HEAD"), sha)
                self.assertEqual((out_dir / name / f"{name}.py").read_text(encoding="utf-8"), f"VERSION = '{name}'\n")

            self.assertEqual(
                cli_main(["--root", str(root), "snapshot", recipe, "--src", str(src), "--prune-empty-patches"]),
                0,
            )
            self.assertFalse((recipe_dir / "patches").exists())
            self.assertEqual(check_repo(root, strict_index=True), [])

    def test_fork_requires_upstream_and_marks_index_clearly(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = make_temp_workspace(tmp_path)
            src = tmp_path / "src"
            commits = {
                name: init_dummy_git_repo(src / name, f"{name}.py", "V = 1\n")
                for name in ("verl", "fsdpturbo", "vllm")
            }

            recipe = "Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base"
            self.assertEqual(cli_main(["--root", str(root), "init", recipe, "--no-patches"]), 0)
            fill_verified_recipe_fields(root, recipe, commits, zero_patch=True, use_fork_urls=True)
            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)

            # Index and model README must both say "0（含 Fork）" instead of "0（纯上游）".
            self.assertIn("0（含 Fork）", (root / "models" / "README.md").read_text(encoding="utf-8"))
            self.assertIn(
                "0（含 Fork）",
                (root / "models" / "Qwen" / "Qwen4-35B-A3B" / "README.md").read_text(encoding="utf-8"),
            )
            self.assertEqual(check_repo(root, strict_index=True), [])

            # Removing upstream on a personal verl fork must be caught!
            manifest_path = root / "models" / recipe / "manifest.yaml"
            data = yaml.safe_load(manifest_path.read_bytes())
            data["repos"]["verl"]["upstream"] = None
            manifest_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
            errs = check_repo(root)
            self.assertTrue(any("非官方组织仓库" in e and "upstream" in e for e in errs), errs)

    def test_patched_snapshot_restore_and_tamper_detection(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = make_temp_workspace(tmp_path)
            src = tmp_path / "src"
            commits = {
                name: init_dummy_git_repo(src / name, f"{name}.py", "VAL = 1\n")
                for name in ("verl", "fsdpturbo", "sglang")
            }

            (src / "verl" / "verl.py").write_bytes(b"VAL = 2\n")
            (src / "verl" / "npu_hook.py").write_bytes(b"NPU = True\n")
            git(src / "verl", "add", "verl.py", "npu_hook.py")

            recipe = "Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base"
            self.assertEqual(cli_main(["--root", str(root), "init", recipe]), 0)
            recipe_dir = root / "models" / recipe
            fill_verified_recipe_fields(root, recipe, commits, zero_patch=False)

            # Unstaged file rejected atomically (leaves no partial patch on disk).
            (src / "sglang" / "stray.tmp").write_text("junk", encoding="utf-8")
            self.assertEqual(cli_main(["--root", str(root), "snapshot", recipe, "--src", str(src)]), 1)
            self.assertFalse((recipe_dir / "patches" / "verl.patch").exists())
            (src / "sglang" / "stray.tmp").unlink()

            self.assertEqual(cli_main(["--root", str(root), "snapshot", recipe, "--src", str(src)]), 0)
            lock = json.loads((recipe_dir / "patches" / "lock.json").read_text(encoding="utf-8"))
            self.assertIsNotNone(lock["verl"]["patch_sha256"])
            self.assertIsNone(lock["fsdpturbo"]["patch_sha256"])
            self.assertIsNone(lock["sglang"]["patch_sha256"])

            errors = check_repo(root, strict_index=True)
            self.assertTrue(any("verl.patch" in err for err in errors), errors)

            (recipe_dir / "patches" / "README.md").write_text(
                "# 组件补丁说明\n\n"
                "| 补丁文件 | 触发条件 / 原始报错 | 改动文件与原因 | 回退方式 |\n"
                "| --- | --- | --- | --- |\n"
                "| `verl.patch` | NPU 权重同步报错 | 修改 `verl.py` 并新增 `npu_hook.py` | 上游合入后移除 |\n",
                encoding="utf-8",
            )
            self.assertEqual(check_repo(root, strict_index=True), [])

            out_dir = tmp_path / "restored"
            self.assertEqual(
                cli_main(["--root", str(root), "restore", recipe, "--out", str(out_dir), "--local-src", str(src)]),
                0,
            )
            self.assertEqual((out_dir / "verl" / "verl.py").read_text(encoding="utf-8"), "VAL = 2\n")
            self.assertEqual((out_dir / "verl" / "npu_hook.py").read_text(encoding="utf-8"), "NPU = True\n")

            patch_path = recipe_dir / "patches" / "verl.patch"
            patch_path.write_bytes(patch_path.read_bytes() + b"\n")
            self.assertTrue(any("patch_sha256" in err for err in check_repo(root)))
            self.assertEqual(
                cli_main(["--root", str(root), "restore", recipe, "--out", str(tmp_path / "restored2"), "--local-src", str(src)]),
                1,
            )

    def test_doc_table_sanitization_model_index_sync_and_pr_scope_guards(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = make_temp_workspace(tmp_path)
            recipe = "GLM/GLM-5.4/verl-megatron-sglang-base"
            self.assertEqual(cli_main(["--root", str(root), "init", recipe, "--no-patches"]), 0)
            recipe_dir = root / "models" / recipe
            self.assertEqual(check_repo(root, strict_index=True), [])

            # Turning '## 验证结论' into prose (dropping the table) must fail!
            readme_path = recipe_dir / "README.md"
            original_readme = readme_path.read_text(encoding="utf-8")
            broken_table = original_readme.split("## 验证结论")[0] + "## 验证结论\n\n跑通了 100 步。\n\n## 已知限制与回退\n\n- 无。\n"
            readme_path.write_text(broken_table, encoding="utf-8")
            self.assertTrue(any("Markdown 表格" in e for e in check_repo(root)))
            readme_path.write_text(original_readme, encoding="utf-8")

            # Tampering with model README AUTO-RECIPES table must fail strict_index and be repaired by index.
            model_readme = recipe_dir.parent / "README.md"
            model_readme.write_text(
                model_readme.read_text(encoding="utf-8").replace("0（纯上游）", "手改内容"),
                encoding="utf-8",
            )
            self.assertTrue(any("方案列表" in e for e in check_repo(root, strict_index=True)))
            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)
            self.assertEqual(check_repo(root, strict_index=True), [])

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
            pr_errs = check_repo(root, pr_files=[f"models/{recipe}/manifest.yaml", "tests/test_recipes.py"])
            self.assertTrue(any("PR 范围冲突" in e for e in pr_errs), pr_errs)

    def test_inline_runs_preserve_notes_and_reject_bad_inputs(self):
        with TemporaryDirectory() as tmp:
            root = make_temp_workspace(Path(tmp))
            recipe = "Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base"
            args = ["--root", str(root)]
            self.assertEqual(cli_main(args + ["init", recipe, "--no-patches"]), 0)
            folder = root / "models" / recipe
            readme = folder / "README.md"
            text = readme.read_text(encoding="utf-8").replace("<!-- AUTO-RUNS:START -->\n<!-- AUTO-RUNS:END -->", "实验备注")
            readme.write_text(text, encoding="utf-8")
            for _ in range(2):
                self.assertEqual(cli_main(args + ["new-run", recipe, "math"]), 0)
            self.assertFalse(list(folder.glob("run-*")))
            self.assertFalse(list(folder.glob("*.csv")))
            ids = [line.split(" · ")[1] for line in readme.read_text(encoding="utf-8").splitlines()
                   if line.startswith("### math · ")]
            first, second = ids
            self.assertTrue(second.endswith("-r02"))
            self.assertEqual(cli_main(args + ["new-run", recipe, "math", "--run-id", first]), 1)
            cmd = args + ["report", recipe, "math"]
            with patch("sys.stdin", io.StringIO("step,exact_match\n0,0\n")):
                self.assertEqual(cli_main(cmd + [first]), 0)
            self.assertEqual(cli_main(args + ["index"]), 0)
            saved = readme.read_text(encoding="utf-8")
            self.assertIn("实验备注", saved)
            self.assertIn("| 0 | 0.00% |", saved)
            self.assertIn("验证集精度（EM）", saved)
            self.assertNotIn("xychart", saved)
            self.assertEqual(saved.count("### math ·"), 2)
            self.assertEqual(cli_main(args + ["index"]), 0)
            self.assertEqual(saved, readme.read_text(encoding="utf-8"))
            self.assertEqual(check_repo(root, strict_index=True), [])
            for data in ("1,nan", "1,1.1", "1,0\n1,0.2", "0,hello", "0,0,1"):
                with self.subTest(data=data):
                    with patch("sys.stdin", io.StringIO("step,val_acc_at_1\n" + data)):
                        self.assertEqual(cli_main(cmd + [second]), 1)
                    self.assertEqual(saved, readme.read_text(encoding="utf-8"))
            readme.write_text(saved.replace("| 0 | 0.00% |", "| 0 | 1.00% |"), encoding="utf-8")
            self.assertTrue(any("报告或卡数" in e for e in check_repo(root)))
            readme.write_text(saved, encoding="utf-8")
            (folder / "metrics.csv").write_text("step\n0\n", encoding="utf-8")
            self.assertTrue(any("不保留指标文件" in e for e in check_repo(root)))

    def test_existing_custom_yaml_still_checks_pass_evidence(self):
        with TemporaryDirectory() as tmp:
            root = make_temp_workspace(Path(tmp))
            recipe = "Qwen/Qwen3-32B/verl-fsdpturbo-vllm-base"
            args = ["--root", str(root)]
            self.assertEqual(cli_main(args + ["init", recipe, "--no-patches"]), 0)
            path = root / "models" / recipe / "run-math-20261229-r01.yaml"
            cfg = dict(recipe=recipe, experiment_name="math", run_id="20261229-r01",
                       protocol="custom", profile="base", phase="exploratory", verdict="pass",
                       image_id=VALID_IMAGE_ID, recipe_commit="b" * 40, hardware={"npu": "Ascend 950DT"},
                       commands={"launch": "bash scripts/train.sh"})
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            self.assertTrue(any("training.dataset" in e for e in check_repo(root)))
            cfg["training"] = {"dataset": "hiyouga/geometry3k", "steps_completed": 129}
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            self.assertEqual(cli_main(args + ["index"]), 0)
            self.assertEqual(check_repo(root, strict_index=True), [])

    def test_custom_run_is_compact_and_guards_result_attachments(self):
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
                        "geo3k-grpo",
                        "--run-id",
                        "20261229-r01",
                        "--protocol",
                        "custom",
                        "--cards",
                        "8",
                    ]
                ),
                0,
            )

            folder = root / "models" / recipe
            self.assertFalse(list(folder.glob("run-*")))
            self.assertFalse((folder / "results").exists())
            self.assertEqual(check_repo(root, strict_index=True), [])
            data = "step,val_acc_at_1,step_s,gen_s,eval_s,tokens\n0,0.71,,,3,\n1,,10,4,,100\n10,0.77,20,,5,200\n"
            with patch("sys.stdin", io.StringIO(data)):
                self.assertEqual(cli_main(["--root", str(root), "report", recipe, "geo3k-grpo", "20261229-r01"]), 0)
            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)
            report = (folder / "README.md").read_text(encoding="utf-8")
            self.assertFalse(list(folder.glob("*.csv")))
            self.assertFalse(list(folder.glob("run-*")))
            self.assertIn("[训练脚本](scripts/train.sh)", report)
            self.assertIn("`custom` · `base` / `exploratory`", report)
            self.assertIn("1.25 token/s/卡", report)
            self.assertNotIn(".csv", report)
            self.assertIn("line [71.00, 77.00]", report)
            self.assertIn("| Rollout 生成 | 1 | 4.00 | 4.00 | 4.00 | 40.0% |", report)
            self.assertIn("| 独立评测 | 2 | 4.00 | 4.00 | 5.00 | — |", report)
            self.assertEqual(check_repo(root, strict_index=True), [])

            # Oversized attachment (>512 KiB) must be rejected!
            (folder / "run-oversized.yaml").write_bytes(b"1,0.77\n" * 100_000)
            self.assertTrue(any("512 KiB" in e for e in check_repo(root)))


if __name__ == "__main__":
    unittest.main()
