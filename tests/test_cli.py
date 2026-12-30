"""End-to-end offline tests for tools/recipe.py CLI workflows and v2 guards."""

import io
import json
import xml.etree.ElementTree as ET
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
    shutil.copy2(REPO_ROOT / "README.md", root / "README.md")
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
        "mode": "container",
        "image": "ascend-rl:v1",
        "image_id": VALID_IMAGE_ID,
        "os": "Ubuntu 22.04.5 LTS",
        "npu": "Ascend 950DT",
        "cann": "9.3.0.P253",
        "driver": "25.1.rc3.2",
        "python": "3.12.13",
        "torch": "2.13.0+cpu",
        "torch_npu": "2.13.0.post1",
        "packages": {"transformers": "5.26.0"},
        "site_modifications": [],
    }
    official = {
        "verl": "https://github.com/verl-project/verl.git",
        "fsdpturbo": "https://gitcode.com/Ascend/FSDPTurbo.git",
        "megatron": "https://github.com/NVIDIA/Megatron-LM.git",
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

    (recipe_dir / "README.md").write_text(
        f"# {data['model']} · {data['framework']} + {data['training']} + {data['rollout']} ({data['tag']})\n\n"
        "[模型页](../README.md) · [环境与源码清单](manifest.yaml) · [训练脚本](scripts/train.sh)\n\n"
        "## 实验概览\n\n"
        "| 项目 | 实测摘要 |\n"
        "| --- | --- |\n"
        "| 任务与协议 | GSM8K GRPO / `custom` |\n"
        "| 硬件与并行 | 单机 8 × Ascend 950DT，共卡；FSDP8 + vLLM TP4 |\n"
        "| 训练进度 | 完成 100 / 100 步 |\n"
        "| 精度结果 | Acc@1：70.00% → 78.50%，+8.50 pp |\n"
        "| 性能与显存 | 120.00 token/s/卡，整步 60.00 s，Actor 峰值 42.00 GB |\n"
        "| 对照基线 | 首轮基线 |\n"
        "| 验收状态 | 源码恢复：通过 · 环境核验：通过 · 预检：通过 · 训练验证：通过 |\n\n"
        "## 精度与性能\n\n"
        "- **精度口径**：Acc@1，验证集 500 条，贪心解码。\n"
        "- **性能口径**：整步耗时不含独立评测。\n\n"
        "<!-- AUTO-RUNS:START -->\n<!-- AUTO-RUNS:END -->\n\n"
        "## 异常与结论边界\n\n"
        "- **训练异常与观察**：无。\n"
        f"- **结论边界与缺口**：{'0-patch 基线归档，无额外缺口。' if zero_patch else '含本地补丁，详见 [patches/README.md](patches/README.md)。'}\n",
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

            index_text = (root / "README.md").read_text(encoding="utf-8")
            self.assertIn("[Qwen3-32B](models/Qwen/Qwen3-32B/README.md)", index_text)
            self.assertIn("Base (BF16)", index_text)
            self.assertIn("| 1 / 1 |", index_text)
            self.assertFalse((root / "models" / "README.md").exists())
            model_readme_text = (root / "models" / "Qwen" / "Qwen3-32B" / "README.md").read_text(encoding="utf-8")
            self.assertIn("| **Base (BF16)** | [`verl` + `fsdpturbo` + `sglang` (`base`)](verl-fsdpturbo-sglang-base/README.md) | 已验证 | 0（纯上游） |", model_readme_text)
            self.assertIn("| **LoRA** | — | — | — | — |", model_readme_text)
            self.assertIn("| **低精 (MXFP8/FP8)** | — | — | — | — |", model_readme_text)
            self.assertFalse((recipe_dir / "env").exists())
            self.assertEqual(check_repo(root, strict_index=True), [])

            # Archiving a bloated env/ directory inside a recipe must be rejected.
            (recipe_dir / "env").mkdir()
            self.assertTrue(any("不再归档独立 env/ 目录" in e for e in check_repo(root)))
            shutil.rmtree(recipe_dir / "env")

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

            # Model README must show "0（含 Fork）" under Base (BF16), and root README lists concrete model directly.
            self.assertIn(
                "[Qwen4-35B-A3B](models/Qwen/Qwen4-35B-A3B/README.md)",
                (root / "README.md").read_text(encoding="utf-8"),
            )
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

            # Turning '## 实验概览' into prose (dropping the table) must fail!
            readme_path = recipe_dir / "README.md"
            original_readme = readme_path.read_text(encoding="utf-8")
            broken_table = (
                original_readme.split("## 实验概览")[0]
                + "## 实验概览\n\n跑通了 100 步。\n\n## 精度与性能\n\n<!-- AUTO-RUNS:START -->\n<!-- AUTO-RUNS:END -->\n\n## 异常与结论边界\n\n- 无。\n"
            )
            readme_path.write_text(broken_table, encoding="utf-8")
            self.assertTrue(any("Markdown 表格" in e for e in check_repo(root)))

            # Invalid verification status token or missing stage must fail!
            bad_status = original_readme.replace(
                "源码恢复：未执行 · 环境核验：未执行 · 预检：未执行 · 训练验证：未执行",
                "源码恢复：已完成 · 环境核验：通过 · 预检：未执行",
            )
            readme_path.write_text(bad_status, encoding="utf-8")
            errs = check_repo(root)
            self.assertTrue(any("无效" in e and "已完成" in e for e in errs), errs)
            self.assertTrue(any("缺少必选阶段" in e and "训练验证" in e for e in errs), errs)

            # Dropping a required overview row (e.g. 验收状态) must fail!
            missing_row = "\n".join(
                ln for ln in original_readme.splitlines() if not ln.startswith("| 验收状态 |")
            ) + "\n"
            readme_path.write_text(missing_row, encoding="utf-8")
            self.assertTrue(any("缺少必选行" in e and "验收状态" in e for e in check_repo(root)))
            readme_path.write_text(original_readme, encoding="utf-8")

            # Tampering with model README AUTO-RECIPES table must fail strict_index and be repaired by index.
            model_readme = recipe_dir.parent / "README.md"
            model_readme.write_text(
                model_readme.read_text(encoding="utf-8").replace("0（纯上游）", "手改内容"),
                encoding="utf-8",
            )
            self.assertTrue(any("支持的特性与后端" in e for e in check_repo(root, strict_index=True)))
            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)
            self.assertEqual(check_repo(root, strict_index=True), [])

            # Family-level README and legacy models/README.md must both be rejected!
            family_readme = recipe_dir.parent.parent / "README.md"
            family_readme.write_text("# GLM\n", encoding="utf-8")
            self.assertTrue(any("模型系列目录不建 README" in e for e in check_repo(root)))
            family_readme.unlink()

            legacy_models_readme = root / "models" / "README.md"
            legacy_models_readme.write_text("# old\n", encoding="utf-8")
            self.assertTrue(any("已取消独立模型总索引" in e for e in check_repo(root)))
            legacy_models_readme.unlink()

            # Duplicate concrete model name across families must be rejected!
            dup_recipe = "AltGLM/GLM-5.4/verl-megatron-sglang-base"
            self.assertEqual(cli_main(["--root", str(root), "init", dup_recipe, "--no-patches"]), 0)
            self.assertTrue(any("模型名 'GLM-5.4'" in e and "重复" in e for e in check_repo(root)))
            shutil.rmtree(root / "models" / "AltGLM")
            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)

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
            script_path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n", encoding="utf-8")

            # PR scope guard: touching models/<recipe>/... + tests/ must fail,
            # while a framework PR touching tools/ + models/.gitkeep or model PR touching models/<recipe> + README.md must pass.
            pr_errs = check_repo(root, pr_files=[f"models/{recipe}/manifest.yaml", "tests/test_recipes.py"])
            self.assertTrue(any("PR 范围冲突" in e for e in pr_errs), pr_errs)
            self.assertEqual(check_repo(root, pr_files=["models/.gitkeep", "models/README.md", "tools/recipe.py"]), [])
            self.assertEqual(check_repo(root, pr_files=[f"models/{recipe}/manifest.yaml", "README.md"]), [])

    def test_model_readme_feature_rows_multi_backend_and_root_aggregation(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = make_temp_workspace(tmp_path)
            src = tmp_path / "src"
            commits = {
                name: init_dummy_git_repo(src / name, f"{name}.py", "V = 1\n")
                for name in ("verl", "fsdpturbo", "megatron", "vllm", "sglang")
            }

            r1 = "Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base"
            r2 = "Qwen/Qwen4-35B-A3B/verl-megatron-sglang-lowp-0diff"
            self.assertEqual(cli_main(["--root", str(root), "init", r1, "--no-patches"]), 0)
            self.assertEqual(cli_main(["--root", str(root), "init", r2, "--no-patches"]), 0)

            # r1 stays draft (features=[] inferred from tag='base'); r2 is verified with [mxfp8, zero-diff].
            fill_verified_recipe_fields(
                root,
                r2,
                {"verl": commits["verl"], "megatron": commits["megatron"], "sglang": commits["sglang"]},
                zero_patch=True,
            )
            m2_path = root / "models" / r2 / "manifest.yaml"
            m2 = yaml.safe_load(m2_path.read_bytes())
            m2["features"] = ["mxfp8", "zero-diff"]
            m2_path.write_text(yaml.safe_dump(m2, allow_unicode=True, sort_keys=False), encoding="utf-8")

            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)
            self.assertEqual(check_repo(root, strict_index=True), [])

            model_md = (root / "models" / "Qwen" / "Qwen4-35B-A3B" / "README.md").read_text(encoding="utf-8")
            self.assertIn("| **Base (BF16)** | [`verl` + `fsdpturbo` + `vllm` (`base`)](verl-fsdpturbo-vllm-base/README.md) | 草稿 |", model_md)
            self.assertIn("| **Zero Diff** | [`verl` + `megatron` + `sglang` (`lowp-0diff`)](verl-megatron-sglang-lowp-0diff/README.md) | 已验证 |", model_md)
            self.assertIn("| **低精 (MXFP8/FP8)** | [`verl` + `megatron` + `sglang` (`lowp-0diff`)](verl-megatron-sglang-lowp-0diff/README.md) | 已验证 |", model_md)
            self.assertIn("| **LoRA** | — | — | — | — |", model_md)
            self.assertIn("| **MTP** | — | — | — | — |", model_md)
            self.assertIn("| **EPLB** | — | — | — | — |", model_md)

            # Root README shows ONE row for Qwen4-35B-A3B, both backends, and ONLY verified features (not draft Base!).
            root_md = (root / "README.md").read_text(encoding="utf-8")
            self.assertIn(
                "| [Qwen4-35B-A3B](models/Qwen/Qwen4-35B-A3B/README.md) | "
                "`verl` / `fsdpturbo` / `vllm` · `verl` / `megatron` / `sglang` | "
                "Zero Diff、低精 (MXFP8/FP8) | 1 / 2 |",
                root_md,
            )

    def test_verified_recipe_blocks_unverified_or_failed_stages(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = make_temp_workspace(tmp_path)
            src = tmp_path / "src"
            commits = {
                name: init_dummy_git_repo(src / name, f"{name}.py", "V = 1\n")
                for name in ("verl", "fsdpturbo", "sglang")
            }
            recipe = "Qwen/Qwen3-32B/verl-fsdpturbo-sglang-base"
            self.assertEqual(cli_main(["--root", str(root), "init", recipe, "--no-patches"]), 0)
            fill_verified_recipe_fields(root, recipe, commits, zero_patch=True)
            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)
            self.assertEqual(check_repo(root, strict_index=True), [])

            readme_path = root / "models" / recipe / "README.md"
            good_text = readme_path.read_text(encoding="utf-8")

            # Verified recipe cannot leave 训练验证 as 未执行 or mark 预检 as 失败.
            readme_path.write_text(good_text.replace("训练验证：通过", "训练验证：未执行"), encoding="utf-8")
            errs = check_repo(root)
            self.assertTrue(any("训练验证" in e and "必须为「通过」" in e for e in errs), errs)

            readme_path.write_text(good_text.replace("预检：通过", "预检：失败"), encoding="utf-8")
            errs = check_repo(root)
            self.assertTrue(any("不允许存在失败的验收阶段" in e for e in errs), errs)

            # Parenthetical note after a valid status token is allowed (e.g. 预检：不适用（直接跑完训练）).
            readme_path.write_text(good_text.replace("预检：通过", "预检：不适用（直接跑完训练）"), encoding="utf-8")
            self.assertEqual(check_repo(root, strict_index=True), [])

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
            self.assertIn("评测 Reward（EM）", saved)
            self.assertIn("未记录训练原始 Reward。", saved)
            self.assertFalse((folder / "assets").exists())
            self.assertEqual(saved.count("### math ·"), 2)
            self.assertEqual(cli_main(args + ["index"]), 0)
            self.assertEqual(saved, readme.read_text(encoding="utf-8"))
            self.assertEqual(check_repo(root, strict_index=True), [])
            # Passing two eval columns at once (e.g. val_reward + val_acc_at_1) must be rejected to avoid duplicate eval charts.
            with patch("sys.stdin", io.StringIO("step,val_reward,val_acc_at_1\n0,0.7,0.7\n10,0.8,0.8\n")):
                self.assertEqual(cli_main(cmd + [second]), 1)
            self.assertEqual(saved, readme.read_text(encoding="utf-8"))
            for data in ("1,nan", "1,1.1", "1,0\n1,0.2", "0,hello", "0,0,1"):
                with self.subTest(data=data):
                    with patch("sys.stdin", io.StringIO("step,val_acc_at_1\n" + data)):
                        self.assertEqual(cli_main(cmd + [second]), 1)
                    self.assertEqual(saved, readme.read_text(encoding="utf-8"))
            readme.write_text(saved.replace("| 0 | 0.00% |", "| 0 | 1.00% |"), encoding="utf-8")
            self.assertTrue(any("报告、图表或卡数" in e for e in check_repo(root)))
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
            data = (
                "step,train_reward,val_acc_at_1,step_s,gen_s,eval_s,tokens\n"
                "0,,0.71,,,3,\n"
                "1,0.62,,10,4,,100\n"
                "10,0.79,0.77,20,,5,200\n"
            )
            with patch("sys.stdin", io.StringIO(data)):
                self.assertEqual(cli_main(["--root", str(root), "report", recipe, "geo3k-grpo", "20261229-r01"]), 0)
            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)
            report_text = (folder / "README.md").read_text(encoding="utf-8")
            self.assertFalse(list(folder.glob("*.csv")))
            self.assertFalse(list(folder.glob("run-*")))
            self.assertIn("[训练脚本](scripts/train.sh)", report_text)
            self.assertIn("`custom` · `base` / `exploratory`", report_text)
            self.assertIn("1.25 token/s/卡", report_text)
            self.assertNotIn(".csv", report_text)
            self.assertIn("assets/run-geo3k-grpo-20261229-r01-train-reward.svg", report_text)
            self.assertIn("assets/run-geo3k-grpo-20261229-r01-eval-acc.svg", report_text)
            self.assertIn("| Rollout 生成 | 1 | 4.00 | 4.00 | 4.00 | 40.0% |", report_text)
            self.assertIn("| 独立评测 | 2 | 4.00 | 4.00 | 5.00 | — |", report_text)

            train_svg = folder / "assets" / "run-geo3k-grpo-20261229-r01-train-reward.svg"
            eval_svg = folder / "assets" / "run-geo3k-grpo-20261229-r01-eval-acc.svg"
            self.assertTrue(train_svg.is_file())
            self.assertTrue(eval_svg.is_file())
            for svg_path in (train_svg, eval_svg):
                svg_content = svg_path.read_text(encoding="utf-8")
                ET.fromstring(svg_content)
                self.assertNotIn("<script", svg_content.lower())
            self.assertEqual(check_repo(root, strict_index=True), [])

            # Tampering with a generated SVG must fail integrity check!
            orig_svg = eval_svg.read_text(encoding="utf-8")
            eval_svg.write_text(orig_svg + "<!-- hacked -->\n", encoding="utf-8")
            self.assertTrue(any("报告、图表或卡数" in e for e in check_repo(root)))
            eval_svg.write_text(orig_svg, encoding="utf-8")

            # Unreferenced orphan file or non-SVG in assets/ must fail check!
            orphan = folder / "assets" / "stray.png"
            orphan.write_bytes(b"\x89PNG\r\n")
            self.assertTrue(any("仅允许存放由 report 生成的 .svg" in e for e in check_repo(root)))
            orphan.unlink()
            orphan_svg = folder / "assets" / "run-stale.svg"
            orphan_svg.write_text("<svg xmlns='http://www.w3.org/2000/svg'/>\n", encoding="utf-8")
            self.assertTrue(any("孤立图表文件" in e for e in check_repo(root)))
            orphan_svg.unlink()

            # Oversized attachment (>512 KiB) must be rejected!
            (folder / "run-oversized.yaml").write_bytes(b"1,0.77\n" * 100_000)
            self.assertTrue(any("512 KiB" in e for e in check_repo(root)))

    def test_dense_raw_train_reward_and_eval_reward_two_svg_charts_and_cleanup(self):
        with TemporaryDirectory() as tmp:
            root = make_temp_workspace(Path(tmp))
            recipe = "Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base"
            args = ["--root", str(root)]
            self.assertEqual(cli_main(args + ["init", recipe, "--no-patches"]), 0)
            self.assertEqual(
                cli_main(args + ["new-run", recipe, "geo3k-grpo", "--run-id", "20261230-r01", "--cards", "8"]),
                0,
            )

            # 129-step dense raw training reward (including negative start) + 13 eval reward points.
            csv_lines = ["step,train_reward,val_reward,step_s,tokens"]
            csv_lines.append("0,,-0.05,,")
            for step in range(1, 130):
                raw_r = -0.15 + 0.95 * (step / 129.0) + (0.04 if step % 3 == 0 else -0.02)
                eval_r = f"{0.10 + 0.70 * (step / 120.0):.4f}" if step % 10 == 0 else ""
                csv_lines.append(f"{step},{raw_r:.4f},{eval_r},86.5,92000")

            with patch("sys.stdin", io.StringIO("\n".join(csv_lines) + "\n")):
                self.assertEqual(cli_main(args + ["report", recipe, "geo3k-grpo", "20261230-r01"]), 0)
            self.assertEqual(cli_main(args + ["index"]), 0)

            folder = root / "models" / recipe
            readme_text = (folder / "README.md").read_text(encoding="utf-8")
            self.assertIn("#### 原始 Reward（训练）", readme_text)
            self.assertIn("#### 评测 Reward", readme_text)
            self.assertIn("末 10 步均值", readme_text)
            self.assertIn("抽样步原始 Reward（展示", readme_text)

            train_svg = folder / "assets" / "run-geo3k-grpo-20261230-r01-train-reward.svg"
            eval_svg = folder / "assets" / "run-geo3k-grpo-20261230-r01-eval-reward.svg"
            self.assertTrue(train_svg.is_file())
            self.assertTrue(eval_svg.is_file())
            train_svg_text = train_svg.read_text(encoding="utf-8")
            eval_svg_text = eval_svg.read_text(encoding="utf-8")
            ET.fromstring(train_svg_text)
            ET.fromstring(eval_svg_text)
            # Dense training curve includes MA legend, two polylines (raw + MA), and y=0 dashed baseline.
            self.assertIn("MA-13", train_svg_text)
            self.assertEqual(train_svg_text.count("<polyline "), 2)
            self.assertIn('stroke-dasharray="4 3"', train_svg_text)
            self.assertLess(train_svg.stat().st_size, 32 * 1024)
            self.assertLess(eval_svg.stat().st_size, 32 * 1024)
            self.assertEqual(check_repo(root, strict_index=True), [])

            # Updating the same run to only val_acc_at_1 automatically prunes stale SVGs.
            with patch("sys.stdin", io.StringIO("step,val_acc_at_1\n0,0.70\n10,0.78\n")):
                self.assertEqual(cli_main(args + ["report", recipe, "geo3k-grpo", "20261230-r01"]), 0)
            self.assertFalse(train_svg.exists())
            self.assertFalse(eval_svg.exists())
            self.assertTrue((folder / "assets" / "run-geo3k-grpo-20261230-r01-eval-acc.svg").is_file())
            self.assertEqual(check_repo(root, strict_index=True), [])


if __name__ == "__main__":
    unittest.main()
