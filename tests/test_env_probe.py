"""Tests for tools/env_probe.py (PEP 610, PEP 376 RECORD, diffs, host mode) and manifest-only env consolidation."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from tools.env_probe import (
    _standalone_main as env_probe_main,
    capture_whitelisted_env_vars,
    compute_freeze_diff,
    compute_pep376_sha256,
    extract_version_from_archive,
    filter_docker_diff_lines,
    parse_npu_smi_output,
)
from tools.recipe import check_repo, main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_IMAGE_ID = "sha256:" + "a" * 64


def git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def make_git_repo(repo_dir: Path, remote: str, filename: str = "mod.py", content: str = "X = 1\n") -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    git(repo_dir, "init", "-q")
    git(repo_dir, "config", "user.name", "tester")
    git(repo_dir, "config", "user.email", "tester@example.com")
    git(repo_dir, "config", "core.autocrlf", "false")
    git(repo_dir, "remote", "add", "origin", remote)
    (repo_dir / filename).write_bytes(content.encode("utf-8"))
    git(repo_dir, "add", filename)
    git(repo_dir, "commit", "-q", "-m", "init")
    return git(repo_dir, "rev-parse", "HEAD")


def make_fake_dist(
    site_dir: Path,
    name: str,
    version: str,
    *,
    files: dict[str, bytes] | None = None,
    direct_url: dict | None = None,
) -> Path:
    dist_name = name.replace("-", "_")
    dist_info = site_dir / f"{dist_name}-{version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        encoding="utf-8",
    )
    record_rows: list[str] = []
    if files:
        for rel, content in files.items():
            fpath = site_dir / rel
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_bytes(content)
            digest = compute_pep376_sha256(fpath)
            record_rows.append(f"{rel},{digest},{len(content)}")
    if direct_url is not None:
        (dist_info / "direct_url.json").write_text(json.dumps(direct_url), encoding="utf-8")
    record_rows.append(f"{dist_info.name}/RECORD,,")
    (dist_info / "RECORD").write_text("\n".join(record_rows) + "\n", encoding="utf-8")
    return dist_info


class EnvProbeUnitTest(unittest.TestCase):
    def test_capture_env_writes_manifest_only_and_enforces_pep610_and_pep376(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "repo"
            shutil.copytree(REPO_ROOT / "templates", root / "templates")
            shutil.copy2(REPO_ROOT / "README.md", root / "README.md")
            (root / "models").mkdir(parents=True)
            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)

            recipe = "Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base"
            self.assertEqual(cli_main(["--root", str(root), "init", recipe, "--no-patches"]), 0)
            recipe_dir = root / "models" / recipe

            src = tmp_path / "src"
            verl_sha = make_git_repo(src / "verl", "https://github.com/verl-project/verl.git")
            fsdp_sha = make_git_repo(src / "fsdpturbo", "https://gitcode.com/Ascend/FSDPTurbo.git")
            vllm_sha = make_git_repo(src / "vllm", "https://github.com/vllm-project/vllm.git")

            manifest_path = recipe_dir / "manifest.yaml"
            data = yaml.safe_load(manifest_path.read_bytes())
            data["repos"]["verl"]["url"] = "https://github.com/verl-project/verl.git"
            data["repos"]["verl"]["commit"] = verl_sha
            data["repos"]["fsdpturbo"]["url"] = "https://gitcode.com/Ascend/FSDPTurbo.git"
            data["repos"]["fsdpturbo"]["commit"] = fsdp_sha
            data["repos"]["vllm"]["url"] = "https://github.com/vllm-project/vllm.git"
            data["repos"]["vllm"]["commit"] = vllm_sha
            manifest_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

            site_dir = tmp_path / "site-packages"
            make_fake_dist(
                site_dir,
                "verl",
                "0.7.0",
                direct_url={"url": (src / "verl").as_uri(), "dir_info": {"editable": True}},
            )
            make_fake_dist(
                site_dir,
                "transformers",
                "5.26.0",
                files={"transformers/modeling_qwen.py": b"def forward(): return 1\n"},
            )
            make_fake_dist(site_dir, "torch", "2.13.0+cpu")
            make_fake_dist(site_dir, "torch-npu", "2.13.0.post1")
            make_fake_dist(site_dir, "triton-ascend", "3.6.0+ascend")
            make_fake_dist(site_dir, "memfabric-hybrid", "1.2.0")
            make_fake_dist(site_dir, "mindspeed-rl", "0.9.0")
            make_fake_dist(site_dir, "asc-op-compile-base", "0.1.0")
            make_fake_dist(site_dir, "auto-tune", "0.1.0")
            make_fake_dist(
                site_dir,
                "sgl-kernel-npu",
                "0.1.2",
                direct_url={
                    "url": "file:///tmp/wheels/sgl_kernel_npu-0.1.2-cp312-linux_aarch64.whl",
                    "archive_info": {"hash": "sha256=deadbeef"},
                },
            )
            make_fake_dist(
                site_dir,
                "extra-vcs",
                "0.0.1",
                direct_url={
                    "url": "https://alice:secret123@github.com/org/extra-vcs.git",
                    "vcs_info": {"vcs": "git", "commit_id": "1" * 40},
                },
            )

            base_freeze = tmp_path / "base-freeze.txt"
            base_freeze.write_text(
                "torch==2.13.0+cpu\n"
                "transformers==4.50.0\n"
                "triton-ascend==3.6.0+ascend\n"
                "memfabric-hybrid==1.2.0\n"
                "mindspeed-rl==0.9.0\n"
                "asc-op-compile-base==0.1.0\n"
                "auto-tune==0.1.0\n"
                "old-pkg==1.0.0\n",
                encoding="utf-8",
            )
            external_dump = tmp_path / "debug-dump"

            # Reject dumping inside the recipe folder.
            self.assertEqual(
                cli_main(
                    [
                        "--root",
                        str(root),
                        "capture-env",
                        recipe,
                        "--dump-dir",
                        str(recipe_dir / "env"),
                        "--site-path",
                        str(site_dir),
                        "--skip-system-probe",
                    ]
                ),
                1,
            )

            # Capture cleanly: writes summary into manifest.yaml, NO models/<recipe>/env/ created.
            rc = cli_main(
                [
                    "--root",
                    str(root),
                    "capture-env",
                    recipe,
                    "--mode",
                    "container",
                    "--image",
                    "ascend-rl:v1",
                    "--image-id",
                    VALID_IMAGE_ID,
                    "--npu",
                    "Ascend 950DT",
                    "--cards",
                    "8",
                    "--cann",
                    "9.3.0.P253",
                    "--driver",
                    "25.1.rc3.2",
                    "--base-freeze",
                    str(base_freeze),
                    "--dump-dir",
                    str(external_dump),
                    "--site-path",
                    str(site_dir),
                    "--skip-system-probe",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertFalse((recipe_dir / "env").exists())

            # External debug dump keeps sanitized VCS URL & clean wheel basename.
            dump_snap = json.loads((external_dump / "snapshot.json").read_text(encoding="utf-8"))
            wheel_entry = next(x for x in dump_snap["direct_url_packages"] if x["package"] == "sgl-kernel-npu")
            self.assertEqual(wheel_entry["archive_filename"], "sgl_kernel_npu-0.1.2-cp312-linux_aarch64.whl")
            vcs_entry = next(x for x in dump_snap["direct_url_packages"] if x["package"] == "extra-vcs")
            self.assertEqual(vcs_entry["url"], "https://github.com/org/extra-vcs.git")

            # Manifest env populated cleanly: Ascend ecosystem packages (triton-ascend, memfabric-hybrid,
            # mindspeed-rl, sgl-kernel-npu) are always captured, while noisy internal CANN wheels are excluded.
            updated_manifest = yaml.safe_load(manifest_path.read_bytes())
            self.assertEqual(updated_manifest["env"]["mode"], "container")
            self.assertEqual(updated_manifest["env"]["torch"], "2.13.0+cpu")
            self.assertEqual(updated_manifest["env"]["torch_npu"], "2.13.0.post1")
            self.assertEqual(updated_manifest["env"]["packages"]["transformers"], "5.26.0")
            self.assertEqual(updated_manifest["env"]["packages"]["sgl-kernel-npu"], "0.1.2")
            self.assertEqual(updated_manifest["env"]["packages"]["triton-ascend"], "3.6.0+ascend")
            self.assertEqual(updated_manifest["env"]["packages"]["memfabric-hybrid"], "1.2.0")
            self.assertEqual(updated_manifest["env"]["packages"]["mindspeed-rl"], "0.9.0")
            self.assertNotIn("asc-op-compile-base", updated_manifest["env"]["packages"])
            self.assertNotIn("auto-tune", updated_manifest["env"]["packages"])
            self.assertNotIn("verl", updated_manifest["env"]["packages"])
            self.assertEqual(updated_manifest["env"]["site_modifications"], [])
            self.assertEqual(check_repo(root, strict_index=True), [])

            # Forking an Ascend repo (e.g. triton_ascend or fsdpturbo) without declaring upstream must be caught!
            fork_check_data = yaml.safe_load(manifest_path.read_bytes())
            fork_check_data["repos"]["triton_ascend"] = {
                "url": "https://github.com/personal-fork/triton-ascend.git",
                "commit": verl_sha,
                "patch": None,
                "upstream": None,
            }
            manifest_path.write_text(yaml.safe_dump(fork_check_data, allow_unicode=True, sort_keys=False), encoding="utf-8")
            errs = check_repo(root)
            self.assertTrue(any("triton_ascend" in e and "upstream" in e for e in errs), errs)
            # Restore original manifest cleanly before continuing.
            manifest_path.write_text(yaml.safe_dump(updated_manifest, allow_unicode=True, sort_keys=False), encoding="utf-8")

            # --- Sneaky IN-PLACE monkey-patch inside site-packages/transformers ---
            (site_dir / "transformers" / "modeling_qwen.py").write_bytes(b"def forward(): return 999  # hacked\n")
            self.assertEqual(
                cli_main(["--root", str(root), "capture-env", recipe, "--site-path", str(site_dir), "--skip-system-probe"]),
                0,
            )
            mod_manifest = yaml.safe_load(manifest_path.read_bytes())
            self.assertEqual(mod_manifest["env"]["site_modifications"], ["transformers (1 file)"])
            errs = check_repo(root)
            self.assertTrue(any("site_modifications" in e and "transformers" in e and "异常与结论边界" in e for e in errs), errs)
            # Documenting transformers under '## 异常与结论边界' satisfies draft disclosure requirement.
            readme_path = recipe_dir / "README.md"
            readme_orig = readme_path.read_text(encoding="utf-8")
            readme_path.write_text(
                readme_orig.replace("结论边界与缺口", "结论边界与缺口（含 transformers 临时改包）"),
                encoding="utf-8",
            )
            self.assertEqual(check_repo(root, strict_index=True), [])
            readme_path.write_text(readme_orig, encoding="utf-8")

            # --- Dirty editable repo with patch: null is blocked live by capture-env ---
            (site_dir / "transformers" / "modeling_qwen.py").write_bytes(b"def forward(): return 1\n")
            (src / "verl" / "mod.py").write_bytes(b"X = 2\n")
            self.assertEqual(
                cli_main(["--root", str(root), "capture-env", recipe, "--site-path", str(site_dir), "--skip-system-probe"]),
                1,
            )

            # --- Unregistered editable repo is blocked live by capture-env ---
            (src / "verl" / "mod.py").write_bytes(b"X = 1\n")
            make_git_repo(src / "hidden-ops", "https://github.com/org/hidden-ops.git", content="HIDDEN_OPS = True\n")
            make_fake_dist(
                site_dir,
                "hidden-ops",
                "0.1.0",
                direct_url={"url": (src / "hidden-ops").as_uri(), "dir_info": {"editable": True}},
            )
            self.assertEqual(
                cli_main(["--root", str(root), "capture-env", recipe, "--site-path", str(site_dir), "--skip-system-probe"]),
                1,
            )

    def test_npu_smi_parser_docker_diff_filter_and_env_var_sanitization(self):
        sample_smi = (
            "+-------------------------------------------------------------------------------------------+\n"
            "| npu-smi 25.1.rc3.2               Version: 25.1.rc3.2                                      |\n"
            "+---------------------------+---------------+-----------------------------------------------+\n"
            "| 0     950DT               | OK            | 70.1            35                0    / 0    |\n"
            "| 1     950DT               | OK            | 71.0            36                0    / 0    |\n"
        )
        parsed = parse_npu_smi_output(sample_smi)
        self.assertEqual(parsed, {"npu": "Ascend 950DT", "cards": 2, "driver": "25.1.rc3.2"})

        raw_diff = (
            "C /usr/local/lib/python3.12/site-packages/transformers/modeling_qwen.py\n"
            "A /usr/local/Ascend/ascend-toolkit/latest/opp/custom.so\n"
            "A /usr/local/lib/python3.12/site-packages/transformers/__pycache__/a.pyc\n"
            "A /tmp/scratch.log\n"
            "C /root/.bashrc\n"
        )
        filtered = filter_docker_diff_lines(raw_diff)
        self.assertEqual(filtered["modified"], ["/usr/local/lib/python3.12/site-packages/transformers/modeling_qwen.py"])
        self.assertEqual(filtered["added"], ["/usr/local/Ascend/ascend-toolkit/latest/opp/custom.so"])
        self.assertEqual(filtered["deleted"], [])

        env_vars = capture_whitelisted_env_vars(
            {
                "HCCL_OP_EXPANSION_MODE": "AIV",
                "TASK_QUEUE_ENABLE": "2",
                "VLLM_ASCEND_TASK_QUEUE_ENABLE": "1",
                "HCCL_SECRET_KEY": "do-not-capture",
                "ASCEND_HOST_IP": "192.168.1.5",
                "RAY_CACHE": "/home/alice/ray",
                "UNRELATED_VAR": "abc",
            }
        )
        self.assertEqual(
            env_vars,
            {
                "HCCL_OP_EXPANSION_MODE": "AIV",
                "TASK_QUEUE_ENABLE": "2",
                "VLLM_ASCEND_TASK_QUEUE_ENABLE": "1",
            },
        )

    def test_direct_url_wheel_diff_unquote_and_pip_list_json_no_false_positives(self):
        self.assertEqual(
            extract_version_from_archive("torch-2.13.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl"),
            "2.13.0+cpu",
        )
        self.assertEqual(
            extract_version_from_archive("affinity_bind-26.3.0-py3-none-any.whl"),
            "26.3.0",
        )

        base_raw_freeze = (
            "affinity-bind @ file:///usr/local/Ascend/affinity_bind-26.3.0-py3-none-any.whl#sha256=1111\n"
            "schedule-search @ file:///usr/local/Ascend/schedule_search-0.1.0-py3-none-any.whl\n"
            "torch @ file:///opt/wheels/torch-2.13.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl\n"
            "transformers==4.50.0\n"
        )
        cur_probe_freeze = (
            "affinity-bind==26.3.0  # wheel:affinity_bind-26.3.0-py3-none-any.whl\n"
            "schedule-search==0.0.1  # wheel:schedule_search-0.1.0-py3-none-any.whl\n"
            "torch==2.13.0+cpu  # wheel:torch-2.13.0+cpu-cp312-cp312-manylinux_2_28_aarch64.whl\n"
            "transformers==5.26.0\n"
            "verl==0.11.0.dev0  # editable git:2379abf57dd0 dirty=false\n"
        )
        diff = compute_freeze_diff(base_raw_freeze, cur_probe_freeze)
        self.assertEqual(diff["changed"], {"transformers": {"from": "4.50.0", "to": "5.26.0"}})
        self.assertEqual(diff["added"], {"verl": "0.11.0.dev0"})
        self.assertEqual(diff["removed"], {})
        self.assertEqual(diff["non_pypi_overrides"], {"verl": "editable git:2379abf57dd0 dirty=false"})

        base_json = json.dumps(
            [
                {"name": "affinity-bind", "version": "26.3.0"},
                {"name": "torch", "version": "2.13.0+cpu"},
                {"name": "transformers", "version": "4.50.0"},
            ]
        )
        diff_json = compute_freeze_diff(base_json, cur_probe_freeze)
        self.assertEqual(diff_json["changed"], {"transformers": {"from": "4.50.0", "to": "5.26.0"}})
        self.assertNotIn("torch", diff_json["changed"])
        self.assertNotIn("affinity-bind", diff_json["changed"])

    def test_host_mode_verified_without_image_and_base_snapshot_record_filtering(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "repo"
            shutil.copytree(REPO_ROOT / "templates", root / "templates")
            shutil.copy2(REPO_ROOT / "README.md", root / "README.md")
            (root / "models").mkdir(parents=True)
            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)

            recipe = "Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base"
            self.assertEqual(cli_main(["--root", str(root), "init", recipe, "--no-patches"]), 0)
            recipe_dir = root / "models" / recipe

            # Verify train.sh template uses 5 parent traversals (../../../../..).
            train_sh_text = (recipe_dir / "scripts" / "train.sh").read_text(encoding="utf-8")
            self.assertIn("${SCRIPT_DIR}/../../../../..", train_sh_text)

            src = tmp_path / "src"
            commits = {
                "verl": make_git_repo(src / "verl", "https://github.com/verl-project/verl.git"),
                "fsdpturbo": make_git_repo(src / "fsdpturbo", "https://gitcode.com/Ascend/FSDPTurbo.git"),
                "vllm": make_git_repo(src / "vllm", "https://github.com/vllm-project/vllm.git"),
            }

            site_dir = tmp_path / "site-packages"
            make_fake_dist(site_dir, "triton", "3.6.0", files={"triton/compiler.py": b"ORIG = 1\n"})
            (site_dir / "triton" / "compiler.py").write_bytes(b"ASCEND_OVERLAY = True\n")
            make_fake_dist(
                site_dir,
                "torch",
                "2.13.0+cpu",
                direct_url={
                    "url": "file:///opt/wheels/torch-2.13.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl",
                    "archive_info": {"hash": "sha256=1234"},
                },
            )
            make_fake_dist(site_dir, "torch-npu", "2.13.0.post1")
            make_fake_dist(
                site_dir,
                "transformers",
                "5.26.0",
                files={"transformers/modeling_qwen.py": b"def forward(): return 1\n"},
            )

            # Capture baseline snapshot with standalone zero-dep `tools.env_probe`.
            base_dir = tmp_path / "base-env"
            self.assertEqual(
                env_probe_main(
                    ["--out", str(base_dir), "--mode", "host", "--site-path", str(site_dir), "--skip-system-probe"]
                ),
                0,
            )
            base_snap = json.loads((base_dir / "snapshot.json").read_text(encoding="utf-8"))
            torch_wheel = next(x for x in base_snap["direct_url_packages"] if x["package"] == "torch")
            self.assertEqual(torch_wheel["archive_filename"], "torch-2.13.0+cpu-cp312-cp312-manylinux_2_28_aarch64.whl")

            # Add editable verl + new package on top of base host env.
            make_fake_dist(
                site_dir,
                "verl",
                "0.11.0.dev0",
                direct_url={"url": (src / "verl").as_uri(), "dir_info": {"editable": True}},
            )
            make_fake_dist(site_dir, "custom-helper", "1.2.3")

            manifest_path = recipe_dir / "manifest.yaml"
            data = yaml.safe_load(manifest_path.read_bytes())
            data["status"] = "verified"
            data["features"] = ["bf16"]
            data["repos"]["verl"].update(url="https://github.com/verl-project/verl.git", commit=commits["verl"])
            data["repos"]["fsdpturbo"].update(url="https://gitcode.com/Ascend/FSDPTurbo.git", commit=commits["fsdpturbo"])
            data["repos"]["vllm"].update(url="https://github.com/vllm-project/vllm.git", commit=commits["vllm"])
            data["entrypoints"] = {"train": {"repo": ".", "command": "bash scripts/train.sh"}}
            manifest_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

            (recipe_dir / "README.md").write_text(
                "# Qwen4-35B-A3B · verl + fsdpturbo + vllm (base)\n\n"
                "[模型页](../README.md) · [环境与源码清单](manifest.yaml) · [训练脚本](scripts/train.sh)\n\n"
                "## 实验概览\n\n"
                "| 项目 | 实测摘要 |\n"
                "| --- | --- |\n"
                "| 任务与协议 | Geo3K 多模态 GRPO / `custom` |\n"
                "| 硬件与并行 | 单机 8 × Ascend 950DT，共卡；FSDP8 + vLLM TP4 |\n"
                "| 训练进度 | 完成 129 / 300 步 |\n"
                "| 精度结果 | Acc@1：73.53% → 81.31%，+7.79 pp |\n"
                "| 性能与显存 | 133.24 token/s/卡，整步 86.72 s，Actor 峰值 43.30 GB |\n"
                "| 对照基线 | 首轮基线 |\n"
                "| 验收状态 | 源码恢复：通过 · 环境核验：通过 · 预检：不适用 · 训练验证：通过 |\n\n"
                "## 精度与性能\n\n"
                "- **精度口径**：Acc@1，验证集 601 条。\n"
                "- **性能口径**：宿主机自装环境，底座 triton 差异已通过基准快照过滤。\n\n"
                "<!-- AUTO-RUNS:START -->\n<!-- AUTO-RUNS:END -->\n\n"
                "## 异常与结论边界\n\n"
                "- **训练异常与观察**：无。\n"
                "- **结论边界与缺口**：无。\n",
                encoding="utf-8",
            )

            rc = cli_main(
                [
                    "--root",
                    str(root),
                    "capture-env",
                    recipe,
                    "--mode",
                    "host",
                    "--os",
                    "Ubuntu 22.04.5 LTS",
                    "--npu",
                    "Ascend 950DT",
                    "--cann",
                    "9.3.0.P253",
                    "--driver",
                    "25.1.rc3.2",
                    "--base-snapshot",
                    str(base_dir / "snapshot.json"),
                    "--site-path",
                    str(site_dir),
                    "--skip-system-probe",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertFalse((recipe_dir / "env").exists())

            updated = yaml.safe_load(manifest_path.read_bytes())
            self.assertEqual(updated["env"]["mode"], "host")
            self.assertIsNone(updated["env"]["image"])
            self.assertIsNone(updated["env"]["image_id"])
            self.assertEqual(updated["env"]["os"], "Ubuntu 22.04.5 LTS")
            self.assertEqual(updated["env"]["site_modifications"], [])
            # New package added on top of base freeze was automatically captured into env.packages!
            self.assertEqual(updated["env"]["packages"]["custom-helper"], "1.2.3")
            self.assertEqual(updated["env"]["packages"]["transformers"], "5.26.0")

            # Verified host-mode recipe with NO Docker image and NO env/ dir MUST PASS!
            self.assertEqual(check_repo(root, strict_index=True), [])

            # Now introduce a NEW site-packages monkey-patch on transformers -> MUST BLOCK verified!
            (site_dir / "transformers" / "modeling_qwen.py").write_bytes(b"def forward(): return 42\n")
            self.assertEqual(
                cli_main(
                    [
                        "--root",
                        str(root),
                        "capture-env",
                        recipe,
                        "--mode",
                        "host",
                        "--os",
                        "Ubuntu 22.04.5 LTS",
                        "--base-snapshot",
                        str(base_dir / "snapshot.json"),
                        "--site-path",
                        str(site_dir),
                        "--skip-system-probe",
                    ]
                ),
                0,
            )
            errs = check_repo(root)
            self.assertTrue(any("site_modifications" in e and "transformers" in e and "verified" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
