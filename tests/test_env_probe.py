"""Tests for tools/env_probe.py (PEP 610, PEP 376 RECORD, diffs, NPU/env sanitization) and cross-checks."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from tools.env_probe import (
    capture_whitelisted_env_vars,
    compute_pep376_sha256,
    compute_freeze_diff,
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
    def test_pep610_editable_wheel_vcs_and_pep376_record_detection(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "repo"
            shutil.copytree(REPO_ROOT / "templates", root / "templates")
            (root / "models").mkdir(parents=True)
            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)

            recipe = "Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base"
            self.assertEqual(cli_main(["--root", str(root), "init", recipe, "--no-patches"]), 0)
            recipe_dir = root / "models" / recipe

            src = tmp_path / "src"
            verl_sha = make_git_repo(src / "verl", "https://github.com/verl-project/verl.git")
            fsdp_sha = make_git_repo(src / "fsdpturbo", "https://gitcode.com/Ascend/FSDPTurbo.git")
            vllm_sha = make_git_repo(src / "vllm", "https://github.com/vllm-project/vllm.git")

            # Populate manifest repos with matching commits.
            manifest_path = recipe_dir / "manifest.yaml"
            data = yaml.safe_load(manifest_path.read_bytes())
            data["repos"]["verl"]["url"] = "https://github.com/verl-project/verl.git"
            data["repos"]["verl"]["commit"] = verl_sha
            data["repos"]["fsdpturbo"]["url"] = "https://gitcode.com/Ascend/FSDPTurbo.git"
            data["repos"]["fsdpturbo"]["commit"] = fsdp_sha
            data["repos"]["vllm"]["url"] = "https://github.com/vllm-project/vllm.git"
            data["repos"]["vllm"]["commit"] = vllm_sha
            manifest_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

            # Create fake site-packages with:
            # 1) editable git repo 'verl' (clean)
            # 2) PyPI package 'transformers' with valid PEP 376 RECORD
            # 3) PyPI packages 'torch' and 'torch-npu'
            # 4) local wheel 'sgl-kernel-npu'
            # 5) VCS package with credentials in URL (must be stripped!)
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
            base_freeze.write_text("torch==2.13.0+cpu\ntransformers==4.50.0\nold-pkg==1.0.0\n", encoding="utf-8")

            # Capture environment cleanly.
            rc = cli_main(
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
                    "--cards",
                    "8",
                    "--cann",
                    "9.3.0.P253",
                    "--driver",
                    "25.1.rc3.2",
                    "--base-freeze",
                    str(base_freeze),
                    "--site-path",
                    str(site_dir),
                    "--skip-system-probe",
                ]
            )
            self.assertEqual(rc, 0)

            snap = json.loads((recipe_dir / "env" / "snapshot.json").read_text(encoding="utf-8"))
            self.assertEqual(snap["modified_site_packages"], [])
            self.assertEqual(len(snap["editable_packages"]), 1)
            self.assertEqual(snap["editable_packages"][0]["commit"], verl_sha)
            self.assertFalse(snap["editable_packages"][0]["dirty"])
            self.assertEqual(snap["editable_packages"][0]["repo_key"], "verl")

            # Local wheel must keep basename only; VCS URL must strip credentials.
            wheel_entry = next(x for x in snap["direct_url_packages"] if x["package"] == "sgl-kernel-npu")
            self.assertEqual(wheel_entry["archive_filename"], "sgl_kernel_npu-0.1.2-cp312-linux_aarch64.whl")
            vcs_entry = next(x for x in snap["direct_url_packages"] if x["package"] == "extra-vcs")
            self.assertNotIn("secret123", vcs_entry["url"])
            self.assertEqual(vcs_entry["url"], "https://github.com/org/extra-vcs.git")

            # Diff against base-freeze.txt must capture upgrade + additions + removals.
            diff_data = json.loads((recipe_dir / "env" / "env-diff.json").read_text(encoding="utf-8"))
            self.assertEqual(diff_data["pip_diff"]["changed"]["transformers"], {"from": "4.50.0", "to": "5.26.0"})
            self.assertIn("old-pkg", diff_data["pip_diff"]["removed"])
            self.assertIn("torch-npu", diff_data["pip_diff"]["added"])

            # Manifest env auto-populated & full check passes cleanly.
            updated_manifest = yaml.safe_load(manifest_path.read_bytes())
            self.assertEqual(updated_manifest["env"]["torch"], "2.13.0+cpu")
            self.assertEqual(updated_manifest["env"]["torch_npu"], "2.13.0.post1")
            self.assertEqual(updated_manifest["env"]["packages"]["transformers"], "5.26.0")
            self.assertEqual(check_repo(root, strict_index=True), [])

            # --- Now simulate sneaky IN-PLACE monkey-patch inside site-packages/transformers ---
            (site_dir / "transformers" / "modeling_qwen.py").write_bytes(b"def forward(): return 999  # hacked\n")
            rc = cli_main(
                [
                    "--root",
                    str(root),
                    "capture-env",
                    recipe,
                    "--site-path",
                    str(site_dir),
                    "--skip-system-probe",
                ]
            )
            self.assertEqual(rc, 0)
            snap2 = json.loads((recipe_dir / "env" / "snapshot.json").read_text(encoding="utf-8"))
            self.assertEqual(len(snap2["modified_site_packages"]), 1)
            self.assertEqual(snap2["modified_site_packages"][0]["package"], "transformers")
            self.assertEqual(snap2["modified_site_packages"][0]["reason"], "hash_mismatch")

            # Check must catch unacknowledged site-packages modification even in draft!
            errs = check_repo(root)
            self.assertTrue(any("site-packages" in e and "transformers" in e for e in errs), errs)

            # --- Now simulate dirty editable repo while manifest claims patch: null ---
            (src / "verl" / "mod.py").write_bytes(b"X = 2\n")
            # Restore transformers so we isolate the dirty-editable check.
            (site_dir / "transformers" / "modeling_qwen.py").write_bytes(b"def forward(): return 1\n")
            self.assertEqual(
                cli_main(["--root", str(root), "capture-env", recipe, "--site-path", str(site_dir), "--skip-system-probe"]),
                0,
            )
            errs = check_repo(root)
            self.assertTrue(any("dirty=true" in e for e in errs), errs)

            # --- Simulate an UNREGISTERED editable package ---
            (src / "verl" / "mod.py").write_bytes(b"X = 1\n")
            # A different remote alone does not change the commit SHA within the same second.
            make_git_repo(src / "hidden-ops", "https://github.com/org/hidden-ops.git", content="HIDDEN_OPS = True\n")
            make_fake_dist(
                site_dir,
                "hidden-ops",
                "0.1.0",
                direct_url={"url": (src / "hidden-ops").as_uri(), "dir_info": {"editable": True}},
            )
            self.assertEqual(
                cli_main(["--root", str(root), "capture-env", recipe, "--site-path", str(site_dir), "--skip-system-probe"]),
                0,
            )
            errs = check_repo(root)
            self.assertTrue(any("hidden-ops" in e and "未在 manifest.yaml" in e for e in errs), errs)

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

        diff = compute_freeze_diff("a==1.0\nb==2.0\n", "a==1.0\nb==2.1\nc==3.0  # wheel:c-3.0.whl\n")
        self.assertEqual(diff["added"], {"c": "3.0"})
        self.assertEqual(diff["changed"], {"b": {"from": "2.0", "to": "2.1"}})
        self.assertEqual(diff["non_pypi_overrides"], {"c": "wheel:c-3.0.whl"})


if __name__ == "__main__":
    unittest.main()
