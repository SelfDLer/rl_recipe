"""Unit tests for the optional rl-v1 validation protocol rules."""

import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from tools.recipe import (
    check_repo,
    check_rl_v1_coverage,
    check_rl_v1_quality,
    check_rl_v1_settings,
    main as cli_main,
)

ROOT = Path(__file__).resolve().parents[1]
RULES = yaml.safe_load((ROOT / "templates/protocols/rl-v1.yaml").read_bytes())


class ProtocolRlV1Test(unittest.TestCase):
    def test_coverage_rejects_missing_backward_and_fallback(self):
        fmt = RULES["precision"]["mxfp8"]
        evidence = {k: v for k, v in fmt.items() if k != "gemms"}
        evidence.update(
            target_modules=["ffn"],
            scale_and_rounding="round-to-nearest-even",
            kernel_evidence="ascend-profiler-trace",
            kept_high_precision=["router"],
            not_applicable={"shared_experts": "dense", "routed_experts": "dense"},
            coverage=[
                dict(module="dense_ffn", direction=d, expected=1, actual=1, fallback=0)
                for d in ("fprop", "dgrad", "wgrad")
            ],
        )
        cfg = {"profile": "mxfp8-ffn", "precision": evidence}

        errors: list[str] = []
        check_rl_v1_coverage(cfg, RULES, errors, "test")
        self.assertEqual(errors, [])

        evidence["coverage"][-1]["fallback"] = 1
        errors = []
        check_rl_v1_coverage(cfg, RULES, errors, "test")
        self.assertTrue(errors)

        evidence["coverage"][-1]["fallback"] = 0
        evidence["coverage"].pop()
        errors = []
        check_rl_v1_coverage(cfg, RULES, errors, "test")
        self.assertTrue(errors)

    def test_quality_pairs_by_seed_and_checks_worst_case(self):
        rows = [
            dict(
                seed=seed,
                initial_correct=500 + i * 100,
                final_correct=500 + i * 100,
                response_tokens=1000,
                card_seconds=10,
            )
            for i, seed in enumerate(RULES["phases"]["standard"]["seeds"])
        ]
        base = {"observations": rows}
        trial = {"observations": [row.copy() for row in reversed(rows)]}

        errors: list[str] = []
        check_rl_v1_quality(trial, base, RULES, errors, "test")
        self.assertEqual(errors, [])

        # A gain on one seed must not mask a drop larger than 2 pp on another seed.
        trial["observations"][0]["final_correct"] += 30
        trial["observations"][1]["final_correct"] -= 30
        errors = []
        check_rl_v1_quality(trial, base, RULES, errors, "test")
        self.assertTrue(errors)

        trial["observations"] = rows[:-1]
        errors = []
        check_rl_v1_quality(trial, base, RULES, errors, "test")
        self.assertTrue(errors)

    def test_new_run_rl_v1_preset_passes_settings_check(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            shutil.copytree(ROOT / "templates", root / "templates")
            shutil.copy2(ROOT / "README.md", root / "README.md")
            (root / "models").mkdir(parents=True)
            self.assertEqual(cli_main(["--root", str(root), "index"]), 0)

            recipe = "GLM/GLM-5.4/verl-fsdpturbo-sglang-base"
            self.assertEqual(cli_main(["--root", str(root), "init", recipe, "--no-patches"]), 0)
            self.assertEqual(
                cli_main(
                    [
                        "--root",
                        str(root),
                        "new-run",
                        recipe,
                        "gsm8k-bf16",
                        "--run-id",
                        "20261229-r01",
                        "--protocol",
                        "rl-v1",
                        "--profile",
                        "base",
                        "--phase",
                        "standard",
                    ]
                ),
                0,
            )
            cfg_path = root / "models" / recipe / "run-gsm8k-bf16-20261229-r01.yaml"
            readme = (cfg_path.parent / "README.md").read_text(encoding="utf-8")
            self.assertIn("[训练脚本](scripts/train.sh)", readme)
            self.assertIn(f"[验收记录]({cfg_path.name})", readme)
            cfg = yaml.safe_load(cfg_path.read_bytes())
            errors: list[str] = []
            check_rl_v1_settings(cfg, RULES, errors, "preset")
            self.assertEqual(errors, [])
            self.assertEqual(check_repo(root, strict_index=True), [])


if __name__ == "__main__":
    unittest.main()
