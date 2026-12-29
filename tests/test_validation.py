"""Validate rl-v1 metadata and reported outcomes without running a model."""

import math
import unittest
from pathlib import Path
from statistics import median

import yaml


ROOT = Path(__file__).resolve().parents[1]
RULES = yaml.safe_load((ROOT / "templates/validation.yaml").read_bytes())


def check_settings(case, cfg):
    task, grpo, rollout = (RULES[key] for key in ("workload", "grpo", "rollout"))
    case.assertEqual(cfg["protocol"], RULES["protocol"])
    case.assertIn(cfg["profile"], RULES["profiles"])
    phase = RULES["phases"][cfg["phase"]]
    case.assertEqual(cfg["deviations"], [])
    case.assertEqual(cfg["hardware"]["schedule"], grpo["schedule"])
    train, sampler, evaluation = (cfg[key] for key in ("training", "rollout", "evaluation"))
    for key in ("algorithm", "prompts_per_step", "learning_rate", "weight_sync_interval_steps"):
        case.assertEqual(train[key], grpo[key], key)
    for key in ("seeds", "steps"):
        case.assertEqual(train[key], phase[key], key)
    case.assertEqual(train["dtype"], RULES["precision"]["weights"])
    case.assertEqual(train["reward_version"], task["scorer"])
    case.assertEqual(evaluation["scorer_version"], task["scorer"])
    for section in (train, evaluation):
        case.assertEqual(section["dataset_revision"], task["revision"])
    for key in ("dtype", "kv_cache_dtype", "temperature", "top_p", "top_k"):
        case.assertEqual(sampler[key], rollout[key], key)
    for key in ("max_prompt_tokens", "max_new_tokens"):
        case.assertEqual(sampler[key], task[key], key)
    case.assertEqual(sampler["samples_per_prompt"], grpo["samples_per_prompt"])
    if cfg["phase"] == "standard":
        case.assertEqual(evaluation["sample_count"], phase["eval_size"])
        case.assertEqual(evaluation["decoding"], phase["eval_decoding"])
        case.assertEqual(evaluation["primary_metric"], phase["metric"])
        case.assertEqual(evaluation["checkpoint_steps"], phase["evaluate_at"])
        window = [cfg["measurement"][k] for k in ("first_step", "last_step")]
        case.assertEqual(window, phase["timing_steps_inclusive"])


def check_coverage(case, cfg):
    precision = cfg["precision"]
    mx = RULES["precision"]["mxfp8"]
    for key in ("element", "scale", "block_size", "block_axis", "accumulate", "output"):
        case.assertEqual(precision[key], mx[key], key)
    for key in ("target_modules", "scale_and_rounding", "kernel_evidence", "kept_high_precision"):
        case.assertTrue(precision[key], key)
    targets = set(RULES["profiles"][cfg["profile"]]["mxfp8_targets"])
    excluded = precision["not_applicable"]
    case.assertTrue(set(excluded) <= targets and all(excluded.values()))
    targets -= set(excluded)
    case.assertTrue(targets & {"dense_ffn", "shared_experts", "routed_experts"})
    if cfg["profile"] == "mxfp8-linear":
        case.assertTrue(targets & {"attention_qkv", "attention_out"})
    expected = {(m, d) for m in targets for d in mx["gemms"]}
    for row in precision["coverage"]:
        key = (row["module"], row["direction"])
        case.assertIn(key, expected)
        expected.remove(key)
        case.assertIs(type(row["expected"]), int)
        case.assertGreater(row["expected"], 0)
        case.assertIs(type(row["actual"]), int)
        case.assertEqual(row["actual"], row["expected"])
        case.assertEqual(row["fallback"], RULES["acceptance"]["mxfp8_fallback_count_max"])
    case.assertFalse(expected, f"Missing coverage: {expected}")


def check_quality(case, cfg, baseline):
    standard = RULES["phases"]["standard"]
    limits = RULES["acceptance"]
    total = standard["eval_size"]
    deltas, ratios = [], []
    for record in (cfg, baseline):
        if record is None:
            continue
        case.assertCountEqual([row["seed"] for row in record["observations"]], standard["seeds"])
        for row in record["observations"]:
            for key in ("initial_correct", "final_correct"):
                case.assertIs(type(row[key]), int)
                case.assertTrue(0 <= row[key] <= total)
            for key in ("response_tokens", "card_seconds"):
                case.assertIn(type(row[key]), (int, float))
                case.assertTrue(math.isfinite(row[key]) and row[key] > 0)

    def throughput(row):
        return row["response_tokens"] / row["card_seconds"]

    for row in cfg["observations"]:
        reference = row["initial_correct"]
        if baseline is not None:
            pair = next(x for x in baseline["observations"] if x["seed"] == row["seed"])
            reference = pair["final_correct"]
            ratios.append(throughput(row) / throughput(pair))
        deltas.append(100 * (row["final_correct"] - reference) / total)
    case.assertGreaterEqual(sum(deltas) / len(deltas), limits["min_mean_delta_pp"])
    case.assertGreaterEqual(min(deltas), limits["min_per_seed_delta_pp"])
    if ratios:
        case.assertGreaterEqual(median(ratios), limits["min_median_paired_throughput_ratio"])


class ValidationTest(unittest.TestCase):
    def test_demo_presets(self):
        for tag, profile in (("base", "base"), ("lowp", "mxfp8-ffn")):
            folder = ROOT / f"templates/Demo/Demo-1.0/verl-veomni-vllm-{tag}"
            cfg = yaml.safe_load((folder / "results/_template/config.yaml").read_bytes())
            self.assertEqual(cfg["profile"], profile)
            self.assertEqual(cfg["phase"], "precheck")
            self.assertEqual(cfg["verdict"], "unverified")
            check_settings(self, cfg)

    def test_coverage_rejects_missing_backward_and_fallback(self):
        fmt = RULES["precision"]["mxfp8"]
        evidence = {k: v for k, v in fmt.items() if k != "gemms"}
        evidence.update(
            target_modules=["ffn"], scale_and_rounding="test", kernel_evidence="trace",
            kept_high_precision=["router"],
            not_applicable={"shared_experts": "dense", "routed_experts": "dense"},
            coverage=[dict(module="dense_ffn", direction=d, expected=1, actual=1, fallback=0)
                      for d in ("fprop", "dgrad", "wgrad")],
        )
        cfg = {"profile": "mxfp8-ffn", "precision": evidence}
        check_coverage(self, cfg)
        evidence["coverage"][-1]["fallback"] = 1
        with self.assertRaises(AssertionError):
            check_coverage(self, cfg)
        evidence["coverage"].pop()
        with self.assertRaises(AssertionError):
            check_coverage(self, cfg)

    def test_quality_pairs_by_seed_and_checks_worst_case(self):
        rows = [dict(seed=seed, initial_correct=500 + i * 100, final_correct=500 + i * 100,
                     response_tokens=1000, card_seconds=10)
                for i, seed in enumerate(RULES["phases"]["standard"]["seeds"])]
        base = {"observations": rows}
        trial = {"observations": [row.copy() for row in reversed(rows)]}
        check_quality(self, trial, base)
        # A gain on another seed must not mask a drop of more than two points.
        trial["observations"][0]["final_correct"] += 30
        trial["observations"][1]["final_correct"] -= 30
        with self.assertRaises(AssertionError):
            check_quality(self, trial, base)
        trial["observations"] = rows[:-1]
        with self.assertRaises(AssertionError):
            check_quality(self, trial, base)

    def test_passed_model_runs(self):
        models = ROOT / "models"
        records = {}
        for file in models.glob("*/*/*/results/*/*/config.yaml"):
            run = file.parent
            recipe = run.parents[2].relative_to(models).as_posix()
            cfg = yaml.safe_load(file.read_bytes())
            with self.subTest(path=str(file)):
                self.assertTrue((run / "README.md").is_file())
                self.assertEqual(cfg["recipe"], recipe)
                self.assertEqual(cfg["experiment_name"], run.parent.name)
                self.assertEqual(cfg["run_id"], run.name)
                self.assertIn(cfg["verdict"], {"pass", "fail", "unverified"})
                if cfg["verdict"] == "pass":
                    records[recipe, run.parent.name, run.name] = cfg
        for key, cfg in records.items():
            with self.subTest(run=key):
                self.assertIn(cfg["phase"], RULES["phases"])
                check_settings(self, cfg)
                for field in ("protocol_commit", "recipe_commit"):
                    self.assertRegex(cfg[field], "^[0-9a-f]{40}$")
                for field in ("weights_revision", "tokenizer_revision", "chat_template_revision",
                              "image_digest", "effective_config_evidence"):
                    self.assertTrue(cfg[field], field)
                for field in ("accelerator", "nodes", "cards_per_node", "placement"):
                    self.assertTrue(cfg["hardware"][field], field)
                for role in ("training", "rollout"):
                    self.assertTrue(cfg[role]["parallelism"])
                for field in ("micro_batch_per_device", "gradient_accumulation"):
                    self.assertGreater(cfg["training"][field], 0)
                self.assertIsNotNone(cfg["training"]["activation_recompute"])
                self.assertGreater(cfg["rollout"]["concurrency"], 0)
                self.assertTrue(cfg["commands"]["launch"])
                if cfg["phase"] == "standard":
                    self.assertTrue(cfg["commands"]["evaluate"])
                    for field in ("counted_tokens", "timing_scope", "memory_source"):
                        self.assertTrue(cfg["measurement"][field], field)
                checks = cfg["checks"]
                for field in ("valid_update", "resampled_after_sync"):
                    self.assertIs(checks[field], True)
                for field in ("nonfinite_count", "sync_mismatch_count", "skipped_optimizer_steps", "empty_responses"):
                    self.assertEqual(checks[field], RULES["acceptance"][field + "_max"])
                base = None
                if cfg["profile"] == "base":
                    self.assertFalse(cfg["precision"]["target_modules"])
                else:
                    check_coverage(self, cfg)
                    ref = cfg["baseline"]
                    base_key = (ref["recipe"], ref["experiment_name"], ref["run_id"])
                    self.assertIn(base_key, records, "Missing passing BF16 run")
                    base = records[base_key]
                    self.assertEqual(base["profile"], "base")
                    self.assertEqual(base["phase"], "standard")
                    self.assertEqual(ref["recipe_commit"], base["recipe_commit"])
                    self.assertEqual(key[0].split("/")[:2], base["recipe"].split("/")[:2])
                    for field in ("protocol_commit", "hardware", "runtime", "weights_revision", "tokenizer_revision",
                                  "chat_template_revision", "thinking_mode", "rollout"):
                        self.assertEqual(cfg[field], base[field], field)
                    for field in ("parallelism", "micro_batch_per_device", "gradient_accumulation", "activation_recompute"):
                        self.assertEqual(cfg["training"][field], base["training"][field], field)
                    if cfg["profile"] == "mxfp8-linear":
                        self.assertTrue(cfg["ffn_report"])
                if cfg["phase"] == "standard":
                    check_quality(self, cfg, base)
