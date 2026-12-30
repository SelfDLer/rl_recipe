"""Render sanitized per-step measurements into a recipe README."""
from __future__ import annotations

import csv
import hashlib
from typing import TextIO
import math
import re
from statistics import mean, median

START = "<!-- AUTO-RUNS:START -->"
END = "<!-- AUTO-RUNS:END -->"
PHASES = {
    "step_s": "训练整步",
    "gen_s": "Rollout 生成",
    "reward_s": "奖励计算",
    "old_log_prob_s": "旧策略对数概率",
    "ref_s": "参考策略",
    "values_s": "价值估计",
    "adv_s": "优势估计",
    "update_critic_s": "Critic 更新",
    "update_actor_s": "Actor 更新",
    "update_weights_s": "权重同步",
    "eval_s": "独立评测",
}
HEADER = ["step", "val_acc_at_1", "exact_match", "tokens", *PHASES, "throughput_per_card", "actor_allocated_gb"]
Row = dict[str, float]


def read_rows(stream: TextIO) -> list[Row]:
    rows = []
    reader = csv.DictReader(stream, strict=True)
    fields = reader.fieldnames or []
    if "step" not in fields or len(set(fields)) != len(fields) or not all(
        re.fullmatch(r"[a-z][a-z0-9_]*", key) for key in fields
    ):
        raise ValueError("标准输入: 表头须包含 step，列名须为不重复的小写标识符")
    for raw in reader:
        try:
            if None in raw or None in raw.values() or not re.fullmatch(r"[0-9]+", raw["step"]):
                raise ValueError
            row = {key: float(val) for key, val in raw.items() if val != ""}
            if any(not math.isfinite(v) or (k in HEADER and v < 0) for k, v in row.items()):
                raise ValueError
            if max(row.get("val_acc_at_1", 0), row.get("exact_match", 0)) > 1 or row.get("step_s") == 0:
                raise ValueError
            if rows and row["step"] <= rows[-1]["step"]:
                raise ValueError
        except ValueError:
            raise ValueError(f"标准输入:{reader.line_num}: 检查列数、递增整数 step、有限数值、非负耗时和 [0,1] 精度") from None
        rows.append(row)
    return rows


def accuracy(rows: list[Row]) -> list[str]:
    metric, label = "val_acc_at_1", "Acc@1"
    if any("exact_match" in r for r in rows):
        if any(metric in r for r in rows):
            raise ValueError("一次运行只展示一种验证指标，请选择 Acc@1 或 EM")
        metric, label = "exact_match", "EM"
    points = [(int(r["step"]), r[metric] * 100) for r in rows if metric in r]
    lines = [f"#### 验证集精度（{label}）", ""]
    if not points:
        return lines + ["未记录验证集精度。"]
    first, last = points[0], points[-1]
    best = max(points, key=lambda p: p[1])
    lines.append(f"首次 {first[1]:.2f}%（step {first[0]}），最近 {last[1]:.2f}%（step {last[0]}），"
                 f"最高 {best[1]:.2f}%（step {best[0]}）。共 {len(points)} 次评测。")
    if len(points) > 1:
        labels = ", ".join(f'"{step}"' for step, _ in points)
        values = ", ".join(f"{value:.2f}" for _, value in points)
        low = max(0, math.floor(min(v for _, v in points)) - 1)
        high = min(100, math.ceil(best[1]) + 1)
        lines.extend(["", "```mermaid", "xychart-beta", f'    x-axis "Step" [{labels}]',
                      f'    y-axis "{label} (%)" {low} --> {high}', f"    line [{values}]", "```"])
    lines.extend(["", "<details><summary>逐次评测值</summary>", "", f"| Step | {label} |", "| ---: | ---: |"])
    lines.extend(f"| {step} | {value:.2f}% |" for step, value in points)
    return lines + ["", "</details>"]


def performance(rows: list[Row], total_cards: int | None) -> list[str]:
    lines = ["#### 性能拆解", ""]
    training = [r for r in rows if r["step"] > 0]
    timed = [r for r in training if "step_s" in r and "tokens" in r]
    if timed and total_cards:
        rate = sum(r["tokens"] for r in timed) / sum(r["step_s"] for r in timed) / total_cards
        lines.append(f"- 总 token 数 / 整步总时长 / 总卡数 {rate:.2f} token/s/卡（{len(timed)} 步）")
    for key, name, aggregate, unit in (
        ("throughput_per_card", "逐步吞吐算术平均", mean, "token/s/卡"),
        ("actor_allocated_gb", "Actor 峰值已分配显存", max, "GB"),
    ):
        vals = [r[key] for r in training if key in r]
        if vals:
            lines.append(f"- {name} {aggregate(vals):.2f} {unit}（{len(vals)} 步）")
    table = []
    for key, label in PHASES.items():
        samples = [r for r in (rows if key == "eval_s" else training) if key in r]
        if not samples:
            continue
        vals = sorted(r[key] for r in samples)
        share = "—"
        if key != "eval_s" and all("step_s" in r for r in samples):
            share = f"{sum(vals) / sum(r['step_s'] for r in samples):.1%}"
        p95 = vals[math.ceil(0.95 * len(vals)) - 1]
        table.append(f"| {label} | {len(vals)} | {mean(vals):.2f} | {median(vals):.2f} | {p95:.2f} | {share} |")
    if not table:
        return lines + ["", "未记录阶段耗时。"]
    return lines + ["", "| 阶段 | 样本数 | 均值 (s) | P50 (s) | P95 (s) | 占整步 |",
                    "| --- | ---: | ---: | ---: | ---: | ---: |", *table, "",
                    "各阶段仅统计有记录的步。占比按相同步的阶段总耗时除以整步总耗时计算，"
                    "并行阶段可能重叠。评测单列，训练统计排除 step 0。"]


def custom_runs(text: str) -> dict[str, dict]:
    """Read the visible run identifiers from the generated README section."""
    runs = {}
    pattern = (
        r"^### ([a-z0-9][a-z0-9._-]*) · ([0-9]{8}-r[0-9]{2,})\n\n"
        r"`custom` · `(base|mxfp8-ffn|mxfp8-linear)` / `(exploratory|precheck|standard)`"
        r"(?: · ([1-9][0-9]*) 卡)? · \[训练脚本\]\(scripts/train\.sh\)$"
    )
    for experiment, run_id, profile, phase, cards in re.findall(pattern, text, re.M):
        stem = f"run-{experiment}-{run_id}"
        if stem in runs:
            raise ValueError(f"重复实验记录 {stem}")
        runs[stem] = dict(experiment_name=experiment, run_id=run_id, protocol="custom",
                          profile=profile, phase=phase, cards=int(cards) if cards else None)
    return runs


def saved_reports(text: str) -> dict[str, tuple[str, str]]:
    """Only keep the rendered Markdown. Never reconstruct or store per-step inputs."""
    matches = re.findall(
        r"^<!-- REPORT (run-[a-z0-9._-]+) ([a-f0-9]{64}) -->\n(.*?)\n<!-- /REPORT -->$",
        text, re.M | re.S,
    )
    saved = {name: (digest, body) for name, digest, body in matches}
    if len(saved) != text.count("<!-- REPORT ") or len(saved) != text.count("<!-- /REPORT -->"):
        raise ValueError("报告标记损坏或重复")
    return saved


def render_run(stem: str, cfg: dict, saved: tuple[str, str] | None, rows: list[Row] | None) -> str:
    if not isinstance(cfg.get("hardware") or {}, dict):
        raise ValueError(f"{stem}: hardware 必须是映射")
    hardware = cfg.get("hardware") or {}
    nodes, cards = hardware.get("nodes"), hardware.get("cards_per_node")
    total_cards = nodes * cards if all(type(n) is int and n > 0 for n in (nodes, cards)) else None
    fields = ("experiment_name", "run_id", "protocol", "profile", "phase")
    inline = cfg.get("protocol") == "custom" and "verdict" not in cfg
    if not inline:
        fields += ("verdict",)
    if not all(re.fullmatch(r"[a-z0-9._-]+", str(cfg.get(k, ""))) for k in fields):
        raise ValueError(f"{stem}: 请检查实验标识、协议、档位、阶段与判定")
    label = f"`{cfg['protocol']}` · `{cfg['profile']}` / `{cfg['phase']}`"
    if inline:
        if cfg.get("cards"):
            label += f" · {cfg['cards']} 卡"
            total_cards = cfg["cards"]
    else:
        label += f" · `{cfg['verdict']}` · [验收记录]({stem}.yaml)"
    lines = [f"### {cfg['experiment_name']} · {cfg['run_id']}", "",
             label + " · [训练脚本](scripts/train.sh)", ""]
    if rows is None and saved is None:
        return "\n".join(lines + ["尚未导入实测报告。"])
    if rows is not None:
        body = "\n".join(accuracy(rows) + [""] + performance(rows, total_cards))
    else:
        body = saved[1]
    # The card count affects the aggregate throughput. Detect stale summaries.
    key = (stem, total_cards, body) if inline else (stem, nodes, cards, body)
    digest = hashlib.sha256(repr(key).encode()).hexdigest()
    if rows is None and digest != saved[0]:
        raise ValueError(f"{stem}: 报告或卡数已改动，请重新运行 report")
    return "\n".join(lines + [f"<!-- REPORT {stem} {digest} -->", body, "<!-- /REPORT -->"])
