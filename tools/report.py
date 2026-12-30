"""Render sanitized per-step measurements into a recipe README with lightweight SVG charts."""
from __future__ import annotations

import csv
import hashlib
import html
import math
import re
from pathlib import Path
from statistics import mean, median
from typing import TextIO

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
REWARD_COLUMNS = ("train_reward", "val_reward")
ACC_COLUMNS = ("val_acc_at_1", "exact_match")
NON_NEGATIVE_COLUMNS = {
    "step",
    *ACC_COLUMNS,
    "tokens",
    *PHASES,
    "throughput_per_card",
    "actor_allocated_gb",
}
HEADER = ["step", *REWARD_COLUMNS, *ACC_COLUMNS, "tokens", *PHASES, "throughput_per_card", "actor_allocated_gb"]
SVG_REF_RE = re.compile(r"!\[[^\]]*\]\((assets/run-[a-z0-9._-]+\.svg)\)")
Row = dict[str, float]


def read_rows(stream: TextIO) -> list[Row]:
    rows: list[Row] = []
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
            if any(not math.isfinite(v) or (k in NON_NEGATIVE_COLUMNS and v < 0) for k, v in row.items()):
                raise ValueError
            if max(row.get("val_acc_at_1", 0.0), row.get("exact_match", 0.0)) > 1.0 or row.get("step_s") == 0:
                raise ValueError
            if rows and row["step"] <= rows[-1]["step"]:
                raise ValueError
        except ValueError:
            raise ValueError(
                f"标准输入:{reader.line_num}: 检查列数、递增整数 step、有限数值、非负耗时和 [0,1] 精度"
            ) from None
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Zero-dependency lightweight SVG chart generator
# ---------------------------------------------------------------------------


def _nice_step(span: float, target_intervals: int) -> float:
    if span <= 0 or target_intervals <= 0:
        return 1.0
    rough = span / target_intervals
    exp = math.floor(math.log10(rough))
    mag = 10.0 ** exp
    norm = rough / mag
    if norm <= 1.0:
        nice = 1.0
    elif norm <= 2.0:
        nice = 2.0
    elif norm <= 2.5:
        nice = 2.5
    elif norm <= 5.0:
        nice = 5.0
    else:
        nice = 10.0
    return nice * mag


def _compute_y_ticks(
    values: list[float], *, is_percent: bool
) -> tuple[float, float, list[float], str]:
    vmin, vmax = min(values), max(values)
    if vmax == vmin:
        pad = 2.0 if is_percent else max(abs(vmin) * 0.1, 0.5)
        lo_raw, hi_raw = vmin - pad, vmax + pad
    else:
        pad = (vmax - vmin) * 0.10
        lo_raw, hi_raw = vmin - pad, vmax + pad
    if is_percent:
        lo_raw = max(0.0, lo_raw)
        hi_raw = min(100.0, hi_raw)
        if hi_raw <= lo_raw:
            lo_raw = max(0.0, vmin - 1.0)
            hi_raw = min(100.0, vmax + 1.0)

    step = _nice_step(hi_raw - lo_raw, 4)
    lo = math.floor(lo_raw / step) * step
    hi = math.ceil(hi_raw / step) * step
    if is_percent:
        lo = max(0.0, lo)
        hi = min(100.0, hi)
        if hi <= lo:
            lo, hi = 0.0, 100.0
            step = 20.0

    ticks: list[float] = []
    cur = lo
    guard = 0
    while cur <= hi + step * 1e-6 and guard < 20:
        ticks.append(0.0 if abs(cur) < 1e-12 else round(cur, 10))
        cur += step
        guard += 1
    if not ticks or ticks[-1] < hi - step * 1e-6:
        ticks.append(0.0 if abs(hi) < 1e-12 else round(hi, 10))
    lo, hi = ticks[0], ticks[-1]

    if step >= 1.0 and all(abs(t - round(t)) < 1e-6 for t in ticks):
        fmt = "{:.0f}"
    elif step >= 0.1:
        fmt = "{:.1f}"
    elif step >= 0.01:
        fmt = "{:.2f}"
    else:
        fmt = "{:.3f}"
    return lo, hi, ticks, fmt


def _compute_x_ticks(steps: list[int], plot_w: float) -> list[int]:
    x_min, x_max = steps[0], steps[-1]
    span = x_max - x_min
    if span <= 0:
        return [x_min]
    raw_step = max(1, int(round(_nice_step(float(span), 6))))
    first_multiple = ((x_min + raw_step - 1) // raw_step) * raw_step
    interior = list(range(first_multiple, x_max + 1, raw_step))
    min_px_gap = 42.0

    def to_px(s: int) -> float:
        return (s - x_min) / span * plot_w

    selected: list[int] = [x_min]
    for tick in interior:
        if tick == x_min or tick == x_max:
            continue
        if to_px(tick) - to_px(selected[-1]) >= min_px_gap and to_px(x_max) - to_px(tick) >= min_px_gap:
            selected.append(tick)
    if x_max != selected[-1]:
        selected.append(x_max)
    return selected


def _moving_average(points: list[tuple[int, float]], window: int) -> list[tuple[int, float]]:
    smoothed: list[tuple[int, float]] = []
    running = 0.0
    vals = [v for _, v in points]
    for idx, (step, val) in enumerate(points):
        running += val
        if idx >= window:
            running -= vals[idx - window]
        denom = min(idx + 1, window)
        smoothed.append((step, running / denom))
    return smoothed


def render_line_svg(
    points: list[tuple[int, float]],
    *,
    title: str,
    run_label: str,
    y_label: str,
    color: str,
    is_percent: bool = False,
    dense_smoothing: bool = False,
) -> str:
    """Render a self-contained, zero-dependency SVG line chart readable in both Light & Dark themes."""
    width, height = 760, 320
    pad_left, pad_right, pad_top, pad_bottom = 72, 28, 54, 48
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    steps = [s for s, _ in points]
    vals = [v for _, v in points]
    x_min, x_max = steps[0], steps[-1]
    x_span = max(1, x_max - x_min)
    y_lo, y_hi, y_ticks, y_fmt = _compute_y_ticks(vals, is_percent=is_percent)
    y_span = max(1e-9, y_hi - y_lo)

    def map_x(step: int) -> float:
        return pad_left + ((step - x_min) / x_span) * plot_w

    def map_y(val: float) -> float:
        clamped = min(max(val, y_lo), y_hi)
        return pad_top + plot_h - ((clamped - y_lo) / y_span) * plot_h

    def fmt_val(val: float) -> str:
        return f"{val:.2f}%" if is_percent else f"{val:.4f}"

    best_step, best_val = max(points, key=lambda p: p[1])
    last_step, last_val = points[-1]
    subtitle = f"{run_label}  |  Best: {fmt_val(best_val)} (@{best_step})  ·  Latest: {fmt_val(last_val)} (@{last_step})"

    use_ma = dense_smoothing and len(points) >= 12
    ma_window = max(3, min(15, round(len(points) / 10))) if use_ma else 0
    ma_points = _moving_average(points, ma_window) if use_ma else []

    esc_title = html.escape(title)
    esc_y_label = html.escape(y_label)
    esc_subtitle = html.escape(subtitle)
    font = "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{esc_title}">',
        f"  <title>{esc_title}</title>",
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="8" fill="#ffffff" stroke="#d0d7de"/>',
        f'  <text x="{pad_left}" y="26" font-family="{font}" font-size="14" font-weight="600" fill="#1f2328">{esc_title}</text>',
        f'  <text x="{pad_left}" y="43" font-family="{font}" font-size="11" fill="#59636e">{esc_subtitle}</text>',
    ]

    # Top-right compact legend when drawing raw + moving average.
    if use_ma:
        lx = width - pad_right - 148
        out.extend(
            [
                f'  <line x1="{lx}" y1="24" x2="{lx + 18}" y2="24" stroke="{color}" stroke-width="1.5" stroke-opacity="0.38"/>',
                f'  <text x="{lx + 23}" y="28" font-family="{font}" font-size="11" fill="#59636e">Raw</text>',
                f'  <line x1="{lx + 62}" y1="24" x2="{lx + 80}" y2="24" stroke="{color}" stroke-width="2.4"/>',
                f'  <text x="{lx + 85}" y="28" font-family="{font}" font-size="11" fill="#1f2328">MA-{ma_window}</text>',
            ]
        )

    # Horizontal gridlines and Y ticks.
    for yt in y_ticks:
        py = map_y(yt)
        is_zero = not is_percent and abs(yt) < 1e-9 and y_lo < 0.0 < y_hi
        stroke_col = "#94a3b8" if is_zero else "#e5e7eb"
        dash = ' stroke-dasharray="4 3"' if is_zero else ""
        out.append(
            f'  <line x1="{pad_left}" y1="{py:.1f}" x2="{width - pad_right}" y2="{py:.1f}" '
            f'stroke="{stroke_col}" stroke-width="1"{dash}/>'
        )
        tick_text = f"{y_fmt.format(yt)}%" if is_percent else y_fmt.format(yt)
        out.append(
            f'  <text x="{pad_left - 8}" y="{py + 3.5:.1f}" text-anchor="end" '
            f'font-family="{font}" font-size="11" fill="#59636e">{html.escape(tick_text)}</text>'
        )

    # Vertical gridlines and X ticks.
    x_ticks = _compute_x_ticks(steps, float(plot_w))
    for xt in x_ticks:
        px = map_x(xt)
        out.append(
            f'  <line x1="{px:.1f}" y1="{pad_top}" x2="{px:.1f}" y2="{pad_top + plot_h}" '
            f'stroke="#f1f5f9" stroke-width="1"/>'
        )
        out.append(
            f'  <line x1="{px:.1f}" y1="{pad_top + plot_h}" x2="{px:.1f}" y2="{pad_top + plot_h + 4}" '
            f'stroke="#94a3b8" stroke-width="1"/>'
        )
        out.append(
            f'  <text x="{px:.1f}" y="{pad_top + plot_h + 18}" text-anchor="middle" '
            f'font-family="{font}" font-size="11" fill="#59636e">{xt}</text>'
        )

    # Axes border lines and labels.
    out.extend(
        [
            f'  <line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + plot_h}" stroke="#94a3b8" stroke-width="1"/>',
            f'  <line x1="{pad_left}" y1="{pad_top + plot_h}" x2="{width - pad_right}" y2="{pad_top + plot_h}" stroke="#94a3b8" stroke-width="1"/>',
            f'  <text x="{pad_left + plot_w / 2:.1f}" y="{height - 10}" text-anchor="middle" '
            f'font-family="{font}" font-size="11" fill="#59636e">Step</text>',
            f'  <text x="18" y="{pad_top + plot_h / 2:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 18 {pad_top + plot_h / 2:.1f})" '
            f'font-family="{font}" font-size="11" fill="#59636e">{esc_y_label}</text>',
        ]
    )

    # Data series.
    raw_coords = " ".join(f"{map_x(s):.1f},{map_y(v):.1f}" for s, v in points)
    if use_ma:
        ma_coords = " ".join(f"{map_x(s):.1f},{map_y(v):.1f}" for s, v in ma_points)
        out.append(
            f'  <polyline fill="none" stroke="{color}" stroke-width="1.3" stroke-opacity="0.35" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{raw_coords}"/>'
        )
        out.append(
            f'  <polyline fill="none" stroke="{color}" stroke-width="2.4" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{ma_coords}"/>'
        )
        # Highlight best and latest raw points with tooltips.
        highlights = [(best_step, best_val, "#d97706", "Best")]
        if last_step != best_step:
            highlights.append((last_step, last_val, color, "Latest"))
        for hs, hv, hcol, htag in highlights:
            cx, cy = map_x(hs), map_y(hv)
            tip = html.escape(f"{htag} · Step {hs}: {fmt_val(hv)}")
            out.append(
                f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{hcol}" stroke="#ffffff" stroke-width="1.5">'
                f"<title>{tip}</title></circle>"
            )
    else:
        baseline_y = pad_top + plot_h
        area_coords = f"{map_x(steps[0]):.1f},{baseline_y:.1f} {raw_coords} {map_x(steps[-1]):.1f},{baseline_y:.1f}"
        out.append(f'  <polygon fill="{color}" fill-opacity="0.08" points="{area_coords}"/>')
        out.append(
            f'  <polyline fill="none" stroke="{color}" stroke-width="2.4" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{raw_coords}"/>'
        )
        if len(points) <= 40:
            for s, v in points:
                cx, cy = map_x(s), map_y(v)
                is_best = s == best_step and v == best_val
                dot_col = "#d97706" if is_best else color
                r = "4.5" if is_best else "3.6"
                tip = html.escape(f"Step {s}: {fmt_val(v)}")
                out.append(
                    f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{dot_col}" stroke="#ffffff" stroke-width="1.4">'
                    f"<title>{tip}</title></circle>"
                )
        # Compact value labels when sparse enough to avoid clutter.
        if len(points) <= 14:
            last_label_x = -1e9
            for idx, (s, v) in enumerate(points):
                cx, cy = map_x(s), map_y(v)
                must_show = idx == 0 or idx == len(points) - 1 or (s == best_step and v == best_val)
                if not must_show and cx - last_label_x < 46.0:
                    continue
                if must_show and idx == len(points) - 1 and cx - last_label_x < 36.0 and len(points) > 2:
                    continue
                ly = cy - 9.0 if cy > pad_top + 18.0 else cy + 16.0
                if idx == 0:
                    anchor, lx = "start", cx + 4.0
                elif idx == len(points) - 1:
                    anchor, lx = "end", cx - 4.0
                else:
                    anchor, lx = "middle", cx
                lbl = f"{v:.1f}%" if is_percent else f"{v:.3f}"
                out.append(
                    f'  <text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
                    f'font-family="{font}" font-size="10" fill="#334155">{html.escape(lbl)}</text>'
                )
                last_label_x = cx

    out.append("</svg>")
    return "\n".join(out) + "\n"


def _sample_points_for_table(points: list[tuple[int, float]], max_rows: int = 25) -> tuple[list[tuple[int, float]], bool]:
    if len(points) <= max_rows:
        return points, False
    best_idx = max(range(len(points)), key=lambda i: points[i][1])
    worst_idx = min(range(len(points)), key=lambda i: points[i][1])
    indices = {0, len(points) - 1, best_idx, worst_idx}
    stride = (len(points) - 1) / (max_rows - 1)
    for k in range(max_rows):
        indices.add(int(round(k * stride)))
    return [points[i] for i in sorted(indices)], True


def render_reward_and_eval_sections(
    rows: list[Row],
    *,
    stem: str,
    experiment: str,
    run_id: str,
) -> tuple[list[str], dict[str, str]]:
    """Render both raw training reward and evaluation reward/accuracy sections + SVG assets."""
    svgs: dict[str, str] = {}
    lines: list[str] = []

    # 1. Raw training reward (`train_reward`).
    train_pts = [(int(r["step"]), r["train_reward"]) for r in rows if "train_reward" in r]
    lines.extend(["#### 原始 Reward（训练）", ""])
    if not train_pts:
        lines.append("未记录训练原始 Reward。")
    else:
        first, last = train_pts[0], train_pts[-1]
        best = max(train_pts, key=lambda p: p[1])
        summary = (
            f"首次 {first[1]:.4f}（step {first[0]}），最近 {last[1]:.4f}（step {last[0]}），"
            f"最高 {best[1]:.4f}（step {best[0]}）"
        )
        if len(train_pts) >= 10:
            tail_mean = mean(v for _, v in train_pts[-10:])
            summary += f"，末 10 步均值 {tail_mean:.4f}"
        lines.append(f"{summary}。共 {len(train_pts)} 步。")
        if len(train_pts) >= 2:
            rel_svg = f"assets/{stem}-train-reward.svg"
            svgs[rel_svg] = render_line_svg(
                train_pts,
                title="Train Reward (Raw)",
                run_label=f"{experiment} / {run_id}",
                y_label="Reward",
                color="#0d9488",
                is_percent=False,
                dense_smoothing=True,
            )
            lines.extend(["", f"![{experiment} {run_id} 原始 Reward 曲线]({rel_svg})"])
        table_pts, sampled = _sample_points_for_table(train_pts, max_rows=25)
        detail_title = (
            f"抽样步原始 Reward（展示 {len(table_pts)} / {len(train_pts)} 步）" if sampled else "逐步原始 Reward"
        )
        lines.extend(["", f"<details><summary>{detail_title}</summary>", "", "| Step | 原始 Reward |", "| ---: | ---: |"])
        lines.extend(f"| {step} | {val:.4f} |" for step, val in table_pts)
        lines.extend(["", "</details>"])

    # 2. Evaluation reward (`val_reward`) and/or evaluation accuracy (`val_acc_at_1` / `exact_match`).
    if any("exact_match" in r for r in rows) and any("val_acc_at_1" in r for r in rows):
        raise ValueError("一次运行只展示一种验证准确率指标，请选择 Acc@1 或 EM")

    val_reward_pts = [(int(r["step"]), r["val_reward"]) for r in rows if "val_reward" in r]
    acc_metric, acc_label = "val_acc_at_1", "Acc@1"
    if any("exact_match" in r for r in rows):
        acc_metric, acc_label = "exact_match", "EM"
    acc_pts = [(int(r["step"]), r[acc_metric] * 100.0) for r in rows if acc_metric in r]

    if not val_reward_pts and not acc_pts:
        lines.extend(["", "#### 评测 Reward / 精度", "", "未记录评测 Reward 或验证集精度。"])
    else:
        if val_reward_pts:
            first, last = val_reward_pts[0], val_reward_pts[-1]
            best = max(val_reward_pts, key=lambda p: p[1])
            lines.extend(
                [
                    "",
                    "#### 评测 Reward",
                    "",
                    f"首次 {first[1]:.4f}（step {first[0]}），最近 {last[1]:.4f}（step {last[0]}），"
                    f"最高 {best[1]:.4f}（step {best[0]}）。共 {len(val_reward_pts)} 次评测。",
                ]
            )
            if len(val_reward_pts) >= 2:
                rel_svg = f"assets/{stem}-eval-reward.svg"
                svgs[rel_svg] = render_line_svg(
                    val_reward_pts,
                    title="Eval Reward",
                    run_label=f"{experiment} / {run_id}",
                    y_label="Eval Reward",
                    color="#2563eb",
                    is_percent=False,
                    dense_smoothing=False,
                )
                lines.extend(["", f"![{experiment} {run_id} 评测 Reward 曲线]({rel_svg})"])
            table_pts, sampled = _sample_points_for_table(val_reward_pts, max_rows=50)
            detail_title = (
                f"抽样评测 Reward（展示 {len(table_pts)} / {len(val_reward_pts)} 次）" if sampled else "逐次评测 Reward"
            )
            lines.extend(["", f"<details><summary>{detail_title}</summary>", "", "| Step | 评测 Reward |", "| ---: | ---: |"])
            lines.extend(f"| {step} | {val:.4f} |" for step, val in table_pts)
            lines.extend(["", "</details>"])

        if acc_pts:
            first, last = acc_pts[0], acc_pts[-1]
            best = max(acc_pts, key=lambda p: p[1])
            lines.extend(
                [
                    "",
                    f"#### 评测精度（{acc_label}）",
                    "",
                    f"首次 {first[1]:.2f}%（step {first[0]}），最近 {last[1]:.2f}%（step {last[0]}），"
                    f"最高 {best[1]:.2f}%（step {best[0]}）。共 {len(acc_pts)} 次评测。",
                ]
            )
            if len(acc_pts) >= 2:
                rel_svg = f"assets/{stem}-eval-acc.svg"
                acc_color = "#4f46e5" if val_reward_pts else "#2563eb"
                svgs[rel_svg] = render_line_svg(
                    acc_pts,
                    title=f"Eval {acc_label} (%)",
                    run_label=f"{experiment} / {run_id}",
                    y_label=f"{acc_label} (%)",
                    color=acc_color,
                    is_percent=True,
                    dense_smoothing=False,
                )
                lines.extend(["", f"![{experiment} {run_id} 评测 {acc_label} 曲线]({rel_svg})"])
            table_pts, sampled = _sample_points_for_table(acc_pts, max_rows=50)
            detail_title = (
                f"抽样评测值（展示 {len(table_pts)} / {len(acc_pts)} 次）" if sampled else "逐次评测值"
            )
            lines.extend(["", f"<details><summary>{detail_title}</summary>", "", f"| Step | {acc_label} |", "| ---: | ---: |"])
            lines.extend(f"| {step} | {val:.2f}% |" for step, val in table_pts)
            lines.extend(["", "</details>"])

    return lines, svgs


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
    return lines + [
        "",
        "| 阶段 | 样本数 | 均值 (s) | P50 (s) | P95 (s) | 占整步 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *table,
        "",
        "各阶段仅统计有记录的步。占比按相同步的阶段总耗时除以整步总耗时计算，"
        "并行阶段可能重叠。评测单列，训练统计排除 step 0。",
    ]


def extract_svg_refs(text: str) -> list[str]:
    return sorted(set(SVG_REF_RE.findall(text)))


def custom_runs(text: str) -> dict[str, dict]:
    """Read the visible run identifiers from the generated README section."""
    runs: dict[str, dict] = {}
    pattern = (
        r"^### ([a-z0-9][a-z0-9._-]*) · ([0-9]{8}-r[0-9]{2,})\n\n"
        r"`custom` · `(base|mxfp8-ffn|mxfp8-linear)` / `(exploratory|precheck|standard)`"
        r"(?: · ([1-9][0-9]*) 卡)? · \[训练脚本\]\(scripts/train\.sh\)$"
    )
    for experiment, run_id, profile, phase, cards in re.findall(pattern, text, re.M):
        stem = f"run-{experiment}-{run_id}"
        if stem in runs:
            raise ValueError(f"重复实验记录 {stem}")
        runs[stem] = dict(
            experiment_name=experiment,
            run_id=run_id,
            protocol="custom",
            profile=profile,
            phase=phase,
            cards=int(cards) if cards else None,
        )
    return runs


def saved_reports(text: str) -> dict[str, tuple[str, str]]:
    """Only keep the rendered Markdown. Never reconstruct or store per-step inputs."""
    matches = re.findall(
        r"^<!-- REPORT (run-[a-z0-9._-]+) ([a-f0-9]{64}) -->\n(.*?)\n<!-- /REPORT -->$",
        text,
        re.M | re.S,
    )
    saved = {name: (digest, body) for name, digest, body in matches}
    if len(saved) != text.count("<!-- REPORT ") or len(saved) != text.count("<!-- /REPORT -->"):
        raise ValueError("报告标记损坏或重复")
    return saved


def _svg_digest_items(svgs: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (rel, hashlib.sha256(content.replace("\r\n", "\n").encode("utf-8")).hexdigest())
        for rel, content in sorted(svgs.items())
    )


def render_run(
    stem: str,
    cfg: dict,
    saved: tuple[str, str] | None,
    rows: list[Row] | None,
    *,
    folder: Path | None = None,
) -> tuple[str, dict[str, str] | None]:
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
    lines = [
        f"### {cfg['experiment_name']} · {cfg['run_id']}",
        "",
        label + " · [训练脚本](scripts/train.sh)",
        "",
    ]
    if rows is None and saved is None:
        return "\n".join(lines + ["尚未导入实测报告。"]), None

    generated_svgs: dict[str, str] | None = None
    svg_hashes: tuple[tuple[str, str], ...] = ()
    if rows is not None:
        metric_lines, generated_svgs = render_reward_and_eval_sections(
            rows,
            stem=stem,
            experiment=cfg["experiment_name"],
            run_id=cfg["run_id"],
        )
        body = "\n".join(metric_lines + [""] + performance(rows, total_cards))
        svg_hashes = _svg_digest_items(generated_svgs)
    else:
        assert saved is not None
        body = saved[1]
        refs = extract_svg_refs(body)
        if refs:
            if folder is None:
                raise ValueError(f"{stem}: 缺少方案目录上下文，无法校验图表文件")
            on_disk: dict[str, str] = {}
            for rel in refs:
                asset_path = folder / rel
                if not asset_path.is_file():
                    raise ValueError(f"{stem}: 缺少图表文件 {rel}，请重新运行 report")
                on_disk[rel] = asset_path.read_text(encoding="utf-8")
            svg_hashes = _svg_digest_items(on_disk)

    # The card count and SVG chart contents affect the rendered summary. Detect tampering or drift.
    base_key: tuple = (stem, total_cards, body) if inline else (stem, nodes, cards, body)
    key = (*base_key, svg_hashes) if svg_hashes else base_key
    digest = hashlib.sha256(repr(key).encode()).hexdigest()
    if rows is None and digest != saved[0]:
        raise ValueError(f"{stem}: 报告、图表或卡数已改动，请重新运行 report")
    rendered = "\n".join(lines + [f"<!-- REPORT {stem} {digest} -->", body, "<!-- /REPORT -->"])
    return rendered, generated_svgs
