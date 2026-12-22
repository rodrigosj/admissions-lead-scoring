"""Write backtest and scoring outputs as CSV plus a short Markdown summary."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    def fmt(v: object) -> str:
        if isinstance(v, float):
            return floatfmt.format(v)
        return str(v)

    cols = [df.index.name or "", *df.columns]
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx), *(fmt(v) for v in row)]) + " |")
    return "\n".join(lines)


def ci_table(intervals: pd.DataFrame, metrics: Sequence[str], models: Sequence[str]) -> pd.DataFrame:
    """Metric estimate with its 95% interval, one row per (cohort, model)."""
    t = intervals[intervals["metric"].isin(metrics) & intervals["model"].isin(models)].copy()
    t["value"] = t.apply(lambda r: f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1)
    out = t.pivot_table(index=["test_cohort", "model"], columns="metric", values="value", aggfunc="first")
    out = out[[m for m in metrics if m in out.columns]].reset_index()
    order = {m: i for i, m in enumerate(models)}
    out = out.sort_values(["test_cohort", "model"], key=lambda s: s.map(order) if s.name == "model" else s)
    out.columns.name = None
    return out.set_index("test_cohort")


def diff_table(intervals: pd.DataFrame, metrics: Sequence[str], model: str = "selected") -> pd.DataFrame:
    t = intervals[(intervals["model"] == model) & intervals["metric"].isin(metrics)].copy()
    t["vs school_rate"] = t.apply(
        lambda r: f"{r.diff_vs_ref:+.3f} [{r.diff_low:+.3f}, {r.diff_high:+.3f}]", axis=1
    )
    out = t.pivot_table(index="test_cohort", columns="metric", values="vs school_rate", aggfunc="first")
    out.columns.name = None
    return out[[m for m in metrics if m in out.columns]]


def write_backtest(out_dir: Path, folds: list, leak: dict | None, headline: Sequence[str]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    intervals = pd.concat([f.intervals for f in folds], ignore_index=True)
    intervals.to_csv(out_dir / "backtest_intervals.csv", index=False)
    pd.concat([f.point.assign(test_cohort=f.test_cohort) for f in folds]).to_csv(
        out_dir / "backtest_point.csv"
    )
    pd.concat([f.selection.scores.assign(test_cohort=f.test_cohort) for f in folds]).to_csv(
        out_dir / "model_selection.csv", index=False
    )
    pd.concat([f.reliability.assign(test_cohort=f.test_cohort) for f in folds]).to_csv(
        out_dir / "reliability.csv"
    )

    lines = ["# Backtest summary (synthetic data)", ""]
    lines += ["## Model selection (validation cohort only)", ""]
    for f in folds:
        s = f.selection
        lines.append(
            f"- Test {f.test_cohort}: fit on {s.fit_cohorts}, validated on {s.val_cohort} "
            f"-> **{s.best.name}**"
        )
    lines += ["", "## Test metrics with 95% cluster-bootstrap intervals", ""]
    models = ["constant", "school_rate", "logit*", "hgb*", "selected"]
    lines.append(md_table(ci_table(intervals, headline, models)))
    lines += ["", "## Selected model minus school-rate baseline (paired bootstrap)", ""]
    lines.append(md_table(diff_table(intervals, headline)))
    lines += [
        "",
        "## Calibration of the selected model",
        "",
        "| test_cohort | expected enrollments | observed | brier |",
        "|---|---|---|---|",
    ]
    for f in folds:
        r = f.point.loc["selected"]
        lines.append(f"| {f.test_cohort} | {r['expected']:.0f} | {r['observed']:.0f} | {r['brier']:.4f} |")
    if leak:
        last = folds[-1]
        honest = last.point.loc["selected"]
        lines += [
            "",
            f"## Leakage check (test {last.test_cohort})",
            "",
            "Same model, but features built from *all* contacts instead of contacts up to the cutoff:",
            "",
            "| features | average_precision | auc |",
            "|---|---|---|",
            f"| up to cutoff (honest) | {honest['average_precision']:.3f} | {honest['auc']:.3f} |",
            f"| all contacts (leaky) | {leak['average_precision']:.3f} | {leak['auc']:.3f} |",
        ]
    path = out_dir / "backtest_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
