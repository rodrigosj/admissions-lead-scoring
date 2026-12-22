"""Ranking metrics for call prioritization and bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def rank_order(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """Indices from highest to lowest score. Ties are broken at random, not by row order."""
    p = np.asarray(p, dtype=float)
    tie = np.random.default_rng(seed).random(len(p))
    return np.lexsort((tie, -p))


def at_k(y: np.ndarray, p: np.ndarray, frac: float, seed: int = 0) -> dict[str, float]:
    """Precision, recall and lift if we can only call the top ``frac`` of the cohort."""
    y = np.asarray(y)
    k = max(1, int(round(frac * len(y))))
    top = y[rank_order(p, seed)[:k]]
    prev = y.mean() if len(y) else np.nan
    precision = top.mean()
    return {
        "precision": float(precision),
        "recall": float(top.sum() / y.sum()) if y.sum() else np.nan,
        "lift": float(precision / prev) if prev else np.nan,
    }


def evaluate(
    y: Sequence[int], p: Sequence[float], top_k_fracs: Sequence[float] = (0.1, 0.2)
) -> dict[str, float]:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    out = {
        "n": float(len(y)),
        "prevalence": float(y.mean()),
        "expected": float(p.sum()),
        "observed": float(y.sum()),
    }
    if 0 < y.sum() < len(y):
        out["auc"] = float(roc_auc_score(y, p))
        out["average_precision"] = float(average_precision_score(y, p))
    else:
        out["auc"] = out["average_precision"] = np.nan
    out["brier"] = float(brier_score_loss(y, p)) if len(y) else np.nan
    for frac in top_k_fracs:
        pct = int(round(frac * 100))
        for name, value in at_k(y, p, frac).items():
            out[f"{name}@{pct}%"] = value
    return out


def bootstrap(
    y: Sequence[int],
    preds: dict[str, Sequence[float]],
    reference: str | None = None,
    clusters: Sequence | None = None,
    n_boot: int = 1000,
    top_k_fracs: Sequence[float] = (0.1, 0.2),
    seed: int = 0,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Percentile intervals for every metric of every model, on the same resamples.

    With ``clusters`` (e.g. school ids) whole clusters are resampled, which respects the
    fact that students of one school are not independent. With ``reference``, the table
    also reports the paired difference ``model - reference`` for each metric; an interval
    that excludes zero is evidence the model beats the reference on this cohort.
    """
    y = np.asarray(y)
    P = {k: np.asarray(v, dtype=float) for k, v in preds.items()}
    cl = None if clusters is None else np.asarray(clusters)
    rng = np.random.default_rng(seed)
    if cl is not None:
        codes, uniques = pd.factorize(cl)
        members = [np.flatnonzero(codes == i) for i in range(len(uniques))]
    draws: dict[str, list[dict[str, float]]] = {k: [] for k in P}
    for _ in range(n_boot):
        if cl is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            pick = rng.integers(0, len(members), len(members))
            idx = np.concatenate([members[i] for i in pick])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        for k, p in P.items():
            draws[k].append(evaluate(yb, p[idx], top_k_fracs))

    point = {k: evaluate(y, p, top_k_fracs) for k, p in P.items()}
    skip = {"n", "expected", "observed", "prevalence"}
    rows = []
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    for k in P:
        frame = pd.DataFrame(draws[k])
        for metric, value in point[k].items():
            if metric in skip:
                continue
            lo, hi = np.nanpercentile(frame[metric], [lo_q, hi_q])
            row = {"model": k, "metric": metric, "estimate": value, "ci_low": lo, "ci_high": hi}
            if reference is not None and k != reference:
                diff = frame[metric] - pd.DataFrame(draws[reference])[metric]
                d_lo, d_hi = np.nanpercentile(diff, [lo_q, hi_q])
                row.update(diff_vs_ref=value - point[reference][metric], diff_low=d_lo, diff_high=d_hi)
            rows.append(row)
    return pd.DataFrame(rows)


def reliability(y: Sequence[int], p: Sequence[float], bins: int = 10) -> pd.DataFrame:
    """Mean predicted probability vs observed rate by score decile."""
    t = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p, dtype=float)})
    t["decile"] = pd.qcut(t["p"].rank(method="first"), bins, labels=False) + 1
    return t.groupby("decile").agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
