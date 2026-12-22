"""End-to-end pipeline: prepare cohorts, select a model without touching the test cohort,
backtest on several cohorts with bootstrap intervals, and score the open cohort."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import baselines, metrics
from . import schema as S
from .cleaning import clean_events, student_table
from .config import Config
from .crosswalk import build_crosswalk
from .features import build_features
from .models import Candidate, FittedModel, candidates_from_config, fit


@dataclass
class CohortData:
    """Features, target and metadata per cohort."""

    X: dict[int, pd.DataFrame] = field(default_factory=dict)
    y: dict[int, pd.Series] = field(default_factory=dict)
    meta: dict[int, pd.DataFrame] = field(default_factory=dict)

    def stack(self, cohorts: list[int]) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        return (
            pd.concat([self.X[c] for c in cohorts]),
            pd.concat([self.y[c] for c in cohorts]),
            pd.concat([self.meta[c] for c in cohorts]),
        )

    def before(self, cohort: int) -> CohortData:
        """Only cohorts strictly earlier than ``cohort``. Selection code receives this view."""
        keep = [c for c in self.X if c < cohort]
        return CohortData(
            {c: self.X[c] for c in keep},
            {c: self.y[c] for c in keep if c in self.y},
            {c: self.meta[c] for c in keep},
        )


@dataclass
class Prepared:
    events: pd.DataFrame
    students: pd.DataFrame
    crosswalk: pd.DataFrame
    faculties: list[str]
    data: CohortData


def prepare(
    cfg: Config, raw: pd.DataFrame, catalog: pd.DataFrame, cutoff_override: pd.Timestamp | None = None
) -> Prepared:
    """Clean the log, build the program crosswalk and the features of every cohort.

    ``cutoff_override`` exists only to demonstrate leakage (features from all data).
    """
    ev = clean_events(raw)
    st = student_table(ev)
    values = pd.concat([ev["P1"], ev["P2"], ev["P3"]])
    xw = build_crosswalk(values, catalog, cfg.crosswalk.get("aliases"), cfg.crosswalk.get("manual"))
    faculties = sorted(catalog[S.FACULTY].unique())
    data = CohortData()
    for c in [*cfg.cohorts.labeled, cfg.cohorts.score]:
        cutoff = cutoff_override if cutoff_override is not None else cfg.cohorts.cutoff(c)
        X, meta = build_features(ev, c, cutoff, xw, faculties)
        data.X[c], data.meta[c] = X, meta
        if c in cfg.cohorts.labeled:
            data.y[c] = st.loc[X.index, "y"]
    return Prepared(ev, st, xw, faculties, data)


# ---------------------------------------------------------------- model selection
@dataclass
class Selection:
    test_cohort: int
    fit_cohorts: list[int]
    val_cohort: int
    scores: pd.DataFrame  # one row per candidate, sorted best first
    best: Candidate
    best_per_family: dict[str, Candidate]


def select_model(
    data: CohortData, test_cohort: int, window: int, candidates: list[Candidate], metric: str
) -> Selection:
    """Pick a candidate using only cohorts before ``test_cohort``.

    Fit on the ``window`` cohorts that precede the validation cohort, score the
    validation cohort (``test_cohort - 1``), keep the best by ``metric``. The test cohort
    is removed from ``data`` before anything else happens.
    """
    past = data.before(test_cohort)
    val = test_cohort - 1
    fit_cohorts = list(range(val - window, val))
    missing = [c for c in [*fit_cohorts, val] if c not in past.y]
    if missing:
        raise ValueError(f"selection for {test_cohort} needs labeled cohorts {missing}")
    Xf, yf, _ = past.stack(fit_cohorts)
    Xv, yv = past.X[val], past.y[val]
    rows = []
    for cand in candidates:
        p = fit(cand, Xf, yf).predict(Xv)
        m = metrics.evaluate(yv, p)
        rows.append(
            {
                "candidate": cand.name,
                "family": cand.family,
                "metric": m[metric],
                "auc": m["auc"],
                "_cand": cand,
            }
        )
    scores = pd.DataFrame(rows).sort_values("metric", ascending=False, kind="stable").reset_index(drop=True)
    best_per_family = {f: g.iloc[0]["_cand"] for f, g in scores.groupby("family", sort=False)}
    return Selection(
        test_cohort, fit_cohorts, val, scores.drop(columns="_cand"), scores.iloc[0]["_cand"], best_per_family
    )


def fit_for(data: CohortData, target_cohort: int, window: int, candidate: Candidate) -> FittedModel:
    """Refit a chosen candidate on the ``window`` cohorts right before ``target_cohort``."""
    cohorts = list(range(target_cohort - window, target_cohort))
    X, y, _ = data.stack(cohorts)
    return fit(candidate, X, y)


# ---------------------------------------------------------------- backtest
@dataclass
class FoldResult:
    test_cohort: int
    selection: Selection
    point: pd.DataFrame  # metrics per model
    intervals: pd.DataFrame  # bootstrap intervals, paired vs school baseline
    reliability: pd.DataFrame
    predictions: pd.DataFrame


def backtest_fold(cfg: Config, prep: Prepared, test_cohort: int) -> FoldResult:
    ev = cfg.evaluation
    data = prep.data
    sel = select_model(
        data, test_cohort, ev.train_window, candidates_from_config(cfg.models), ev.selection_metric
    )
    train = list(range(test_cohort - ev.train_window, test_cohort))
    Xtr, ytr, mtr = data.stack(train)
    Xte, yte, mte = data.X[test_cohort], data.y[test_cohort], data.meta[test_cohort]

    preds = {
        "constant": baselines.constant(ytr, len(yte)),
        "school_rate": baselines.school_rate(ytr, mtr, mte),
    }
    for family, cand in sel.best_per_family.items():
        preds[f"{family}*"] = fit(cand, Xtr, ytr).predict(Xte)
    preds["selected"] = preds[f"{sel.best.family}*"]

    point = pd.DataFrame({k: metrics.evaluate(yte, p, ev.top_k_fracs) for k, p in preds.items()}).T
    clusters = mte[S.SCHOOL].to_numpy() if ev.bootstrap_unit == "school" else None
    intervals = metrics.bootstrap(
        yte,
        preds,
        reference="school_rate",
        clusters=clusters,
        n_boot=ev.n_bootstrap,
        top_k_fracs=ev.top_k_fracs,
        seed=ev.seed,
    )
    intervals.insert(0, "test_cohort", test_cohort)
    pred_df = pd.DataFrame(preds, index=yte.index).assign(y=yte.to_numpy(), test_cohort=test_cohort)
    return FoldResult(
        test_cohort, sel, point, intervals, metrics.reliability(yte, preds["selected"]), pred_df
    )


def leakage_demo(
    cfg: Config, raw: pd.DataFrame, catalog: pd.DataFrame, test_cohort: int, candidate: Candidate
) -> dict[str, float]:
    """What the same model would *appear* to score if features ignored the cutoff."""
    end = pd.to_datetime(raw[S.DATE]).max()
    leaky = prepare(cfg, raw, catalog, cutoff_override=end)
    m = fit_for(leaky.data, test_cohort, cfg.evaluation.train_window, candidate)
    p = m.predict(leaky.data.X[test_cohort])
    return metrics.evaluate(leaky.data.y[test_cohort], p, cfg.evaluation.top_k_fracs)


# ---------------------------------------------------------------- scoring
@dataclass
class ScoreResult:
    selection: Selection
    model: FittedModel
    scores: pd.DataFrame


def score_open_cohort(cfg: Config, prep: Prepared) -> ScoreResult:
    """Select on the latest labeled cohorts, refit, and score the open cohort."""
    c = cfg.cohorts.score
    ev = cfg.evaluation
    sel = select_model(prep.data, c, ev.train_window, candidates_from_config(cfg.models), ev.selection_metric)
    model = fit_for(prep.data, c, ev.train_window, sel.best)
    X = prep.data.X[c]
    scores = pd.DataFrame({"probability": model.predict(X)}, index=X.index)
    scores = scores.join(X[["n_contacts", "n_calls", "n_reached", "days_since_last"]])
    already = prep.students["ENTRY_YEAR"].notna()
    scores["already_enrolled"] = already.reindex(scores.index).fillna(False).to_numpy()
    return ScoreResult(sel, model, scores)


def prioritize(scores: pd.DataFrame, weekly_capacity: int, band_cuts: tuple[float, float]) -> pd.DataFrame:
    """Turn probabilities into a call list: rank, band, week, and expected enrollments captured."""
    lst = (
        scores[~scores["already_enrolled"]].sort_values("probability", ascending=False, kind="stable").copy()
    )
    n = len(lst)
    lst["rank"] = np.arange(1, n + 1)
    lst["expected_cumulative"] = lst["probability"].cumsum()
    total = lst["probability"].sum()
    lst["share_of_expected"] = lst["expected_cumulative"] / total if total else np.nan
    a, b = band_cuts
    lst["band"] = np.select([lst["rank"] <= a * n, lst["rank"] <= b * n], ["A", "B"], default="C")
    lst["week"] = np.ceil(lst["rank"] / weekly_capacity).astype(int)
    return lst
