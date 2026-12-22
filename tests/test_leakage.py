"""The rules that keep the evaluation honest, written as tests."""

import numpy as np
import pandas as pd

from admissions_scoring import pipeline
from admissions_scoring import schema as S
from admissions_scoring.cleaning import clean_events
from admissions_scoring.features import build_features
from admissions_scoring.models import candidates_from_config

COHORT = 2024


def _features(cfg, prepared, events):
    ev = clean_events(events)
    return build_features(ev, COHORT, cfg.cohorts.cutoff(COHORT), prepared.crosswalk, prepared.faculties)[0]


def test_contacts_after_cutoff_do_not_change_features(cfg, generated, prepared):
    events, _ = generated
    base = _features(cfg, prepared, events)
    cutoff = cfg.cohorts.cutoff(COHORT)
    future = events[(events[S.GRAD_YEAR] == COHORT) & (events[S.DATE] <= cutoff)].head(500).copy()
    future[S.DATE] = cutoff + pd.Timedelta(days=1)
    future[S.CALL_OUTCOME] = "REACHED"
    future[S.PROGRAM_CHOICES[0]] = "Computer Science"
    future[S.UNIVERSITY_CHOICES[0]] = S.HOME_UNIVERSITY
    tampered = pd.concat([events, future], ignore_index=True)
    pd.testing.assert_frame_equal(base, _features(cfg, prepared, tampered))


def test_enrollment_fields_never_reach_features(cfg, generated, prepared):
    events, _ = generated
    base = _features(cfg, prepared, events)
    shuffled = events.copy()
    rng = np.random.default_rng(0)
    for col in S.TARGET_ONLY_COLUMNS:
        shuffled[col] = rng.permutation(shuffled[col].to_numpy())
    pd.testing.assert_frame_equal(base, _features(cfg, prepared, shuffled))
    assert not any("enroll" in c or "entry" in c for c in base.columns)


def test_model_selection_ignores_test_labels(cfg, prepared):
    """Permuting the test cohort's outcome must not change which model gets picked."""
    cands = candidates_from_config(cfg.models)
    t = cfg.evaluation.test_cohorts[-1]
    sel = pipeline.select_model(prepared.data, t, cfg.evaluation.train_window, cands, "average_precision")
    tampered = pipeline.CohortData(dict(prepared.data.X), dict(prepared.data.y), dict(prepared.data.meta))
    y = tampered.y[t]
    tampered.y[t] = pd.Series(np.random.default_rng(1).permutation(y.to_numpy()), index=y.index)
    sel2 = pipeline.select_model(tampered, t, cfg.evaluation.train_window, cands, "average_precision")
    assert sel.best == sel2.best
    pd.testing.assert_frame_equal(sel.scores, sel2.scores)
    assert t not in sel.fit_cohorts and sel.val_cohort < t


def test_ignoring_the_cutoff_inflates_metrics(cfg, generated, prepared):
    """The generator plants post-cutoff confirmation calls; a leaky pipeline would look far better."""
    events, catalog = generated
    t = cfg.evaluation.test_cohorts[-1]
    honest = pipeline.backtest_fold(cfg, prepared, t)
    leaky = pipeline.leakage_demo(cfg, events, catalog, t, honest.selection.best)
    assert leaky["average_precision"] > honest.point.loc["selected", "average_precision"] + 0.2
