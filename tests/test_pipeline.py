import pytest

from admissions_scoring import pipeline
from admissions_scoring.config import Config

from .conftest import DEFAULT


def test_backtest_beats_baselines(cfg, prepared):
    fold = pipeline.backtest_fold(cfg, prepared, cfg.evaluation.test_cohorts[-1])
    pt = fold.point
    assert pt.loc["selected", "average_precision"] > pt.loc["constant", "average_precision"]
    assert pt.loc["selected", "auc"] > pt.loc["school_rate", "auc"]
    assert {"diff_low", "diff_high"} <= set(fold.intervals.columns)


def test_score_and_prioritize(cfg, prepared):
    res = pipeline.score_open_cohort(cfg, prepared)
    assert res.scores["probability"].between(0, 1).all()
    calls = pipeline.prioritize(res.scores, weekly_capacity=100, band_cuts=(0.2, 0.6))
    assert calls["probability"].is_monotonic_decreasing
    assert calls["rank"].tolist() == list(range(1, len(calls) + 1))
    assert calls["week"].iloc[0] == 1 and calls["week"].iloc[-1] == -(-len(calls) // 100)
    assert calls["share_of_expected"].iloc[-1] == pytest.approx(1.0)
    assert set(calls["band"]) == {"A", "B", "C"}


def test_config_refuses_impossible_backtest():
    d = {**DEFAULT, "evaluation": {**DEFAULT["evaluation"], "test_cohorts": [2022]}}
    with pytest.raises(ValueError, match="needs labeled cohorts"):
        Config.from_dict(d)
