import numpy as np
import pytest

from admissions_scoring import metrics


def test_at_k_hand_computed():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    r = metrics.at_k(y, p, 0.3)  # top 3 rows: 1, 0, 1
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["lift"] == pytest.approx((2 / 3) / 0.3)


def test_ties_are_not_broken_by_row_order():
    y = np.array([1] * 10 + [0] * 90)
    p = np.zeros(100)  # an uninformative constant score
    assert metrics.at_k(y, p, 0.1)["precision"] < 1.0


def test_bootstrap_interval_contains_estimate_and_paired_diff():
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.1).astype(int)
    good = y * 0.4 + rng.random(3000) * 0.6
    noise = rng.random(3000)
    clusters = rng.integers(0, 60, 3000)
    t = metrics.bootstrap(
        y, {"good": good, "noise": noise}, reference="noise", clusters=clusters, n_boot=200, seed=0
    )
    ap = t[(t.model == "good") & (t.metric == "average_precision")].iloc[0]
    assert ap.ci_low <= ap.estimate <= ap.ci_high
    assert ap.diff_low > 0  # clearly better than noise


def test_reliability_has_deciles():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(int)
    r = metrics.reliability(y, p)
    assert len(r) == 10 and r["n"].sum() == 1000
    assert (
        r["observed_rate"].is_monotonic_increasing or r["observed_rate"].iloc[-1] > r["observed_rate"].iloc[0]
    )
