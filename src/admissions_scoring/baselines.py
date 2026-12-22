"""Baselines any model has to beat to be worth deploying."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import schema as S


def constant(y_train: pd.Series, n: int) -> np.ndarray:
    return np.full(n, float(np.mean(y_train)))


def school_rate(
    y_train: pd.Series, meta_train: pd.DataFrame, meta_test: pd.DataFrame, prior_strength: float = 5.0
) -> np.ndarray:
    """Historical enrollment rate of the student's school, shrunk toward the global rate."""
    g0 = float(np.mean(y_train))
    agg = (
        pd.DataFrame({"school": meta_train[S.SCHOOL].to_numpy(), "y": np.asarray(y_train)})
        .groupby("school")["y"]
        .agg(["sum", "count"])
    )
    rate = (agg["sum"] + prior_strength * g0) / (agg["count"] + prior_strength)
    return meta_test[S.SCHOOL].map(rate).fillna(g0).to_numpy(dtype=float)
