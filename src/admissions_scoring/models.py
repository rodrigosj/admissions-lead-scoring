"""Candidate models. Hyper-parameter grids come from the config file."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

_LOGIT_HAS_ALPHA = "alpha" in inspect.signature(LogisticRegression).parameters


def _logistic(C: float = 1.0, **kw: Any) -> LogisticRegression:
    """L2 logistic regression with inverse strength C (scikit-learn >= 1.10 names it alpha = 1/C)."""
    if _LOGIT_HAS_ALPHA:
        return LogisticRegression(alpha=1.0 / C, max_iter=3000, **kw)
    return LogisticRegression(C=C, max_iter=3000, **kw)


@dataclass(frozen=True)
class Candidate:
    family: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        if not self.params:
            return self.family
        inner = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.family}({inner})"

    def build(self) -> ClassifierMixin:
        if self.family == "logit":
            return make_pipeline(
                FunctionTransformer(np.log1p),  # counts are heavy-tailed; all features are >= 0
                SimpleImputer(strategy="median"),
                StandardScaler(),
                _logistic(**self.params),
            )
        if self.family == "hgb":
            return HistGradientBoostingClassifier(
                min_samples_leaf=50, l2_regularization=1.0, random_state=0, **self.params
            )
        raise ValueError(f"unknown model family: {self.family}")


def candidates_from_config(models: dict[str, Any]) -> list[Candidate]:
    out = [Candidate("logit", {"C": float(c)}) for c in models.get("logit", {}).get("C", [])]
    out += [Candidate("hgb", dict(p)) for p in models.get("hgb", [])]
    if not out:
        raise ValueError("the config defines no candidate models")
    return out


def usable_columns(X: pd.DataFrame) -> list[str]:
    """Drop columns that are empty or constant in the training data."""
    return [c for c in X.columns if X[c].nunique(dropna=True) > 1]


@dataclass
class FittedModel:
    candidate: Candidate
    columns: list[str]
    model: ClassifierMixin

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.columns])[:, 1]


def fit(candidate: Candidate, X: pd.DataFrame, y: pd.Series) -> FittedModel:
    cols = usable_columns(X)
    if not cols:
        raise ValueError("no usable feature columns in the training data")
    model = candidate.build().fit(X[cols], y)
    return FittedModel(candidate, cols, model)
