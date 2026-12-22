"""Typed configuration loaded from YAML. Code never hard-codes cohorts, dates or paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


@dataclass(frozen=True)
class CohortConfig:
    labeled: list[int]
    score: int
    cutoff_month_day: tuple[int, int] = (10, 15)

    def cutoff(self, cohort: int) -> pd.Timestamp:
        """Snapshot date for a cohort: the same calendar day of its graduation year."""
        month, day = self.cutoff_month_day
        return pd.Timestamp(year=int(cohort), month=month, day=day)


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int = 7
    students_per_cohort: int = 6000
    n_schools: int = 160
    base_rate: float = 0.05
    frac_first_contact_after_cutoff: float = 0.18
    cohort_drift: float = 0.12
    effort_growth: float = 0.05


@dataclass(frozen=True)
class EvaluationConfig:
    test_cohorts: list[int]
    train_window: int = 2
    top_k_fracs: list[float] = field(default_factory=lambda: [0.1, 0.2])
    selection_metric: str = "average_precision"
    n_bootstrap: int = 1000
    bootstrap_unit: str = "school"
    seed: int = 0


@dataclass(frozen=True)
class PrioritizationConfig:
    weekly_capacity: int = 500
    band_cuts: tuple[float, float] = (0.2, 0.6)


@dataclass(frozen=True)
class Config:
    cohorts: CohortConfig
    synthetic: SyntheticConfig
    evaluation: EvaluationConfig
    models: dict[str, Any]
    prioritization: PrioritizationConfig
    crosswalk: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Config:
        c = d["cohorts"]
        cohorts = CohortConfig(
            labeled=[int(x) for x in c["labeled"]],
            score=int(c["score"]),
            cutoff_month_day=tuple(c.get("cutoff_month_day", (10, 15))),
        )
        ev = dict(d["evaluation"])
        ev["test_cohorts"] = [int(x) for x in ev["test_cohorts"]]
        pr = dict(d.get("prioritization", {}))
        if "band_cuts" in pr:
            pr["band_cuts"] = tuple(pr["band_cuts"])
        cfg = cls(
            cohorts=cohorts,
            synthetic=SyntheticConfig(**d.get("synthetic", {})),
            evaluation=EvaluationConfig(**ev),
            models=d["models"],
            prioritization=PrioritizationConfig(**pr),
            crosswalk=d.get("crosswalk") or {},
        )
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> Config:
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def validate(self) -> None:
        w = self.evaluation.train_window
        labeled = set(self.cohorts.labeled)
        for t in self.evaluation.test_cohorts:
            # selection needs `w` cohorts to fit + 1 to validate, all strictly before the test cohort
            needed = set(range(t - w - 1, t))
            missing = needed - labeled
            if missing:
                raise ValueError(
                    f"test cohort {t} needs labeled cohorts {sorted(needed)} (window={w}); "
                    f"missing {sorted(missing)}"
                )
        if self.cohorts.score in labeled:
            raise ValueError("the score cohort cannot also be a labeled cohort")
