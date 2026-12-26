"""Synthetic contact log that mimics the *structure* of a real admissions CRM export.

Nothing here is copied from real data. The generator draws a latent propensity per
student (plus a school effect) and lets it drive both the outcome and what the CRM
observes: how many activities the student attends, how often calls get answered,
whether the home university and its programs show up among the declared choices.

Two properties matter for evaluation and are built in on purpose:

* **Leakage bait.** After the cutoff date, students who will enroll receive
  "confirmation" calls where they declare the program they later enroll in. A
  pipeline that lets post-cutoff contacts into the features looks much better than it
  is. ``tests/test_leakage.py`` checks that ours does not.
* **Drift.** Each cohort gets its own shift in enrollment log-odds and admissions
  calls a bit more every year, so a model fitted on old cohorts is not trivially
  calibrated on new ones.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import schema as S
from .config import Config

FACULTY_PROGRAMS: dict[str, list[str]] = {
    "Business": [
        "Business Administration",
        "Accounting and Finance",
        "Marketing and Advertising",
        "International Trade",
        "Economics",
    ],
    "Engineering": [
        "Industrial and Systems Engineering",
        "Computer Science",
        "Civil Engineering",
        "Electronic Engineering",
        "Mechatronics and Robotics",
    ],
    "Design and Architecture": ["Architecture", "Graphic and Digital Design", "Interior Design"],
    "Communication and Humanities": ["Strategic Communication", "Psychology", "Journalism"],
    "Law and Social Sciences": ["Law", "Political Science and Public Policy"],
}
INACTIVE_PROGRAMS = {
    "Graphic and Advertising Design": "Design and Architecture",
    "Telecommunications Engineering": "Engineering",
}
OUTSIDE_PROGRAMS = [
    "Medicine",
    "Dentistry",
    "Veterinary Medicine",
    "Agronomy",
    "Nursing",
    "Aviation",
    "Music",
    "Biochemistry",
]
COMPETITORS = ["COMPETITOR A", "COMPETITOR B", "COMPETITOR C", "PUBLIC UNIVERSITY"]
ABROAD_DESTINATIONS = ["ARGENTINA", "SPAIN", "UNITED STATES", "BRAZIL", "CHILE"]
ACTIVITIES = ["OPEN DAY", "CAMPUS TOUR", "VOCATIONAL TEST", "WORKSHOP", "FAIR STAND", "SCHOLARSHIP EXAM"]
SOURCES = ["SCHOOL VISIT", "WEB FORM", "MOBILE APP", "EDUCATION FAIR"]
NON_INFORMATIVE = ["NOT SURE", "NONE", "OTHER", "DOES NOT KNOW"]

# Informal names people type in a CRM. Only some of them are listed in the default
# crosswalk config, so a few values land in REVIEW, as they would in practice.
INFORMAL_NAMES: dict[str, list[str]] = {
    "Business Administration": ["BUSINESS", "ADMINISTRATION", "BUSINESS ADMIN"],
    "Accounting and Finance": ["ACCOUNTING", "FINANCE"],
    "Marketing and Advertising": ["MARKETING", "DIGITAL MARKETING", "ADVERTISING"],
    "International Trade": ["INTERNATIONAL BUSINESS", "INTERNATIONAL RELATIONS"],
    "Industrial and Systems Engineering": ["INDUSTRIAL ENG", "INDUSTRIAL ENGINEERING"],
    "Computer Science": ["SYSTEMS", "SOFTWARE ENGINEERING", "PROGRAMMING"],
    "Mechatronics and Robotics": ["MECHATRONICS", "ROBOTICS"],
    "Graphic and Digital Design": ["GRAPHIC DESIGN"],
    "Strategic Communication": ["COMMUNICATION", "SOCIAL COMMUNICATION", "PUBLIC RELATIONS"],
    "Law": ["LAWYER"],
}


def catalog() -> pd.DataFrame:
    rows = [
        {S.PROGRAM: p, S.FACULTY: f, S.ACTIVE: "Y"} for f, progs in FACULTY_PROGRAMS.items() for p in progs
    ]
    rows += [{S.PROGRAM: p, S.FACULTY: f, S.ACTIVE: "N"} for p, f in INACTIVE_PROGRAMS.items()]
    return pd.DataFrame(rows)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _typo(s: str, rng: np.random.Generator) -> str:
    if len(s) < 6:
        return s
    i = int(rng.integers(1, len(s) - 1))
    return s[:i] + s[i + 1 :]


def _render_program(name: str, rng: np.random.Generator) -> str:
    """How a program name ends up typed in a CRM field."""
    u = rng.random()
    if u < 0.45:
        return name
    if u < 0.65:
        return name.upper()
    if u < 0.85 and name in INFORMAL_NAMES:
        return str(rng.choice(INFORMAL_NAMES[name]))
    if u < 0.93:
        return _typo(name.upper(), rng)
    return name.lower().replace(" and ", " & ")


def _calibrate_intercept(z: np.ndarray, slope: float, target: float) -> float:
    """Intercept a such that mean(sigmoid(a + slope * z)) == target (bisection)."""
    lo, hi = -20.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(mid + slope * z).mean() > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def _uniform_dates(rng: np.random.Generator, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Uniform random datetimes between per-row start and end (datetime64[ns] arrays)."""
    span = (end - start).astype("timedelta64[s]").astype(np.int64)
    off = (rng.random(len(span)) * np.maximum(span, 0)).astype(np.int64)
    return (start + off.astype("timedelta64[s]")).astype("datetime64[D]")


def _cohort(
    rng: np.random.Generator,
    cohort: int,
    cfg: Config,
    school_ids: np.ndarray,
    school_p: np.ndarray,
    school_eff: np.ndarray,
    labeled: bool,
    id_offset: int,
) -> pd.DataFrame:
    sc = cfg.synthetic
    n = sc.students_per_cohort
    cutoff = np.datetime64(cfg.cohorts.cutoff(cohort).date())
    year_start = np.datetime64(f"{cohort}-03-01")
    next_march = np.datetime64(f"{cohort + 1}-03-01")
    first_year = min(cfg.cohorts.labeled)

    # --- students -----------------------------------------------------------------
    school = rng.choice(len(school_ids), size=n, p=school_p)
    z = school_eff[school] + rng.normal(0, 1, n)
    slope = 1.6
    alpha = _calibrate_intercept(z, slope, sc.base_rate) + rng.normal(0, sc.cohort_drift)
    y = rng.random(n) < _sigmoid(alpha + slope * z)

    offered = [p for progs in FACULTY_PROGRAMS.values() for p in progs]
    popularity = rng.dirichlet(np.full(len(offered), 2.0))
    p1_offered = rng.random(n) < _sigmoid(0.4 + 0.7 * z)
    p1 = np.where(
        p1_offered,
        rng.choice(offered, size=n, p=popularity),
        rng.choice(OUTSIDE_PROGRAMS + ["Inactive"], size=n),
    ).astype(object)
    inactive_mask = p1 == "Inactive"
    p1[inactive_mask] = rng.choice(list(INACTIVE_PROGRAMS), size=int(inactive_mask.sum()))
    p1_late = np.where(rng.random(n) < 0.25, rng.choice(offered + OUTSIDE_PROGRAMS, size=n), p1)
    p2 = np.where(rng.random(n) < 0.55, rng.choice(offered + OUTSIDE_PROGRAMS, size=n), None)
    p3 = np.where(rng.random(n) < 0.30, rng.choice(offered + OUTSIDE_PROGRAMS, size=n), None)
    home_first = rng.random(n) < _sigmoid(-0.6 + 1.1 * z)
    u1 = np.where(home_first, S.HOME_UNIVERSITY, rng.choice(COMPETITORS, size=n))
    u2 = np.where(
        rng.random(n) < 0.5,
        np.where(
            ~home_first & (rng.random(n) < _sigmoid(-0.5 + 0.8 * z)),
            S.HOME_UNIVERSITY,
            rng.choice(COMPETITORS, size=n),
        ),
        None,
    )
    abroad = np.where(rng.random(n) < _sigmoid(-2.6 - 0.5 * z), rng.choice(ABROAD_DESTINATIONS, size=n), None)
    source = rng.choice(SOURCES, size=n, p=[0.4, 0.25, 0.2, 0.15])

    # enrollment: target-only information
    enrolled_prog = np.where(
        rng.random(n) < 0.8,
        np.where(np.isin(p1, offered), p1, rng.choice(offered, size=n)),
        rng.choice(offered, size=n),
    )
    late = ~y & (rng.random(n) < 0.012 * np.exp(0.8 * z).clip(max=5))  # enroll two years later: y = 0
    entry_year = np.where(y, cohort + 1, np.where(late, cohort + 2, 0))
    seq = rng.permutation(n)
    enrollment_id = np.where(
        entry_year > 0, [f"{e}-{s:05d}" for e, s in zip(entry_year, seq, strict=True)], None
    )
    enrolled_program = np.where(entry_year > 0, enrolled_prog, None)

    # --- contacts before the cutoff --------------------------------------------------
    scorable = rng.random(n) >= sc.frac_first_contact_after_cutoff
    effort = sc.effort_growth * (cohort - first_year)
    n_act = rng.poisson(np.exp(-0.2 + 0.45 * z))
    n_call = rng.poisson(np.exp(0.5 + 0.25 * z + effort))
    n_pre = np.where(scorable, np.maximum(n_act + n_call, 1), 0)
    n_act = np.where(scorable, np.minimum(n_act, n_pre), 0)
    first = _uniform_dates(rng, np.full(n, year_start), np.full(n, cutoff - np.timedelta64(7, "D")))

    idx_pre = np.repeat(np.arange(n), n_pre)
    pos = np.concatenate([np.arange(k) for k in n_pre]) if len(idx_pre) else np.array([], int)
    is_act_pre = pos < n_act[idx_pre]
    dates_pre = _uniform_dates(
        rng, first[idx_pre].astype("datetime64[ns]"), np.full(len(idx_pre), cutoff).astype("datetime64[ns]")
    )
    dates_pre = np.where(pos == 0, first[idx_pre], dates_pre)

    # --- contacts after the cutoff (never visible when scoring) ----------------------
    n_post = rng.poisson(np.exp(0.3 + 0.2 * z)) + np.where(scorable, 0, 1)
    n_confirm = np.where(y, rng.integers(1, 4, n), 0)  # the leakage bait
    if not labeled:
        n_post[:] = 0
        n_confirm[:] = 0
    idx_post = np.repeat(np.arange(n), n_post)
    dates_post = _uniform_dates(
        rng,
        np.full(len(idx_post), cutoff + np.timedelta64(1, "D")).astype("datetime64[ns]"),
        np.full(len(idx_post), next_march).astype("datetime64[ns]"),
    )
    is_act_post = rng.random(len(idx_post)) < 0.3
    idx_conf = np.repeat(np.arange(n), n_confirm)
    dates_conf = _uniform_dates(
        rng,
        np.full(len(idx_conf), np.datetime64(f"{cohort + 1}-01-05")).astype("datetime64[ns]"),
        np.full(len(idx_conf), next_march).astype("datetime64[ns]"),
    )

    idx = np.concatenate([idx_pre, idx_post, idx_conf])
    dates = np.concatenate([dates_pre, dates_post, dates_conf])
    is_act = np.concatenate([is_act_pre, is_act_post, np.zeros(len(idx_conf), bool)])
    is_conf = np.concatenate([np.zeros(len(idx_pre) + len(idx_post), bool), np.ones(len(idx_conf), bool)])
    m = len(idx)
    zi = z[idx]

    outcome = np.where(
        rng.random(m) < 0.06,
        "WRONG_NUMBER",
        np.where(rng.random(m) < _sigmoid(0.0 + 0.5 * zi), "REACHED", "NO_ANSWER"),
    ).astype(object)
    outcome[is_conf] = "REACHED"
    outcome[is_act] = None
    switched = dates > (first[idx] + np.timedelta64(60, "D"))
    declares = np.where(is_act, rng.random(m) < 0.6, outcome == "REACHED")

    def pick(values: np.ndarray, p_declare: float) -> list:
        keep = declares & (rng.random(m) < p_declare)
        return [
            _render_program(v, rng)
            if (k and v is not None)
            else (str(rng.choice(NON_INFORMATIVE)) if (k and rng.random() < 0.08) else None)
            for v, k in zip(values, keep, strict=True)
        ]

    p1_event = np.where(switched, p1_late[idx], p1[idx])
    p1_event = np.where(is_conf, enrolled_program[idx], p1_event)
    u1_event = np.where(is_conf, S.HOME_UNIVERSITY, u1[idx])

    out = pd.DataFrame(
        {
            S.STUDENT: [f"S{id_offset + i:06d}" for i in idx],
            S.DATE: pd.to_datetime(dates),
            S.GRAD_YEAR: cohort,
            S.SOURCE: source[idx],
            S.SCHOOL: school_ids[school[idx]],
            S.CONTACT_TYPE: np.where(is_act, "ACTIVITY", "CALL"),
            S.ACTIVITY: np.where(is_act, rng.choice(ACTIVITIES, size=m), None),
            S.CALL_OUTCOME: outcome,
            S.PROGRAM_CHOICES[0]: pick(p1_event, 0.9),
            S.PROGRAM_CHOICES[1]: pick(p2[idx], 0.7),
            S.PROGRAM_CHOICES[2]: pick(p3[idx], 0.6),
            S.UNIVERSITY_CHOICES[0]: np.where(declares & (rng.random(m) < 0.75), u1_event, None),
            S.UNIVERSITY_CHOICES[1]: np.where(declares & (rng.random(m) < 0.6), u2[idx], None),
            S.ABROAD: np.where(declares & (rng.random(m) < 0.8), abroad[idx], None),
            S.ENROLLMENT_ID: enrollment_id[idx] if labeled else None,
            S.ENROLLED_PROGRAM: enrolled_program[idx] if labeled else None,
        }
    )
    return out


def generate(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (events, catalog) for all labeled cohorts plus the score cohort."""
    sc = cfg.synthetic
    rng = np.random.default_rng(sc.seed)
    school_ids = np.array([f"SCH{i:04d}" for i in range(sc.n_schools)])
    sizes = 1.0 / np.arange(1, sc.n_schools + 1) ** 0.8
    school_p = rng.permutation(sizes / sizes.sum())
    school_eff = rng.normal(0, 0.5, sc.n_schools)  # stable across cohorts

    frames = []
    cohorts = [*cfg.cohorts.labeled, cfg.cohorts.score]
    for k, c in enumerate(sorted(cohorts)):
        frames.append(
            _cohort(
                rng,
                c,
                cfg,
                school_ids,
                school_p,
                school_eff,
                labeled=c in cfg.cohorts.labeled,
                id_offset=k * 1_000_000 // 10,
            )
        )
    events = pd.concat(frames, ignore_index=True)
    events = events.sort_values([S.STUDENT, S.DATE], kind="stable").reset_index(drop=True)
    return events[S.RAW_COLUMNS], catalog()


def sample(
    events: pd.DataFrame, cohort: int, n_enrolled: int = 20, n_other: int = 80, seed: int = 0
) -> pd.DataFrame:
    """Every contact of a few students of one cohort, to see the data without running any code.

    Students who enroll are over-sampled (``n_enrolled`` of them) so the sample shows both outcomes; the
    real share of enrollees is about 5%.
    """
    d = events[events[S.GRAD_YEAR] == cohort]
    entry = d[S.ENROLLMENT_ID].astype("string").str[:4]
    y = (entry == str(cohort + 1)).fillna(False).astype(bool).groupby(d[S.STUDENT]).max()
    rng = np.random.default_rng(seed)
    pos = rng.choice(y.index[y].to_numpy(), size=min(n_enrolled, int(y.sum())), replace=False)
    neg = rng.choice(y.index[~y].to_numpy(), size=min(n_other, int((~y).sum())), replace=False)
    keep = set(pos) | set(neg)
    return d[d[S.STUDENT].isin(keep)].sort_values([S.STUDENT, S.DATE], kind="stable").reset_index(drop=True)


def write_examples(cfg: Config, out_dir: Path) -> pd.DataFrame:
    """Write ``sample_events.csv`` and ``catalog.csv``: the browsable sample shown in the README."""
    events, cat = generate(cfg)
    smp = sample(events, cfg.evaluation.test_cohorts[-1])
    out_dir.mkdir(parents=True, exist_ok=True)
    smp.to_csv(out_dir / "sample_events.csv", index=False, date_format="%Y-%m-%d")
    cat.to_csv(out_dir / "catalog.csv", index=False)
    return smp
