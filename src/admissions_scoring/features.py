"""Student-level features computed from contacts on or before a cutoff date.

Rule: a feature for cohort c may only use rows with ``DATE <= cutoff(c)``. Enrollment
fields never enter this module. Both rules are checked by tests.
"""

from __future__ import annotations

import pandas as pd

from . import schema as S

FEATURE_GROUPS: dict[str, list[str]] = {
    "contact_effort": [
        "n_contacts",
        "n_calls",
        "n_reached",
        "n_no_answer",
        "n_wrong_number",
        "response_rate",
        "share_activities",
        "days_since_last",
        "tenure_days",
    ],
    "activities": ["n_activities", "n_activities_distinct"],
    "intent": [
        "p1_known",
        "p1_last_home",
        "p2_last_home",
        "p3_last_home",
        "n_home_choices",
        "ever_u1_home",
        "ever_u2_home",
        "abroad",
        "any_declared",
        "n_p1_distinct",
        "n_p1_faculty_distinct",
        "n_u1_distinct",
    ],
    "school_size": ["school_size"],
}


def feature_columns(faculties: list[str]) -> list[str]:
    cols = [c for group in FEATURE_GROUPS.values() for c in group]
    return cols + [f"p1_faculty_{i}" for i in range(len(faculties))]


def build_features(
    events: pd.DataFrame, cohort: int, cutoff: pd.Timestamp, crosswalk: pd.DataFrame, faculties: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (X, meta) for every student of ``cohort`` with at least one contact by ``cutoff``.

    ``events`` must come from :func:`cleaning.clean_events`. ``meta`` holds the school id,
    used by the school baseline and the cluster bootstrap, never as a model input.
    """
    d = events[(events["GRAD"] == cohort) & (events["DATE"] <= cutoff)]
    d = d.drop(columns=[c for c in S.TARGET_ONLY_COLUMNS + ["ENTRY_YEAR"] if c in d.columns])
    d = d.sort_values([S.STUDENT, "DATE"], kind="stable").copy()
    cols = feature_columns(faculties)
    if d.empty:
        return pd.DataFrame(columns=cols, dtype=float), pd.DataFrame(columns=[S.SCHOOL])

    active = crosswalk["active"].to_dict()
    faculty = crosswalk["faculty"].to_dict()
    d["is_call"] = d["TYPE"].eq("CALL")
    d["is_act"] = d["TYPE"].eq("ACTIVITY")
    d["is_reached"] = d["is_call"] & d["OUTCOME"].eq("REACHED")
    d["is_no_answer"] = d["is_call"] & d["OUTCOME"].eq("NO ANSWER")
    d["is_wrong"] = d["is_call"] & d["OUTCOME"].eq("WRONG NUMBER")
    d["P1_fac"] = d["P1"].map(faculty)
    d["U1_home"] = d["U1"].eq(S.HOME_UNIVERSITY)
    d["U2_home"] = d["U2"].eq(S.HOME_UNIVERSITY)
    d["any_decl"] = d[["P1", "P2", "P3", "U1", "U2"]].notna().any(axis=1)
    g = d.groupby(S.STUDENT)
    last = {k: g[k].last() for k in ["P1", "P2", "P3"]}  # last non-missing declared value

    f = pd.DataFrame(
        {
            "n_contacts": g.size(),
            "n_activities": g["is_act"].sum(),
            "n_calls": g["is_call"].sum(),
            "n_reached": g["is_reached"].sum(),
            "n_no_answer": g["is_no_answer"].sum(),
            "n_wrong_number": g["is_wrong"].sum(),
            "n_activities_distinct": d[d["is_act"]].groupby(S.STUDENT)[S.ACTIVITY].nunique(),
            "n_p1_distinct": g["P1"].nunique(),
            "n_p1_faculty_distinct": g["P1_fac"].nunique(),
            "n_u1_distinct": g["U1"].nunique(),
            "ever_u1_home": g["U1_home"].max(),
            "ever_u2_home": g["U2_home"].max(),
            "abroad": d["UX"].notna().groupby(d[S.STUDENT]).max(),
            "any_declared": g["any_decl"].max(),
            "p1_known": last["P1"].notna(),
        }
    )
    for k in ["P1", "P2", "P3"]:
        f[f"{k.lower()}_last_home"] = last[k].map(active).eq("Y")
    f["n_home_choices"] = f[["p1_last_home", "p2_last_home", "p3_last_home"]].sum(axis=1)
    last_fac = g["P1_fac"].last()
    for i, fac in enumerate(faculties):
        f[f"p1_faculty_{i}"] = last_fac.eq(fac)
    school = g[S.SCHOOL].last()
    f["school_size"] = school.map(d.groupby(S.SCHOOL)[S.STUDENT].nunique())
    f["n_activities_distinct"] = f["n_activities_distinct"].fillna(0)
    f["days_since_last"] = (cutoff - g["DATE"].max()).dt.days.clip(lower=0)
    f["tenure_days"] = (cutoff - g["DATE"].min()).dt.days.clip(lower=0)
    f["response_rate"] = f["n_reached"] / f["n_calls"].where(f["n_calls"] > 0)
    f["share_activities"] = f["n_activities"] / f["n_contacts"]

    X = f[cols].astype(float)
    meta = pd.DataFrame({S.SCHOOL: school})
    return X, meta
