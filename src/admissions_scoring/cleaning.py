"""Text normalization, event cleaning and the student-level target."""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

from . import schema as S

NON_INFORMATIVE = {"NOT SURE", "NONE", "OTHER", "DOES NOT KNOW", "NO ANSWER", "N A"}
KNOWN_OUTCOMES = {"REACHED", "NO ANSWER", "WRONG NUMBER"}


def norm(value: object) -> object:
    """Upper-case, strip accents and punctuation, collapse spaces. Missing stays missing."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return np.nan
    s = "".join(c for c in unicodedata.normalize("NFKD", str(value)) if not unicodedata.combining(c))
    s = re.sub(r"[^A-Z0-9 ]", " ", s.upper())
    s = re.sub(r"\s+", " ", s).strip()
    return s or np.nan


def clean_events(raw: pd.DataFrame) -> pd.DataFrame:
    """Add normalized working columns. The raw columns are kept untouched."""
    missing = set(S.RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"raw data is missing columns: {sorted(missing)}")
    df = raw.copy()
    df["DATE"] = pd.to_datetime(df[S.DATE], errors="coerce")
    df["GRAD"] = pd.to_numeric(df[S.GRAD_YEAR], errors="coerce").astype("float64")
    entry = df[S.ENROLLMENT_ID].astype("string").str.extract(r"^(\d{4})")[0]
    df["ENTRY_YEAR"] = pd.to_numeric(entry, errors="coerce").astype("float64")
    df.loc[~df["ENTRY_YEAR"].between(1990, 2100), "ENTRY_YEAR"] = np.nan
    df["TYPE"] = df[S.CONTACT_TYPE].map(norm)
    outcome = df[S.CALL_OUTCOME].map(norm)
    df["OUTCOME"] = outcome.where(outcome.isna() | outcome.isin(KNOWN_OUTCOMES), "OTHER")
    for col, new in zip(S.PROGRAM_CHOICES, ["P1", "P2", "P3"], strict=True):
        v = df[col].map(norm)
        df[new] = v.where(~v.isin(NON_INFORMATIVE))
    for col, new in zip(S.UNIVERSITY_CHOICES, ["U1", "U2"], strict=True):
        df[new] = df[col].map(norm)
    df["UX"] = df[S.ABROAD].map(norm)
    n_bad = int(df["DATE"].isna().sum())
    if n_bad:
        df = df[df["DATE"].notna()]
    return df


def student_table(events: pd.DataFrame) -> pd.DataFrame:
    """One row per student with the target.

    y = 1 if the student enrolls the year right after graduating. Enrollment fields are
    used here and nowhere else.
    """
    g = events.sort_values("DATE").groupby(S.STUDENT)
    st = g.agg(GRAD=("GRAD", "last"), SCHOOL=(S.SCHOOL, "last"), ENTRY_YEAR=("ENTRY_YEAR", "min"))
    st["y"] = (st["ENTRY_YEAR"] == st["GRAD"] + 1).astype(int)
    st["y_any"] = st["ENTRY_YEAR"].notna().astype(int)
    return st
