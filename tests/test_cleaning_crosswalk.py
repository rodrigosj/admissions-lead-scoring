import numpy as np
import pandas as pd
import pytest

from admissions_scoring import schema as S
from admissions_scoring.cleaning import norm, student_table
from admissions_scoring.crosswalk import build_crosswalk

CATALOG = pd.DataFrame(
    {
        S.PROGRAM: ["Computer Science", "Civil Engineering", "Electronic Engineering", "Old Program"],
        S.FACULTY: ["Engineering"] * 4,
        S.ACTIVE: ["Y", "Y", "Y", "N"],
    }
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("  Ingeniería   Civil ", "INGENIERIA CIVIL"),
        ("marketing & advertising", "MARKETING ADVERTISING"),
        ("", np.nan),
        (None, np.nan),
    ],
)
def test_norm(raw, expected):
    out = norm(raw)
    assert (pd.isna(out) and pd.isna(expected)) or out == expected


def test_crosswalk_precedence_and_review():
    values = pd.Series(
        ["COMPUTER SCIENCE", "SYSTEMS", "CIVIL ENGINERING", "MEDICINE", "ENGINEERING", "OLD PROGRAM"]
    )
    xw = build_crosswalk(values, CATALOG, aliases={"SYSTEMS": "COMPUTER SCIENCE"}, manual={"MEDICINE": None})
    assert xw.loc["COMPUTER SCIENCE", "status"] == "EXACT"
    assert xw.loc["SYSTEMS", ["status", "canon"]].tolist() == ["ALIAS", "COMPUTER SCIENCE"]
    assert xw.loc["CIVIL ENGINERING", ["status", "canon"]].tolist() == ["FUZZY", "CIVIL ENGINEERING"]
    assert xw.loc["MEDICINE", "status"] == "OUTSIDE"
    # "ENGINEERING" is equally close to two programs: it must not be guessed
    assert xw.loc["ENGINEERING", "status"] == "REVIEW"
    assert xw.loc["OLD PROGRAM", "active"] == "N"


def test_crosswalk_rejects_unknown_targets():
    with pytest.raises(ValueError, match="not in the catalog"):
        build_crosswalk(pd.Series(["X"]), CATALOG, aliases={"X": "ASTROPHYSICS"})


def test_target_is_entry_the_year_after_graduation():
    ev = pd.DataFrame(
        {
            S.STUDENT: ["a", "a", "b", "c"],
            "DATE": pd.to_datetime(["2024-03-01", "2024-05-01", "2024-04-01", "2024-04-01"]),
            "GRAD": [2024.0] * 4,
            S.SCHOOL: ["s1", "s1", "s2", "s2"],
            "ENTRY_YEAR": [2025.0, 2025.0, 2026.0, np.nan],
        }
    )
    st = student_table(ev)
    assert st["y"].to_dict() == {"a": 1, "b": 0, "c": 0}
    assert st["y_any"].to_dict() == {"a": 1, "b": 1, "c": 0}
