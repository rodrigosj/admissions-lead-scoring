"""Map free-text program names to the official catalog.

Order of precedence: manual decision > exact match > alias > fuzzy match that is
unambiguous. Anything else is flagged REVIEW for a human instead of being guessed.
"""

from __future__ import annotations

import pandas as pd
from rapidfuzz import fuzz, process

from . import schema as S
from .cleaning import norm


def build_crosswalk(
    values: pd.Series,
    catalog: pd.DataFrame,
    aliases: dict[str, str] | None = None,
    manual: dict[str, str | None] | None = None,
    min_score: float = 92,
    min_margin: float = 8,
) -> pd.DataFrame:
    """Return one row per distinct normalized value with status, canonical program, faculty and active flag.

    ``aliases`` and ``manual`` map normalized values to normalized catalog names. In
    ``manual`` a value of ``None`` means "a program the university does not offer".
    """
    aliases = {norm(k): norm(v) for k, v in (aliases or {}).items()}
    manual = {norm(k): (norm(v) if v else None) for k, v in (manual or {}).items()}
    cat = catalog.assign(_n=catalog[S.PROGRAM].map(norm)).set_index("_n")
    info = cat[[S.FACULTY, S.ACTIVE]].to_dict("index")
    names = list(info)
    for target in [*aliases.values(), *(v for v in manual.values() if v)]:
        if target not in info:
            raise ValueError(f"crosswalk target '{target}' is not in the catalog")

    rows = []
    for value, n_rows in values.dropna().value_counts().items():
        cand = process.extract(value, names, scorer=fuzz.WRatio, limit=2)
        s1 = cand[0][1] if cand else 0
        s2 = cand[1][1] if len(cand) > 1 else 0
        if value in manual:
            canon = manual[value]
            status = "MANUAL" if canon else "OUTSIDE"
        elif value in info:
            canon, status = value, "EXACT"
        elif value in aliases:
            canon, status = aliases[value], "ALIAS"
        elif s1 >= min_score and s1 - s2 >= min_margin:
            canon, status = cand[0][0], "FUZZY"
        else:
            canon, status = None, "REVIEW"
        i = info.get(canon, {})
        rows.append(
            {
                "value": value,
                "n_rows": int(n_rows),
                "status": status,
                "canon": canon,
                "faculty": i.get(S.FACULTY),
                "active": i.get(S.ACTIVE),
                "best_match": cand[0][0] if cand else None,
                "best_score": round(s1),
                "second_score": round(s2),
            }
        )
    cols = ["n_rows", "status", "canon", "faculty", "active", "best_match", "best_score", "second_score"]
    if not rows:
        return pd.DataFrame(columns=cols).rename_axis("value")
    return pd.DataFrame(rows).set_index("value")[cols]
