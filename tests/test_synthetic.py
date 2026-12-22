import pandas as pd

from admissions_scoring import schema as S
from admissions_scoring import synthetic
from admissions_scoring.cleaning import clean_events, student_table

from .conftest import small_config


def test_schema_and_cohorts(cfg, generated):
    events, catalog = generated
    assert list(events.columns) == S.RAW_COLUMNS
    assert set(events[S.GRAD_YEAR]) == {*cfg.cohorts.labeled, cfg.cohorts.score}
    assert set(catalog[S.ACTIVE]) == {"Y", "N"}


def test_deterministic_given_seed(cfg, generated):
    again, _ = synthetic.generate(cfg)
    pd.testing.assert_frame_equal(generated[0], again)
    other, _ = synthetic.generate(small_config(seed=cfg.synthetic.seed + 1))
    assert not other.equals(generated[0])


def test_prevalence_close_to_config(cfg, generated):
    st = student_table(clean_events(generated[0]))
    rate = st[st["GRAD"].isin(cfg.cohorts.labeled)]["y"].mean()
    assert abs(rate - cfg.synthetic.base_rate) < 0.02


def test_open_cohort_has_no_outcome_and_no_future(cfg, generated):
    events, _ = generated
    open_rows = events[events[S.GRAD_YEAR] == cfg.cohorts.score]
    assert open_rows[S.ENROLLMENT_ID].isna().all()
    assert (open_rows[S.DATE] <= cfg.cohorts.cutoff(cfg.cohorts.score)).all()


def test_only_synthetic_vocabulary(generated):
    events, _ = generated
    universities = set(events[S.UNIVERSITY_CHOICES].stack().dropna())
    assert universities <= {S.HOME_UNIVERSITY, *synthetic.COMPETITORS}
    assert events[S.SCHOOL].str.fullmatch(r"SCH\d{4}").all()
    assert events[S.STUDENT].str.fullmatch(r"S\d{6}").all()
