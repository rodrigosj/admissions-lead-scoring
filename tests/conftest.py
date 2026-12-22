import copy

import pytest
import yaml

from admissions_scoring import pipeline, synthetic
from admissions_scoring.config import Config

with open("configs/default.yaml", encoding="utf-8") as fh:
    DEFAULT = yaml.safe_load(fh)


def small_config(**synthetic_overrides) -> Config:
    d = copy.deepcopy(DEFAULT)
    d["synthetic"].update({"students_per_cohort": 1500, "n_schools": 50, **synthetic_overrides})
    d["evaluation"]["n_bootstrap"] = 60
    d["models"] = {
        "logit": {"C": [0.1, 1.0]},
        "hgb": [{"max_depth": 3, "learning_rate": 0.1, "max_iter": 60}],
    }
    return Config.from_dict(d)


@pytest.fixture(scope="session")
def cfg() -> Config:
    return small_config()


@pytest.fixture(scope="session")
def generated(cfg):
    return synthetic.generate(cfg)


@pytest.fixture(scope="session")
def prepared(cfg, generated):
    events, catalog = generated
    return pipeline.prepare(cfg, events, catalog)
