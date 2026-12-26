"""The committed sample in examples/ must be exactly what the generator produces today."""

from pathlib import Path

from admissions_scoring import synthetic
from admissions_scoring.config import Config


def test_examples_are_up_to_date(tmp_path):
    cfg = Config.load("configs/default.yaml")
    synthetic.write_examples(cfg, tmp_path)
    for name in ["sample_events.csv", "catalog.csv"]:
        committed = (Path("examples") / name).read_text(encoding="utf-8")
        assert (tmp_path / name).read_text(encoding="utf-8") == committed, (
            f"examples/{name} is stale: run `admissions-scoring sample`"
        )
