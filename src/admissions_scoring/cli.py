"""Command line entry point: ``admissions-scoring {generate,backtest,score}``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from . import pipeline, report, synthetic
from . import schema as S
from .config import Config

log = logging.getLogger("admissions_scoring")
HEADLINE = ["average_precision", "auc", "precision@20%", "lift@20%", "recall@20%"]


def _load(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    events = pd.read_csv(
        data_dir / "events.csv.gz",
        parse_dates=[S.DATE],
        dtype={S.ENROLLMENT_ID: "string", S.ENROLLED_PROGRAM: "string"},
    )
    catalog = pd.read_csv(data_dir / "catalog.csv.gz")
    return events, catalog


def cmd_generate(cfg: Config, args: argparse.Namespace) -> None:
    events, catalog = synthetic.generate(cfg)
    args.data.mkdir(parents=True, exist_ok=True)
    events.to_csv(args.data / "events.csv.gz", index=False)
    catalog.to_csv(args.data / "catalog.csv.gz", index=False)
    log.info(
        "wrote %s events for %s students to %s",
        f"{len(events):,}",
        f"{events[S.STUDENT].nunique():,}",
        args.data,
    )


EXAMPLES = Path("examples")


def cmd_sample(cfg: Config, args: argparse.Namespace) -> None:
    """Write a small, browsable sample of the synthetic data to examples/."""
    smp = synthetic.write_examples(cfg, EXAMPLES)
    log.info("wrote %s contacts of %s students to %s", len(smp), smp[S.STUDENT].nunique(), EXAMPLES)


def cmd_backtest(cfg: Config, args: argparse.Namespace) -> None:
    raw, catalog = _load(args.data)
    prep = pipeline.prepare(cfg, raw, catalog)
    review = prep.crosswalk[prep.crosswalk["status"] == "REVIEW"]
    log.info("crosswalk: %s", prep.crosswalk["status"].value_counts().to_dict())
    folds = []
    for t in cfg.evaluation.test_cohorts:
        log.info("backtest: test cohort %s", t)
        folds.append(pipeline.backtest_fold(cfg, prep, t))
    leak = None
    if not args.skip_leakage_check:
        leak = pipeline.leakage_demo(cfg, raw, catalog, folds[-1].test_cohort, folds[-1].selection.best)
    args.out.mkdir(parents=True, exist_ok=True)
    review.to_csv(args.out / "crosswalk_review.csv")
    path = report.write_backtest(args.out, folds, leak, HEADLINE)
    print(path.read_text(encoding="utf-8"))


def cmd_score(cfg: Config, args: argparse.Namespace) -> None:
    raw, catalog = _load(args.data)
    prep = pipeline.prepare(cfg, raw, catalog)
    res = pipeline.score_open_cohort(cfg, prep)
    calls = pipeline.prioritize(res.scores, cfg.prioritization.weekly_capacity, cfg.prioritization.band_cuts)
    args.out.mkdir(parents=True, exist_ok=True)
    calls.rename_axis(S.STUDENT).to_csv(args.out / f"call_list_{cfg.cohorts.score}.csv")
    log.info(
        "model %s scored %s students; expected enrollments %.0f",
        res.selection.best.name,
        f"{len(calls):,}",
        calls["probability"].sum(),
    )
    for k in (500, 1000, 2000):
        if k <= len(calls):
            log.info(
                "top %s calls capture %.0f%% of expected enrollments",
                k,
                100 * calls["share_of_expected"].iloc[k - 1],
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="admissions-scoring", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate", help="write a synthetic contact log")
    bt = sub.add_parser("backtest", help="temporal backtest with bootstrap intervals")
    bt.add_argument("--skip-leakage-check", action="store_true")
    sub.add_parser("score", help="score the open cohort and write a call list")
    sub.add_parser("sample", help="write a small browsable sample to examples/")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    cfg = Config.load(args.config)
    commands = {"generate": cmd_generate, "backtest": cmd_backtest, "score": cmd_score, "sample": cmd_sample}
    commands[args.command](cfg, args)


if __name__ == "__main__":
    main()
