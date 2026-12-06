"""Command-line entry point: run any stage, or the whole pipeline, with ``python -m devsurvey``.

Examples
--------
    python -m devsurvey list                 # show the stages and what each produces
    python -m devsurvey prepare              # clean the raw CSV and seal the test split
    python -m devsurvey eda selection        # run several stages in order
    python -m devsurvey all                  # the full pipeline, in dependency order
    python -m devsurvey figures              # re-draw the model-comparison figures from saved tables
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    """One step of the pipeline: where its entry point lives and what it produces."""

    name: str
    module: str
    function: str
    produces: str


STAGES = [
    Stage("prepare", "devsurvey.pipeline", "prepare", "clean data, audit trail, sealed train/test split"),
    Stage("eda", "devsurvey.eda", "run", "exploratory figures and headline numbers"),
    Stage("selection", "devsurvey.selection", "run", "non-response model, IPW estimate, sensitivity bounds"),
    Stage("causal", "devsurvey.causal", "run", "adjusted effects, E-values, heterogeneity, negative controls"),
    Stage("segments", "devsurvey.segments", "run", "respondent archetypes and their sentiment"),
    Stage("compare", "devsurvey.compare", "run", "10 algorithms, ordinal study, feature ablations (5x2 CV)"),
    Stage("tune", "devsurvey.tune", "run", "Bayesian tuning and nested-CV optimism estimate"),
    Stage("final", "devsurvey.final", "run", "sealed test evaluation, calibration, subgroups"),
    Stage("interpret", "devsurvey.interpret", "run", "SHAP, partial dependence, interactions"),
    Stage("report", "devsurvey.report", "run", "one-slide PDF and the web report, from the saved results"),
    Stage("paper", "devsurvey.paper", "run", "paper and slide deck (PDF), from the saved results"),
]
BY_NAME = {s.name: s for s in STAGES}


def run_stage(stage: Stage) -> None:
    """Import a stage lazily (so `list` is instant and heavy libraries load only when needed) and run it."""
    print(f"\n=== {stage.name}: {stage.produces}", flush=True)
    started = time.perf_counter()
    result = getattr(importlib.import_module(stage.module), stage.function)()
    print(f"--- {stage.name} finished in {time.perf_counter() - started:.0f}s: {result}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="devsurvey", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("stages", nargs="+", help="stage names, 'all', 'list' or 'figures'")
    args = parser.parse_args(argv)

    if args.stages == ["list"]:
        width = max(len(s.name) for s in STAGES)
        for stage in STAGES:
            print(f"{stage.name:<{width}}  {stage.produces}")
        return 0
    if args.stages == ["figures"]:
        compare = importlib.import_module("devsurvey.compare")
        print(f"redrew {len(compare.render_figures())} model-comparison figures")
        return 0

    names = [s.name for s in STAGES] if args.stages == ["all"] else args.stages
    unknown = [n for n in names if n not in BY_NAME]
    if unknown:
        parser.error(f"unknown stage(s): {', '.join(unknown)}. Try `python -m devsurvey list`.")
    for name in names:
        run_stage(BY_NAME[name])
    return 0


if __name__ == "__main__":
    sys.exit(main())
