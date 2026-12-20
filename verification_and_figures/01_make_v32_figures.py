#!/usr/bin/env python3
"""Paper 1 v3.2_npjdm: render all 8 publication figures (Figs 1-6 + Figs S1-S2)
strictly from `manuscript/v3.2_npjdm/data/v32_master_bundle.json` and canonical
v3.2 case-level ledgers.
Usage: .venv/bin/python -B 01_make_v32_figures.py [fig1 fig2 ... figS2]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from v32_figs_part1 import build_fig1, build_fig2, build_fig3  # noqa: E402
from v32_figs_part2 import build_fig4, build_fig5, build_fig6  # noqa: E402
from v32_figs_part3_supp import build_figS1, build_figS2  # noqa: E402

BUNDLE_PATH = (Path(__file__).resolve().parent / "data" / "v32_master_bundle.json")

BUILDERS = {
    "fig1": (build_fig1, "Fig1_five_country_design_and_transfer"),
    "fig2": (build_fig2, "Fig2_birads_granularity_and_tiebreaking"),
    "fig3": (build_fig3, "Fig3_cross_cohort_architecture_and_ladder"),
    "fig4": (build_fig4, "Fig4_fixed_masking_ui_flips_datasetid"),
    "fig5": (build_fig5, "Fig5_dual_operating_points_and_roi"),
    "fig6": (build_fig6, "Fig6_model_calibration_and_incremental_dca"),
    "figS1": (build_figS1, "FigS1_authentic_breast_median_cases"),
    "figS2": (build_figS2, "FigS2_multisource_aggregation_matrix"),
}


def main(argv: list[str]) -> int:
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    targets = argv or list(BUILDERS)
    for t in targets:
        fn, stem = BUILDERS[t]
        fn(bundle)
        print(f"  [OK] {stem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
