"""
Run the entire Hospital Operations & Revenue Risk Intelligence Platform end-to-end,
phase by phase, in dependency order.

Usage:
  python run_all.py            # run every phase
  python run_all.py 3 4        # run only phases 3 and 4

Each phase writes its artifacts into its own <phaseN_*>/outputs/ folder.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# (phase number, script to execute)
PHASES = {
    1: "phase1_sql_analytics/build_database.py",
    2: "phase2_eda/eda.py",
    3: "phase3_model_development/train_models.py",
    4: "phase4_evaluation_explainability/evaluate.py",
    5: "phase5_deployment_api/test_api.py",          # offline tests exercise the API
    6: "phase6_monitoring_governance/monitoring.py",
    7: "phase7_executive_presentation/generate_presentation_assets.py",
}


def main(argv: list[str]) -> None:
    wanted = [int(a) for a in argv] if argv else sorted(PHASES)
    for n in wanted:
        script = PHASES[n]
        print(f"\n{'='*70}\n# PHASE {n}: {script}\n{'='*70}")
        runpy.run_path(str(ROOT / script), run_name="__main__")
    print("\nAll requested phases completed.")


if __name__ == "__main__":
    main(sys.argv[1:])
