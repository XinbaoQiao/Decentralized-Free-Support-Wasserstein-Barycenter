from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_pareto_frontiers import pareto_flags  # noqa: E402


def test_pareto_flags_minimize_all_cost_dimensions() -> None:
    rows = [
        {
            "objective": 1.0,
            "elapsed_seconds": 1.0,
            "communication_bytes": 10.0,
            "ot_entries": 10.0,
        },
        {
            "objective": 0.8,
            "elapsed_seconds": 2.0,
            "communication_bytes": 20.0,
            "ot_entries": 20.0,
        },
        {
            "objective": 1.2,
            "elapsed_seconds": 0.5,
            "communication_bytes": 5.0,
            "ot_entries": 5.0,
        },
        {
            "objective": 2.0,
            "elapsed_seconds": 3.0,
            "communication_bytes": 30.0,
            "ot_entries": 30.0,
        },
    ]
    assert pareto_flags(rows) == [True, True, True, False]


def test_pareto_flags_do_not_impute_missing_costs() -> None:
    rows = [
        {
            "objective": 0.5,
            "elapsed_seconds": 1.0,
            "communication_bytes": 1.0,
            "ot_entries": 1.0,
        },
        {
            "objective": 0.1,
            "elapsed_seconds": None,
            "communication_bytes": 0.5,
            "ot_entries": 0.5,
        },
    ]
    assert pareto_flags(rows) == [True, False]
