import importlib.util
import json
from pathlib import Path

import numpy as np

from decentralized_wb.distributions import DiscreteMeasure


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_baseline_script():
    module_path = PROJECT_ROOT / "scripts" / "run_decentralized_baseline_comparison.py"
    spec = importlib.util.spec_from_file_location("sinkhorn_audit_baseline", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ours_sinkhorn_run_exposes_machine_readable_solver_audit():
    baseline = _load_baseline_script()
    measures = [
        DiscreteMeasure(
            support=np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64),
            weights=np.array([0.5, 0.5], dtype=np.float64),
        ),
        DiscreteMeasure(
            support=np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64),
            weights=np.array([0.5, 0.5], dtype=np.float64),
        ),
    ]

    result = baseline._run_ours_itg(
        measures=measures,
        fixed_support=np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64),
        mixing_matrix=np.full((2, 2), 0.5, dtype=np.float64),
        rounds=1,
        num_atoms=2,
        eta=0.5,
        solver="sinkhorn",
        initialization={"method": "fixed_support_grid"},
        evaluation_measures=measures,
        evaluation_solver="emd",
        sinkhorn_reg=0.1,
        num_workers=2,
    )

    audit = result.extra["ot_solver_audit"]
    json.dumps(audit, allow_nan=False)
    assert result.extra["solver"] == "sinkhorn"
    assert result.extra["allow_emd_fallback"] is False
    update_audit = audit["scopes"]["update_local_ot"]
    diagnostic_audit = audit["scopes"]["round_diagnostic"]
    evaluation_audit = audit["scopes"]["exact_emd_evaluation"]
    assert update_audit["solver_requested"] == {"emd": 0, "sinkhorn": 2}
    assert update_audit["effective_solver"] == {"emd": 0, "sinkhorn": 2}
    assert update_audit["effective_solver_status"] == "sinkhorn"
    assert update_audit["converged_count"] == update_audit["sinkhorn_calls"] == 2
    assert update_audit["nonconverged_count"] == 0
    assert update_audit["fallback_count"] == 0
    assert diagnostic_audit["solver_requested"] == {"emd": 0, "sinkhorn": 2}
    assert evaluation_audit["solver_requested"] == {"emd": 2, "sinkhorn": 0}
    assert evaluation_audit["effective_solver_status"] == "emd"
    cumulative = result.trajectory["cumulative_runtime_seconds"]
    assert len(cumulative) == result.extra["completed_rounds"] == 1
    assert 0.0 < cumulative[-1] <= result.runtime["total_seconds"]
