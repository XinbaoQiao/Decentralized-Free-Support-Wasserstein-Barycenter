import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = PROJECT_ROOT / "scripts" / "calibrate_zhang2023_a2dwb.py"
    spec = importlib.util.spec_from_file_location("calibrate_zhang2023_a2dwb", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_select_candidate_uses_training_tail_and_smaller_gamma_tie_break():
    module = _load_module()
    candidates = [
        {"gamma": 0.01, "eligible": True, "training_objective_tail5_mean": 0.100005},
        {"gamma": 0.001, "eligible": True, "training_objective_tail5_mean": 0.100000},
        {"gamma": 0.0001, "eligible": False, "training_objective_tail5_mean": 0.09},
    ]

    selected = module._select_candidate(candidates)

    assert selected["gamma"] == 0.001


def test_select_candidate_fails_closed_when_all_candidates_are_ineligible():
    module = _load_module()

    with pytest.raises(ValueError, match="no A2DWB gamma candidate"):
        module._select_candidate(
            [
                {
                    "gamma": 0.001,
                    "eligible": False,
                    "training_objective_tail5_mean": 0.1,
                }
            ]
        )


def test_candidate_record_reads_real_trajectory_keys_and_raw_state_audit():
    module = _load_module()
    objectives = np.linspace(1.0, 0.9, 11)
    residuals = np.linspace(0.2, 0.1, 11)
    updates = np.linspace(2.0e-6, 1.0e-6, 11)
    checkpoints = [
        {
            "max_abs_centered_dual": 1.0,
            "max_effective_step_coefficient": 0.01,
        }
        for _ in range(11)
    ]
    result = SimpleNamespace(
        trajectory={
            "objective_values": objectives.tolist(),
            "consensus_residual": residuals.tolist(),
            "weight_update_residual": updates.tolist(),
        },
        weights=np.array([0.4, 0.6]),
        runtime={"total_seconds": 1.0},
        extra={
            "completed_rounds": 10,
            "activation_order_summaries": [{"sha256": "a" * 64} for _ in range(10)],
            "state_audit": {
                "checkpoints": checkpoints,
                "raw_state_nonfinite_count": 0,
                "simplex_fallback_count": 0,
                "max_simplex_sum_error": 0.0,
                "min_primal_weight": 0.1,
                "max_cancellation_ratio": 2.0,
                "max_abs_centered_dual": 1.0,
            },
        },
    )

    record = module._candidate_record(gamma=0.001, result=result, expected_sweeps=10)

    assert record["eligible"] is True
    assert tuple(record["gate_results"]) == module.LEGACY_EXPECTED_GATE_KEYS
    assert record["failed_gates"] == []
    assert record["completed_sweeps"] == 10
    assert record["max_cancellation_ratio"] == 2.0

    result.trajectory["weight_update_residual"][-1] = 2.0e-4
    spiked = module._candidate_record(gamma=0.001, result=result, expected_sweeps=10)
    assert spiked["eligible"] is False
    assert spiked["gate_results"]["update_tail_absolute_bounded"] is False


@pytest.mark.parametrize(
    "error_field",
    [
        "max_expression_relative_error",
        "max_softmax_input_reconstruction_error",
        "max_primal_weight_l1_reconstruction_error",
    ],
)
def test_qualification_uses_direct_reconstruction_gate_and_ratio_is_telemetry(
    error_field,
):
    module = _load_module()
    limits = {
        "max_expression_relative_error": module.zhang2023.MAX_EXPRESSION_RELATIVE_ERROR,
        "max_softmax_input_reconstruction_error": (
            module.zhang2023.MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
        ),
        "max_primal_weight_l1_reconstruction_error": (
            module.zhang2023.MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
        ),
    }
    checkpoints = [
        {
            "max_abs_centered_dual": 1.0,
            "max_effective_step_coefficient": 0.01,
        }
        for _ in range(11)
    ]
    result = SimpleNamespace(
        trajectory={
            "objective_values": np.linspace(1.0, 0.9, 11).tolist(),
            "consensus_residual": np.linspace(0.2, 0.1, 11).tolist(),
            "weight_update_residual": np.linspace(2.0e-6, 1.0e-6, 11).tolist(),
        },
        weights=np.array([0.4, 0.6]),
        runtime={"total_seconds": 1.0},
        extra={
            "completed_rounds": 10,
            "activation_order_summaries": [{"sha256": "a" * 64} for _ in range(10)],
            "numerical_audit_protocol": module.NUMERICAL_AUDIT_PROTOCOL,
            "state_audit": {
                "protocol": module.NUMERICAL_AUDIT_PROTOCOL,
                "limits": limits,
                "reference_precision": {
                    "dtype": "longdouble",
                    "bits": 64,
                    "eps": float(np.finfo(np.longdouble).eps),
                    "float64_bits": 53,
                },
                "checkpoints": checkpoints,
                "raw_state_nonfinite_count": 0,
                "simplex_fallback_count": 0,
                "max_simplex_sum_error": 0.0,
                "min_primal_weight": 0.1,
                "max_cancellation_ratio": 1.0e30,
                "max_centered_normwise_condition_proxy": 1.0e6,
                "max_expression_relative_error": limits[
                    "max_expression_relative_error"
                ],
                "max_softmax_input_reconstruction_error": limits[
                    "max_softmax_input_reconstruction_error"
                ],
                "max_primal_weight_l1_reconstruction_error": limits[
                    "max_primal_weight_l1_reconstruction_error"
                ],
                "max_abs_centered_dual": 1.0,
            },
        },
    )

    record = module._candidate_record(
        gamma=0.01,
        result=result,
        expected_sweeps=10,
        gate_schema="current",
    )

    assert record["eligible"] is True
    assert tuple(record["gate_results"]) == module.CURRENT_EXPECTED_GATE_KEYS
    assert "cancellation_ratio_bounded" not in record["gate_results"]
    assert record["max_cancellation_ratio"] == 1.0e30

    result.extra["state_audit"][error_field] = 1.01 * limits[error_field]
    failed = module._candidate_record(
        gamma=0.01,
        result=result,
        expected_sweeps=10,
        gate_schema="current",
    )
    assert failed["eligible"] is False
    assert failed["failed_gates"] == ["softmax_reconstruction_error_bounded"]


def test_frozen_algorithm_contract_records_the_executed_a2dwb_modes():
    module = _load_module()

    assert module.FROZEN_ALGORITHM_CONTRACT == {
        "activation_schedule": "random_permutation_sweep",
        "theta_initialization": "inverse_num_nodes",
    }


def test_parent_artifacts_fix_the_stage_order_and_candidate_set(tmp_path):
    module = _load_module()
    passed_gates = {key: True for key in module.LEGACY_EXPECTED_GATE_KEYS}
    screening = tmp_path / "screening.json"
    frozen_inputs = {"stage": "screening", "sweeps": 20}
    screening_payload = {
        "stage": "screening",
        "holdout_eval_measures_accessed": False,
        "eligible_gammas": [0.001, 0.003, 0.01],
        "candidates": [
            {
                "gamma": gamma,
                "eligible": True,
                "gate_results": passed_gates,
            }
            for gamma in (0.001, 0.003, 0.01)
        ],
        "frozen_inputs": frozen_inputs,
        "frozen_inputs_sha256": module._canonical_sha256(frozen_inputs),
    }
    screening.write_text(
        json.dumps(screening_payload),
        encoding="utf-8",
    )

    payload = module._load_parent_artifact(
        screening,
        expected_stage="screening",
        gamma_candidates=(0.001, 0.003, 0.01),
    )

    assert payload["stage"] == "screening"
    with pytest.raises(ValueError, match="exactly equal"):
        module._load_parent_artifact(
            screening,
            expected_stage="screening",
            gamma_candidates=(0.001, 0.01),
        )

    tampered = json.loads(screening.read_text(encoding="utf-8"))
    tampered["candidates"][0]["gate_results"].pop("cancellation_ratio_bounded")
    tampered["candidates"][0]["gate_results"][
        "softmax_reconstruction_error_bounded"
    ] = True
    screening.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="legacy gate schema"):
        module._load_parent_artifact(
            screening,
            expected_stage="screening",
            gamma_candidates=(0.001, 0.003, 0.01),
        )


def _failed_formal_manifest() -> dict:
    source_sha = "a" * 64
    jobs = []
    for seed in (3407, 3419, 3431, 3443, 3457):
        validation = {"status": "passed", "source_contract_sha256": source_sha}
        if seed in (3431, 3457):
            validation = {
                "status": "failed",
                "source_contract_sha256": source_sha,
                "error": (
                    "A2DWB state_audit.max_cancellation_ratio must be at most "
                    "100000000.0"
                ),
            }
        jobs.append({"seed": seed, "returncode": 0, "validation": validation})
    return {
        "dry_run": False,
        "source_contract": {
            "canonical_sha256": source_sha,
            "post_run_verification": {
                "status": "passed",
                "expected_canonical_sha256": source_sha,
                "observed_canonical_sha256": source_sha,
            },
        },
        "jobs": jobs,
    }


def test_failed_formal_manifest_is_bound_only_as_legacy_failure_provenance(tmp_path):
    module = _load_module()
    evidence = module._validate_failed_formal_manifest(
        module.FAILED_FORMAL_MANIFEST
    )

    assert evidence["failed_seeds"] == [3431, 3457]
    assert evidence["legacy_failure_gate"] == "cancellation_ratio_bounded"
    assert evidence["legacy_metrics_reused_as_pass_evidence"] is False
    assert evidence["artifact_sha256"] == module.FAILED_FORMAL_MANIFEST_SHA256
    assert (
        evidence["source_contract_sha256"]
        == module.FAILED_FORMAL_SOURCE_CONTRACT_SHA256
    )
    assert (
        evidence["legacy_qualification_sha256"]
        == module.comparison.LEGACY_QUALIFICATION_SHA256
    )

    synthetic = tmp_path / "manifest.json"
    synthetic.write_text(json.dumps(_failed_formal_manifest()), encoding="utf-8")
    with pytest.raises(ValueError, match="pinned legacy artifact"):
        module._validate_failed_formal_manifest(synthetic)

    copied = tmp_path / "copied_legacy_manifest.json"
    copied.write_bytes(module.FAILED_FORMAL_MANIFEST.read_bytes())
    with pytest.raises(ValueError, match="pinned legacy artifact"):
        module._validate_failed_formal_manifest(copied)
