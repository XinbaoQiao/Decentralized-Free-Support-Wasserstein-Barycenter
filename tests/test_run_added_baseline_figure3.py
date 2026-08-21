import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_added_baseline_figure3.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("run_added_baseline_figure3", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _trajectory(a2dwb: bool) -> dict:
    payload = {
        "rounds": list(range(501)),
        "objective_values": [1.0 / (index + 1) for index in range(501)],
        "consensus_residual": [0.0] * 501,
        "weight_update_residual": [0.0] * 501,
        "cumulative_runtime_seconds": [float(index) for index in range(501)],
        "cumulative_compute_cost_entries": [30 + 20 * index for index in range(501)],
        "cumulative_communication_scalars": [6 * index for index in range(501)],
        "cumulative_directed_messages": [2 * index for index in range(501)],
        "cumulative_node_activations": [2 * index for index in range(501)],
    }
    if a2dwb:
        payload["cumulative_compute_cost_entries"] = [20 + 20 * index for index in range(501)]
        payload["cumulative_communication_scalars"] = [6 + 6 * index for index in range(501)]
        payload["cumulative_directed_messages"] = [2 + 2 * index for index in range(501)]
        payload["cumulative_broadcasts"] = [2 + 2 * index for index in range(501)]
        payload["cumulative_stochastic_samples"] = [2 * index for index in range(501)]
    else:
        payload["cumulative_active_broadcasts"] = [2 * index for index in range(501)]
        payload["cumulative_outer_event_directed_messages"] = [
            2 * index for index in range(501)
        ]
    return payload


def _state_audit(module) -> dict:
    checkpoints = [
        {
            "round": index,
            "theta": 1.0,
            "max_abs_u": float(index),
            "max_abs_theta_squared_v": float(index),
            "max_abs_omega": float(index),
            "max_abs_delta": float(index),
            "max_abs_centered_dual": float(index),
            # The legacy componentwise condition proxy is retained as telemetry
            # and may be large when one softmax dual coordinate crosses zero.
            "max_cancellation_ratio": 1.0e12 if index == 500 else float(index),
            "max_centered_normwise_condition_proxy": float(index),
            "max_expression_relative_error": (
                module.A2DWB_MAX_EXPRESSION_RELATIVE_ERROR
                if index == 500
                else 0.0
            ),
            "max_softmax_input_reconstruction_error": (
                module.A2DWB_MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
                if index == 500
                else 0.0
            ),
            "max_primal_weight_l1_reconstruction_error": (
                module.A2DWB_MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
                if index == 500
                else 0.0
            ),
            "max_simplex_sum_error": (
                module.A2DWB_MAX_SIMPLEX_SUM_ERROR if index == 500 else 0.0
            ),
            "min_primal_weight": (
                module.A2DWB_MIN_PRIMAL_WEIGHT if index == 500 else 0.0
            ),
            "max_effective_step_coefficient": float(index),
        }
        for index in range(501)
    ]
    return {
        "protocol": module.A2DWB_NUMERICAL_AUDIT_PROTOCOL,
        "raw_state_nonfinite_count": 0,
        "simplex_fallback_count": 0,
        "limits": {
            "max_expression_relative_error": (
                module.A2DWB_MAX_EXPRESSION_RELATIVE_ERROR
            ),
            "max_softmax_input_reconstruction_error": (
                module.A2DWB_MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
            ),
            "max_primal_weight_l1_reconstruction_error": (
                module.A2DWB_MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
            ),
        },
        "binding_metrics": [
            "max_expression_relative_error",
            "max_softmax_input_reconstruction_error",
            "max_primal_weight_l1_reconstruction_error",
        ],
        "passes_numerical_audit": True,
        "reference_precision": {
            "dtype": "longdouble",
            "bits": 64,
            "eps": 1.0842021724855044e-19,
            "float64_bits": 53,
        },
        "activation_summary": {
            "activation_count": 500 * 1024,
            "max_centered_normwise_condition_proxy": 500.0,
            "max_expression_relative_error": (
                module.A2DWB_MAX_EXPRESSION_RELATIVE_ERROR
            ),
            "max_softmax_input_reconstruction_error": (
                module.A2DWB_MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
            ),
            "max_primal_weight_l1_reconstruction_error": (
                module.A2DWB_MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
            ),
            "max_cancellation_ratio": 1.0e12,
        },
        "checkpoints": checkpoints,
        "max_simplex_sum_error": module.A2DWB_MAX_SIMPLEX_SUM_ERROR,
        "min_primal_weight": module.A2DWB_MIN_PRIMAL_WEIGHT,
        "max_cancellation_ratio": 1.0e12,
        "max_centered_normwise_condition_proxy": 500.0,
        "max_expression_relative_error": module.A2DWB_MAX_EXPRESSION_RELATIVE_ERROR,
        "max_softmax_input_reconstruction_error": (
            module.A2DWB_MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
        ),
        "max_primal_weight_l1_reconstruction_error": (
            module.A2DWB_MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
        ),
        "state_decomposition_condition_proxy": {
            "metric": "max_cancellation_ratio",
            "binding": False,
            "max": 1.0e12,
        },
    }


def _metrics(module, *, seed: int = 3407, cap_hit_rate: float = 0.01) -> dict:
    common_extra = {
        "claim_tier": "controlled-baseline",
        "readout_type": "offline_network_mean",
        "centralized_at_evaluation": True,
        "requested_rounds": 500,
        "completed_rounds": 500,
    }
    baheri = {
        "method_id": module.BAHERI_ID,
        "objective": {"source": "emd"},
        "trajectory": _trajectory(False),
        "communication": {
            "node_activations": 1000,
            "active_broadcasts": 1000,
            "outer_event_directed_messages": 1000,
            "directed_messages": 1000,
            "communication_scalars": 3000,
        },
        "computation": {
            "training_cost_entries": 5020,
            "objective_cost_entries": 5010,
            "histogram_projection_cost_entries": 10,
            "kernel_initialization_cost_entries": 10,
            "objective_cost_entries_per_evaluation": 10,
        },
        "extra": {
            **common_extra,
            "initialization_equations": {"u": "ones", "s": "log(K.T @ u)", "z": "s", "s_last": "s"},
            "cap_hit_rate": cap_hit_rate,
        },
    }
    a2dwb = {
        "method_id": module.A2DWB_ID,
        "objective": {"source": "emd"},
        "trajectory": _trajectory(True),
        "communication": {
            "node_activations": 1000,
            "broadcasts": 1002,
            "directed_messages": 1002,
            "communication_scalars": 3006,
            "initialization_broadcasts": 2,
            "initialization_directed_messages": 2,
            "initialization_communication_scalars": 6,
        },
        "computation": {
            "training_cost_entries": 5010,
            "objective_cost_entries": 5010,
            "initial_cache_cost_entries": 10,
            "objective_cost_entries_per_evaluation": 10,
            "stochastic_samples": 1000,
        },
        "extra": {
            **common_extra,
            "numerical_audit_protocol": module.A2DWB_NUMERICAL_AUDIT_PROTOCOL,
            "state_audit": _state_audit(module),
            "training_only_gamma_qualification": {"artifact_sha256": "a" * 64},
        },
    }
    return {
        "resolved_config": {
            "seed": seed,
            "measure_setting": {
                "data_seed": seed,
                "train_sample_seed": seed + 1,
                "eval_sample_seed": seed + 2,
            },
            "graph": {"seed": seed + 20},
        },
        "thread_environment": module.THREAD_ENV,
        "runs": [baheri, a2dwb],
    }


def _qualification_artifact(config: dict, tmp_path: Path) -> dict:
    runner = _load_module()._load_runner_module()
    resolved = runner._resolve_config(config)
    dataset = runner._build_kroshnin_dataset(resolved)
    support = runner.regular_grid_support(
        dataset.metadata["domain"],
        tuple(resolved["fixed_support"]["grid_shape"]),
    )
    adjacency = runner.build_graph_topology(
        int(dataset.metadata["num_agents"]),
        str(resolved["graph"]["topology"]),
        grid_shape=runner.optional_grid_shape(
            resolved["graph"].get("grid_shape"),
            name="graph.grid_shape",
        ),
        edge_prob=resolved["graph"].get("edge_prob"),
        geometric_radius=resolved["graph"].get("geometric_radius"),
        seed=int(resolved["graph"]["seed"]),
    )
    a2dwb = config["baselines"]["zhang_2023_a2dwb"]
    gamma = float(a2dwb["gamma"])
    legacy_passed_gates = {
        key: True for key in runner.LEGACY_EXPECTED_GATE_KEYS
    }
    current_passed_gates = {key: True for key in runner.EXPECTED_GATE_KEYS}
    common_frozen = {
        "config_seed": config["seed_sweep"]["seeds"][0],
        "num_nodes": config["measure_setting"]["num_measures"],
        "data_seed": config["seed_sweep"]["seeds"][0],
        "train_sample_seed": config["seed_sweep"]["seeds"][0] + 1,
        "graph_seed": config["seed_sweep"]["seeds"][0] + 20,
        "beta": a2dwb["beta"],
        "batch_size": a2dwb["batch_size"],
        "activation_schedule": a2dwb["activation_schedule"],
        "theta_initialization": a2dwb["theta_initialization"],
        "training_measures_sha256": runner._measure_collection_sha256(dataset.train_measures),
        "fixed_support_sha256": runner._array_sha256(support),
        "adjacency_sha256": runner._array_sha256(adjacency),
    }
    screening_frozen = {**common_frozen, "stage": "screening", "sweeps": 20}
    screening = {
        "stage": "screening",
        "holdout_eval_measures_accessed": False,
        "eligible_gammas": [gamma],
        "candidates": [
            {
                "gamma": gamma,
                "eligible": True,
                "gate_results": legacy_passed_gates,
                "completed_sweeps": 20,
            }
        ],
        "frozen_inputs": screening_frozen,
        "frozen_inputs_sha256": runner._canonical_sha256(screening_frozen),
    }
    screening_path = tmp_path / "screening.json"
    screening_path.write_text(json.dumps(screening), encoding="utf-8")
    ranking_frozen = {
        **common_frozen,
        "stage": "ranking",
        "sweeps": 50,
        "parent_artifact": str(screening_path),
        "parent_artifact_sha256": runner._file_sha256(screening_path),
    }
    ranking = {
        "stage": "ranking",
        "holdout_eval_measures_accessed": False,
        "provisional_selected_gamma": gamma,
        "eligible_gammas": [gamma],
        "candidates": [
            {
                "gamma": gamma,
                "eligible": True,
                "gate_results": legacy_passed_gates,
                "completed_sweeps": 50,
            }
        ],
        "selected_candidate": {
            "gamma": gamma,
            "eligible": True,
            "gate_results": legacy_passed_gates,
            "completed_sweeps": 50,
        },
        "frozen_inputs": ranking_frozen,
        "frozen_inputs_sha256": runner._canonical_sha256(ranking_frozen),
    }
    ranking_path = tmp_path / "ranking.json"
    ranking_path.write_text(json.dumps(ranking), encoding="utf-8")
    failed_source_contract_sha256 = (
        runner.LEGACY_FAILED_SOURCE_CONTRACT_SHA256
    )
    failed_manifest_path = runner.LEGACY_FAILED_FORMAL_MANIFEST.resolve()
    numerical_audit_thresholds = runner._numerical_audit_thresholds()
    reference_info = runner.np.finfo(runner.np.longdouble)
    reference_precision = {
        "dtype": "longdouble",
        "bits": int(reference_info.nmant + 1),
        "eps": float(reference_info.eps),
        "float64_bits": 53,
    }
    failed_formal_evidence = {
        "artifact": str(failed_manifest_path),
        "artifact_sha256": runner.LEGACY_FAILED_FORMAL_MANIFEST_SHA256,
        "source_contract_sha256": failed_source_contract_sha256,
        "legacy_qualification_sha256": runner.LEGACY_QUALIFICATION_SHA256,
        "failed_seeds": list(runner.EXPECTED_FAILED_FORMAL_SEEDS),
        "legacy_failure_gate": "cancellation_ratio_bounded",
        "legacy_metrics_reused_as_pass_evidence": False,
    }
    frozen = {
        **common_frozen,
        "config_seed": config["seed_sweep"]["seeds"][0],
        "algorithm_rng_seed": config["seed_sweep"]["seeds"][0] + 105,
        "support_shape": list(support.shape),
        "train_measure_sizes": [int(item.size) for item in dataset.train_measures],
        "graph_topology": config["graph"]["topology"],
        "stage": "qualification",
        "sweeps": 500,
        "gamma_candidates": [gamma],
        "parent_artifact": str(ranking_path),
        "parent_artifact_sha256": runner._file_sha256(ranking_path),
        "numerical_audit_protocol": runner.NUMERICAL_AUDIT_PROTOCOL,
        "numerical_audit_thresholds": numerical_audit_thresholds,
        "reference_precision": reference_precision,
        "post_formal_amendment": runner.POST_FORMAL_AMENDMENT,
        "post_formal_evidence_accessed": True,
        "holdout_used_for_hyperparameter_selection": False,
        "failed_formal_manifest": str(failed_manifest_path),
        "failed_formal_manifest_sha256": runner._file_sha256(
            failed_manifest_path
        ),
        "failed_formal_source_contract_sha256": (
            failed_source_contract_sha256
        ),
        "failed_formal_legacy_qualification_sha256": (
            runner.LEGACY_QUALIFICATION_SHA256
        ),
        "implementation_sources_sha256": {
            "calibration_script": runner._file_sha256(
                PROJECT_ROOT / "scripts" / "calibrate_zhang2023_a2dwb.py"
            ),
            "a2dwb_implementation": runner._file_sha256(
                PROJECT_ROOT / "src" / "decentralized_wb" / "baselines" / "zhang2023.py"
            )
        },
    }
    return {
        "stage": "qualification",
        "holdout_eval_measures_accessed": False,
        "post_formal_evidence_accessed": True,
        "holdout_used_for_hyperparameter_selection": False,
        "gate_schema": "a2dwb_training_qualification_gate_v2",
        "numerical_audit_protocol": runner.NUMERICAL_AUDIT_PROTOCOL,
        "numerical_audit_thresholds": numerical_audit_thresholds,
        "reference_precision": reference_precision,
        "post_formal_amendment": runner.POST_FORMAL_AMENDMENT,
        "failed_formal_manifest": failed_formal_evidence,
        "qualified_gamma": gamma,
        "selected_candidate": {
            "gamma": gamma,
            "eligible": True,
            "gate_results": current_passed_gates,
            "completed_sweeps": 500,
            "numerical_audit_protocol": runner.NUMERICAL_AUDIT_PROTOCOL,
            "numerical_audit_limits": numerical_audit_thresholds,
            "reference_precision": reference_precision,
            **{key: 0.0 for key in numerical_audit_thresholds},
        },
        "frozen_inputs": frozen,
        "frozen_inputs_sha256": runner._canonical_sha256(frozen),
    }


def test_validator_accepts_strict_two_method_artifact(tmp_path):
    module = _load_module()
    path = tmp_path / module.METRICS_FILENAME
    path.write_text(json.dumps(_metrics(module)), encoding="utf-8")

    evidence = module.validate_metrics(path, expected_seed=3407)

    assert evidence["status"] == "passed"
    assert evidence["method_ids"] == sorted(module.EXPECTED_METHODS)
    assert evidence["qualification_sha256"] == "a" * 64
    a2dwb_evidence = next(
        item for item in evidence["runs"] if item["method_id"] == module.A2DWB_ID
    )
    assert (
        a2dwb_evidence["max_simplex_sum_error"]
        == module.A2DWB_MAX_SIMPLEX_SUM_ERROR
    )
    assert a2dwb_evidence["min_primal_weight"] == module.A2DWB_MIN_PRIMAL_WEIGHT
    assert a2dwb_evidence["max_cancellation_ratio"] == 1.0e12
    assert (
        a2dwb_evidence["max_expression_relative_error"]
        == module.A2DWB_MAX_EXPRESSION_RELATIVE_ERROR
    )
    assert (
        a2dwb_evidence["max_softmax_input_reconstruction_error"]
        == module.A2DWB_MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
    )
    assert (
        a2dwb_evidence["max_primal_weight_l1_reconstruction_error"]
        == module.A2DWB_MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
    )


@pytest.mark.parametrize("failure", ["missing_cumulative", "cap_hit_rate"])
def test_validator_fails_closed_on_missing_audit_or_cap_excess(tmp_path, failure):
    module = _load_module()
    metrics = _metrics(module, cap_hit_rate=0.051 if failure == "cap_hit_rate" else 0.01)
    if failure == "missing_cumulative":
        del metrics["runs"][0]["trajectory"]["cumulative_runtime_seconds"]
    path = tmp_path / module.METRICS_FILENAME
    path.write_text(json.dumps(metrics), encoding="utf-8")

    with pytest.raises(module.ExperimentContractError):
        module.validate_metrics(path, expected_seed=3407)


@pytest.mark.parametrize("method_id", ["baheri", "a2dwb"])
@pytest.mark.parametrize(
    "field",
    [
        "cumulative_runtime_seconds",
        "cumulative_compute_cost_entries",
        "cumulative_communication_scalars",
        "cumulative_directed_messages",
        "cumulative_node_activations",
    ],
)
def test_validator_fails_closed_when_common_cumulative_field_is_missing(
    tmp_path,
    method_id,
    field,
):
    module = _load_module()
    metrics = _metrics(module)
    run_index = 0 if method_id == "baheri" else 1
    del metrics["runs"][run_index]["trajectory"][field]
    path = tmp_path / module.METRICS_FILENAME
    path.write_text(json.dumps(metrics), encoding="utf-8")

    with pytest.raises(module.ExperimentContractError, match=field):
        module.validate_metrics(path, expected_seed=3407)


@pytest.mark.parametrize(
    ("run_index", "field"),
    [
        (0, "cumulative_active_broadcasts"),
        (0, "cumulative_outer_event_directed_messages"),
        (1, "cumulative_broadcasts"),
        (1, "cumulative_stochastic_samples"),
    ],
)
def test_validator_fails_closed_when_method_specific_cumulative_field_is_missing(
    tmp_path,
    run_index,
    field,
):
    module = _load_module()
    metrics = _metrics(module)
    del metrics["runs"][run_index]["trajectory"][field]
    path = tmp_path / module.METRICS_FILENAME
    path.write_text(json.dumps(metrics), encoding="utf-8")

    with pytest.raises(module.ExperimentContractError, match=field):
        module.validate_metrics(path, expected_seed=3407)


@pytest.mark.parametrize("run_index", [0, 1])
def test_validator_fails_closed_on_each_cumulative_terminal_tamper(tmp_path, run_index):
    module = _load_module()
    for field in module.REQUIRED_CUMULATIVE_FIELDS[
        module.BAHERI_ID if run_index == 0 else module.A2DWB_ID
    ]:
        if field == "cumulative_runtime_seconds":
            continue
        metrics = _metrics(module)
        metrics["runs"][run_index]["trajectory"][field][-1] += 1
        path = tmp_path / f"{run_index}_{field}.json"
        path.write_text(json.dumps(metrics), encoding="utf-8")
        with pytest.raises(module.ExperimentContractError, match=field):
            module.validate_metrics(path, expected_seed=3407)


def test_validator_enforces_native_round_zero_resource_semantics(tmp_path):
    module = _load_module()
    metrics = _metrics(module)
    metrics["runs"][0]["trajectory"]["cumulative_directed_messages"][0] = 1
    path = tmp_path / "baheri_round_zero.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(module.ExperimentContractError, match="native round 0"):
        module.validate_metrics(path, expected_seed=3407)

    metrics = _metrics(module)
    metrics["runs"][1]["trajectory"]["cumulative_directed_messages"][0] = 0
    path = tmp_path / "a2dwb_round_zero.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(module.ExperimentContractError, match="round 0"):
        module.validate_metrics(path, expected_seed=3407)


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("max_simplex_sum_error", 1.0001e-10),
        ("min_primal_weight", -1.0001e-12),
        (
            "max_expression_relative_error",
            1.0001 * (32.0 * (3.0 * 2.0**-53 / (1.0 - 3.0 * 2.0**-53))),
        ),
        ("max_softmax_input_reconstruction_error", 1.0001e-12),
        ("max_primal_weight_l1_reconstruction_error", 1.0001e-10),
    ],
)
def test_validator_rejects_a2dwb_state_audit_above_safety_boundary(
    tmp_path,
    field,
    invalid_value,
):
    module = _load_module()
    metrics = _metrics(module)
    state_audit = metrics["runs"][1]["extra"]["state_audit"]
    state_audit[field] = invalid_value
    state_audit["checkpoints"][-1][field] = invalid_value
    path = tmp_path / f"{field}_excess.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")

    with pytest.raises(module.ExperimentContractError, match=field):
        module.validate_metrics(path, expected_seed=3407)


@pytest.mark.parametrize(
    "field",
    [
        "max_simplex_sum_error",
        "min_primal_weight",
        "max_cancellation_ratio",
        "max_centered_normwise_condition_proxy",
        "max_expression_relative_error",
        "max_softmax_input_reconstruction_error",
        "max_primal_weight_l1_reconstruction_error",
    ],
)
def test_validator_rejects_missing_a2dwb_state_audit_boundary_field(
    tmp_path,
    field,
):
    module = _load_module()
    metrics = _metrics(module)
    del metrics["runs"][1]["extra"]["state_audit"][field]
    path = tmp_path / f"{field}_missing.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")

    with pytest.raises(module.ExperimentContractError, match=field):
        module.validate_metrics(path, expected_seed=3407)


def test_validator_rejects_incomplete_or_misaligned_a2dwb_state_checkpoints(tmp_path):
    module = _load_module()
    metrics = _metrics(module)
    metrics["runs"][1]["extra"]["state_audit"]["checkpoints"].pop()
    path = tmp_path / "short_checkpoints.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(module.ExperimentContractError, match="exactly 501"):
        module.validate_metrics(path, expected_seed=3407)

    metrics = _metrics(module)
    metrics["runs"][1]["extra"]["state_audit"]["checkpoints"][250]["round"] = 249
    path = tmp_path / "misaligned_checkpoints.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(module.ExperimentContractError, match="exactly 0..500"):
        module.validate_metrics(path, expected_seed=3407)


def test_validator_rejects_missing_or_nonfinite_a2dwb_checkpoint_value(tmp_path):
    module = _load_module()
    metrics = _metrics(module)
    del metrics["runs"][1]["extra"]["state_audit"]["checkpoints"][250]["max_abs_omega"]
    path = tmp_path / "missing_checkpoint_value.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(module.ExperimentContractError, match="max_abs_omega"):
        module.validate_metrics(path, expected_seed=3407)

    metrics = _metrics(module)
    metrics["runs"][1]["extra"]["state_audit"]["checkpoints"][250][
        "max_abs_omega"
    ] = float("inf")
    path = tmp_path / "nonfinite_checkpoint_value.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(module.ExperimentContractError, match="non-finite|max_abs_omega"):
        module.validate_metrics(path, expected_seed=3407)


@pytest.mark.parametrize("tamper", ["missing", "nonfinite", "above_checkpoint"])
def test_validator_requires_activation_primal_reconstruction_coverage(
    tmp_path,
    tamper,
):
    module = _load_module()
    metrics = _metrics(module)
    activation_summary = metrics["runs"][1]["extra"]["state_audit"][
        "activation_summary"
    ]
    field = "max_primal_weight_l1_reconstruction_error"
    if tamper == "missing":
        del activation_summary[field]
    elif tamper == "nonfinite":
        activation_summary[field] = float("inf")
    else:
        activation_summary[field] = (
            1.01 * module.A2DWB_MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
        )
    path = tmp_path / f"activation_primal_{tamper}.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")

    with pytest.raises(module.ExperimentContractError, match=field):
        module.validate_metrics(path, expected_seed=3407)


def test_protocol_v2_defaults_and_targets_cannot_touch_legacy_evidence(tmp_path):
    module = _load_module()

    assert module.OUTPUT_ROOT.name == "formal"
    assert module.OUTPUT_ROOT.parents[1].name == "tmp"
    assert module.MANIFEST == module.OUTPUT_ROOT / "manifest.json"
    assert module.OUTPUT_ROOT.parent != module.LEGACY_FORMAL_ROOT.parent

    with pytest.raises(module.ExperimentContractError, match="immutable legacy"):
        module._assert_fresh_protocol_v2_targets(
            output_root=module.LEGACY_FORMAL_ROOT,
            manifest_path=tmp_path / "manifest.json",
        )
    with pytest.raises(module.ExperimentContractError, match="immutable legacy"):
        module._assert_fresh_protocol_v2_targets(
            output_root=tmp_path / "formal_protocol_v2",
            manifest_path=module.LEGACY_FORMAL_MANIFEST,
        )
    with pytest.raises(module.ExperimentContractError, match="immutable legacy"):
        module._assert_fresh_protocol_v2_targets(
            output_root=tmp_path / "formal_protocol_v2",
            manifest_path=module.LEGACY_FORMAL_ROOT / "protocol_v2_manifest.json",
        )


def test_protocol_v2_targets_must_not_preexist(tmp_path):
    module = _load_module()
    output_root = tmp_path / "formal_protocol_v2"
    output_root.mkdir()
    with pytest.raises(module.ExperimentContractError, match="output root already exists"):
        module._assert_fresh_protocol_v2_targets(
            output_root=output_root,
            manifest_path=tmp_path / "new_manifest.json",
        )

    fresh_output_root = tmp_path / "fresh_formal_protocol_v2"
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(module.ExperimentContractError, match="manifest already exists"):
        module._assert_fresh_protocol_v2_targets(
            output_root=fresh_output_root,
            manifest_path=manifest_path,
        )


def test_failed_qualification_preflight_leaves_no_output_root(
    tmp_path,
    monkeypatch,
):
    module = _load_module()
    config_path = tmp_path / "formal.yaml"
    config_path.write_text("seed: 3407\n", encoding="utf-8")
    output_root = tmp_path / "formal_protocol_v2"
    manifest_path = output_root / "manifest.json"

    def reject_qualification(_path):
        raise module.ExperimentContractError("qualification rejected")

    monkeypatch.setattr(module, "qualification_gate", reject_qualification)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--config",
            str(config_path),
            "--output-root",
            str(output_root),
            "--manifest",
            str(manifest_path),
        ],
    )

    with pytest.raises(module.ExperimentContractError, match="qualification rejected"):
        module.main()

    assert not output_root.exists()
    assert not manifest_path.exists()


def test_dry_run_is_qualification_gated_and_builds_five_cpu_only_jobs(tmp_path):
    module = _load_module()
    config = yaml.safe_load(
        (
            PROJECT_ROOT / "configs" / "decentralized_baseline_added_algorithms_1024.yaml"
        ).read_text(encoding="utf-8")
    )
    qualification_path = tmp_path / "qualification.json"
    qualification_path.write_text(
        json.dumps(_qualification_artifact(config, tmp_path)),
        encoding="utf-8",
    )
    config["baselines"]["zhang_2023_a2dwb"]["gamma_qualification_artifact"] = str(qualification_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output_root = tmp_path / "formal"
    manifest_path = tmp_path / "manifest.json"

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--config",
            str(config_path),
            "--output-root",
            str(output_root),
            "--manifest",
            str(manifest_path),
            "--max-parallel",
            "3",
            "--dry-run",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["dry_run"] is True
    assert manifest["max_parallel"] == 3
    assert manifest["thread_environment"]["CUDA_VISIBLE_DEVICES"] == ""
    source_contract = manifest["source_contract"]
    assert source_contract["schema"] == "figure3_added_baselines_source_contract_v1"
    assert len(source_contract["files"]) == 5
    assert {item["role"] for item in source_contract["files"]} == {
        "formal_config",
        "baseline_runner",
        "orchestrator",
        "baheri2025",
        "zhang2023",
    }
    assert all(item["size_bytes"] > 0 for item in source_contract["files"])
    assert all(module._is_sha256(item["sha256"]) for item in source_contract["files"])
    assert module._is_sha256(source_contract["canonical_sha256"])
    assert source_contract["post_run_verification"]["status"] == "not_run_dry_run"
    assert len(manifest["jobs"]) == 5
    assert [job["seed"] for job in manifest["jobs"]] == [3407, 3419, 3431, 3443, 3457]
    assert all(job["validation"]["status"] == "dry_run" for job in manifest["jobs"])
    assert all(
        job["metrics_path"].endswith(
            f"seed_{job['seed']}/run/{module.METRICS_FILENAME}"
        )
        for job in manifest["jobs"]
    )
    assert all("graph.seed=" in " ".join(job["command"]) for job in manifest["jobs"])
    assert all(
        job["validation"]["source_contract_sha256"]
        == source_contract["canonical_sha256"]
        for job in manifest["jobs"]
    )


def test_source_contract_is_reproducible_and_detects_source_tampering(tmp_path):
    module = _load_module()
    config_path = tmp_path / "formal.yaml"
    config_path.write_text("seed: 3407\n", encoding="utf-8")
    source_paths = {}
    for role in ("baseline_runner", "orchestrator", "baheri2025", "zhang2023"):
        path = tmp_path / f"{role}.py"
        path.write_text(f"# {role}\n", encoding="utf-8")
        source_paths[role] = path

    frozen = module._build_source_contract(
        config_path,
        source_paths=source_paths,
    )
    repeated = module._build_source_contract(
        config_path,
        source_paths=source_paths,
    )

    assert repeated == frozen
    assert module._verify_source_contract(
        frozen,
        config_path,
        source_paths=source_paths,
    )["status"] == "passed"
    source_paths["baheri2025"].write_text("# baheri2025\n# tampered\n", encoding="utf-8")
    verification = module._verify_source_contract(
        frozen,
        config_path,
        source_paths=source_paths,
    )
    assert verification["status"] == "failed"
    assert verification["expected_canonical_sha256"] == frozen["canonical_sha256"]
    assert verification["observed_canonical_sha256"] != frozen["canonical_sha256"]


def test_non_dry_manifest_fails_when_source_contract_changes(
    tmp_path,
    monkeypatch,
):
    module = _load_module()
    initial = {
        "schema": "figure3_added_baselines_source_contract_v1",
        "files": [],
        "canonical_sha256": "1" * 64,
    }
    changed = {
        "schema": "figure3_added_baselines_source_contract_v1",
        "files": [],
        "canonical_sha256": "2" * 64,
    }
    contracts = iter((initial, changed))
    monkeypatch.setattr(
        module,
        "_build_source_contract",
        lambda *_args, **_kwargs: next(contracts),
    )
    monkeypatch.setattr(
        module,
        "qualification_gate",
        lambda _path: {"artifact_sha256": "a" * 64},
    )
    monkeypatch.setattr(module, "build_jobs", lambda **_kwargs: [])
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--config",
            str(tmp_path / "formal.yaml"),
            "--output-root",
            str(tmp_path / "formal"),
            "--manifest",
            str(manifest_path),
        ],
    )

    assert module.main() == 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verification = manifest["source_contract"]["post_run_verification"]
    assert verification["status"] == "failed"
    assert verification["expected_canonical_sha256"] == "1" * 64
    assert verification["observed_canonical_sha256"] == "2" * 64


def test_legacy_fake_qualification_with_wrong_algorithm_seed_fails_closed(tmp_path):
    module = _load_module()
    config = yaml.safe_load(
        (
            PROJECT_ROOT / "configs" / "decentralized_baseline_added_algorithms_1024.yaml"
        ).read_text(encoding="utf-8")
    )
    artifact = _qualification_artifact(config, tmp_path)
    artifact["frozen_inputs"]["algorithm_rng_seed"] = 999
    artifact["frozen_inputs_sha256"] = module._load_runner_module()._canonical_sha256(
        artifact["frozen_inputs"]
    )
    qualification_path = tmp_path / "qualification.json"
    qualification_path.write_text(json.dumps(artifact), encoding="utf-8")
    config["baselines"]["zhang_2023_a2dwb"]["gamma_qualification_artifact"] = str(
        qualification_path
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(module.ExperimentContractError, match="algorithm RNG seed mismatch"):
        module.qualification_gate(config_path)


def test_qualification_binding_remains_valid_for_later_formal_seed(tmp_path):
    module = _load_module()
    runner = module._load_runner_module()
    config = yaml.safe_load(
        (
            PROJECT_ROOT / "configs" / "decentralized_baseline_added_algorithms_1024.yaml"
        ).read_text(encoding="utf-8")
    )
    qualification_path = tmp_path / "qualification.json"
    qualification_path.write_text(
        json.dumps(_qualification_artifact(config, tmp_path)),
        encoding="utf-8",
    )
    config["seed"] = 3419
    config["measure_setting"]["data_seed"] = 3419
    config["measure_setting"]["train_sample_seed"] = 3420
    config["measure_setting"]["eval_sample_seed"] = 3421
    config["graph"]["seed"] = 3439
    baseline = dict(config["baselines"]["zhang_2023_a2dwb"])

    evidence = runner._validate_a2dwb_training_qualification(
        config=config,
        baseline_config=baseline,
        required=bool(baseline.pop("require_training_qualification")),
        artifact_value=str(qualification_path),
    )

    assert evidence["calibration_config_seed"] == 3407
    assert evidence["artifact_sha256"] == runner._file_sha256(qualification_path)
    assert (
        evidence["failed_formal_manifest_sha256"]
        == runner.LEGACY_FAILED_FORMAL_MANIFEST_SHA256
    )
    assert (
        evidence["failed_formal_source_contract_sha256"]
        == runner.LEGACY_FAILED_SOURCE_CONTRACT_SHA256
    )
    assert (
        evidence["failed_formal_legacy_qualification_sha256"]
        == runner.LEGACY_QUALIFICATION_SHA256
    )


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("calibration_script", "implementation SHA256 mismatch"),
        ("qualification_missing_gate", "selected candidate gate schema or result mismatch"),
        ("ranking_extra_gate", "ranking selected candidate gate schema or result mismatch"),
        ("ranking_gate", "ranking selected candidate gate schema or result mismatch"),
        ("screening_gate", "screening candidate gate schema or result mismatch"),
        ("screening_activation", "screening frozen activation_schedule differs"),
        ("baseline_activation", "activation schedule mismatch"),
        ("ranking_frozen", "ranking frozen beta differs"),
    ],
)
def test_qualification_semantic_tampering_fails_after_chain_is_resigned(
    tmp_path,
    tamper,
    message,
):
    module = _load_module()
    runner = module._load_runner_module()
    config = yaml.safe_load(
        (
            PROJECT_ROOT / "configs" / "decentralized_baseline_added_algorithms_1024.yaml"
        ).read_text(encoding="utf-8")
    )
    artifact = _qualification_artifact(config, tmp_path)
    screening_path = tmp_path / "screening.json"
    ranking_path = tmp_path / "ranking.json"
    screening = json.loads(screening_path.read_text(encoding="utf-8"))
    ranking = json.loads(ranking_path.read_text(encoding="utf-8"))

    if tamper == "calibration_script":
        artifact["frozen_inputs"]["implementation_sources_sha256"][
            "calibration_script"
        ] = "0" * 64
    elif tamper == "qualification_missing_gate":
        artifact["selected_candidate"]["gate_results"].pop("strict_simplex_rows")
    elif tamper == "ranking_extra_gate":
        ranking["selected_candidate"]["gate_results"]["unregistered_gate"] = True
    elif tamper == "ranking_gate":
        ranking["selected_candidate"]["gate_results"]["completed_full_horizon"] = False
    elif tamper == "screening_gate":
        screening["candidates"][0]["gate_results"]["completed_full_horizon"] = False
    elif tamper == "screening_activation":
        screening["frozen_inputs"]["activation_schedule"] = "cyclic"
    elif tamper == "ranking_frozen":
        ranking["frozen_inputs"]["beta"] = 0.3

    if tamper in {"screening_gate", "screening_activation"}:
        screening["frozen_inputs_sha256"] = runner._canonical_sha256(
            screening["frozen_inputs"]
        )
        screening_path.write_text(json.dumps(screening), encoding="utf-8")
        ranking["frozen_inputs"]["parent_artifact_sha256"] = runner._file_sha256(
            screening_path
        )
    if tamper in {
        "ranking_extra_gate",
        "ranking_gate",
        "screening_gate",
        "screening_activation",
        "ranking_frozen",
    }:
        ranking["frozen_inputs_sha256"] = runner._canonical_sha256(
            ranking["frozen_inputs"]
        )
        ranking_path.write_text(json.dumps(ranking), encoding="utf-8")
        artifact["frozen_inputs"]["parent_artifact_sha256"] = runner._file_sha256(
            ranking_path
        )
    artifact["frozen_inputs_sha256"] = runner._canonical_sha256(
        artifact["frozen_inputs"]
    )
    qualification_path = tmp_path / "qualification.json"
    qualification_path.write_text(json.dumps(artifact), encoding="utf-8")
    config["baselines"]["zhang_2023_a2dwb"]["gamma_qualification_artifact"] = str(
        qualification_path
    )
    if tamper == "baseline_activation":
        config["baselines"]["zhang_2023_a2dwb"]["activation_schedule"] = "cyclic"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(module.ExperimentContractError, match=message):
        module.qualification_gate(config_path)
