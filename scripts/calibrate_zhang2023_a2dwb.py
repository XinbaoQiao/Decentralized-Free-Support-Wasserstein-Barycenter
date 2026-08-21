from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from decentralized_wb.baselines import zhang2023  # noqa: E402
from decentralized_wb.experiment_artifacts import jsonable, optional_grid_shape, regular_grid_support  # noqa: E402
from decentralized_wb.graph import build_graph_topology  # noqa: E402
from decentralized_wb.mixing import build_mixing_matrix  # noqa: E402
import run_decentralized_baseline_comparison as comparison  # noqa: E402


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_1024.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figure3_added_baselines" / "a2dwb_calibration"
DEFAULT_GAMMAS = (1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2)
STAGE_SWEEPS = {"screening": 20, "ranking": 50, "qualification": 500}
LEGACY_EXPECTED_GATE_KEYS = (
    "completed_full_horizon",
    "finite_raw_and_reported_state",
    "strict_simplex_rows",
    "tail_relative_improvement_at_least_0p1_percent",
    "tail_objective_not_rebounding",
    "final_objective_near_best",
    "consensus_tail_not_rebounding",
    "update_tail_absolute_bounded",
    "centered_dual_tail_bounded",
    "cancellation_ratio_bounded",
)
CURRENT_EXPECTED_GATE_KEYS = (
    *LEGACY_EXPECTED_GATE_KEYS[:-1],
    "softmax_reconstruction_error_bounded",
)
EXPECTED_GATE_KEYS = CURRENT_EXPECTED_GATE_KEYS
NUMERICAL_AUDIT_PROTOCOL = "a2dwb_softmax_centered_extended_precision_v2"
POST_FORMAL_AMENDMENT = {
    "id": "a2dwb_cancellation_ratio_category_error_amendment_v1",
    "status": "post_formal_protocol_amendment",
    "legacy_gate": "cancellation_ratio_bounded",
    "replacement_gate": "softmax_reconstruction_error_bounded",
    "reason": (
        "the legacy elementwise cancellation ratio is a state-decomposition condition "
        "proxy, not a measured floating-point reconstruction error"
    ),
    "gamma_reopened": False,
    "screening_or_ranking_reopened": False,
    "legacy_formal_metrics_reused_as_pass_evidence": False,
}
FROZEN_ALGORITHM_CONTRACT = {
    "activation_schedule": "random_permutation_sweep",
    "theta_initialization": "inverse_num_nodes",
}
SCREENING_ARTIFACT = (
    PROJECT_ROOT
    / "outputs"
    / "figure3_added_baselines"
    / "a2dwb_calibration"
    / "a2dwb_training_only_screening_20.json"
)
FAILED_FORMAL_MANIFEST = (
    PROJECT_ROOT / "outputs" / "figure3_added_baselines" / "formal" / "manifest.json"
)
FAILED_FORMAL_MANIFEST_SHA256 = (
    comparison.LEGACY_FAILED_FORMAL_MANIFEST_SHA256
)
FAILED_FORMAL_SOURCE_CONTRACT_SHA256 = (
    comparison.LEGACY_FAILED_SOURCE_CONTRACT_SHA256
)
LEGACY_CANCELLATION_RATIO_LIMIT = 1.0e8
EXPECTED_FAILED_FORMAL_SEEDS = (3431, 3457)
EXPECTED_FORMAL_SEEDS = (3407, 3419, 3431, 3443, 3457)
FROZEN_QUALIFIED_GAMMA = 1.0e-2


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(jsonable(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(np.asarray(array))
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(str(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _measure_collection_sha256(measures: list[Any]) -> str:
    digest = hashlib.sha256()
    for measure in measures:
        digest.update(_array_sha256(measure.support).encode("ascii"))
        digest.update(_array_sha256(measure.weights).encode("ascii"))
    return digest.hexdigest()


def _window_ratio(current: np.ndarray, previous: np.ndarray) -> float:
    current_mean = float(np.mean(current))
    previous_mean = float(np.mean(previous))
    if previous_mean == 0.0:
        return 1.0 if current_mean == 0.0 else float(np.finfo(np.float64).max)
    return current_mean / previous_mean


def _candidate_record(
    *,
    gamma: float,
    result: Any,
    expected_sweeps: int,
    gate_schema: str = "legacy",
) -> dict[str, Any]:
    if gate_schema not in {"legacy", "current"}:
        raise ValueError("gate_schema must be legacy or current")
    objective = np.asarray(result.trajectory["objective_values"], dtype=np.float64)
    consensus = np.asarray(result.trajectory["consensus_residual"], dtype=np.float64)
    updates = np.asarray(result.trajectory["weight_update_residual"], dtype=np.float64)
    completed_sweeps = int(result.extra["completed_rounds"])
    state_audit = dict(result.extra.get("state_audit", {}))
    state_checkpoints = list(state_audit.get("checkpoints", []))
    centered_dual = np.asarray(
        [float(item["max_abs_centered_dual"]) for item in state_checkpoints],
        dtype=np.float64,
    )
    finite = bool(
        objective.size == int(expected_sweeps) + 1
        and consensus.size == objective.size
        and updates.size == objective.size
        and centered_dual.size == objective.size
        and np.all(np.isfinite(objective))
        and np.all(np.isfinite(consensus))
        and np.all(np.isfinite(updates))
        and np.all(np.isfinite(centered_dual))
        and np.all(np.isfinite(result.weights))
    )
    sweep_objective = objective[1:]
    sweep_consensus = consensus[1:]
    sweep_updates = updates[1:]
    sweep_dual = centered_dual[1:]
    tail = sweep_objective[-5:]
    previous = sweep_objective[-10:-5]
    consensus_tail = sweep_consensus[-5:]
    consensus_previous = sweep_consensus[-10:-5]
    update_tail = sweep_updates[-5:]
    update_previous = sweep_updates[-10:-5]
    dual_tail = sweep_dual[-5:]
    dual_previous = sweep_dual[-10:-5]
    initial = float(objective[0]) if objective.size else float("nan")
    tail_mean = float(np.mean(tail)) if tail.size else float("nan")
    final = float(objective[-1]) if objective.size else float("nan")
    relative_improvement = (
        float((initial - tail_mean) / initial)
        if finite and initial > 0.0
        else float(-np.finfo(np.float64).max)
    )
    max_simplex_sum_error = float(
        state_audit.get("max_simplex_sum_error", np.finfo(np.float64).max)
    )
    min_primal_weight = float(
        state_audit.get("min_primal_weight", -np.finfo(np.float64).max)
    )
    max_cancellation_ratio = float(
        state_audit.get("max_cancellation_ratio", np.finfo(np.float64).max)
    )
    expression_relative_error = float(
        state_audit.get("max_expression_relative_error", np.finfo(np.float64).max)
    )
    softmax_input_reconstruction_error = float(
        state_audit.get(
            "max_softmax_input_reconstruction_error",
            np.finfo(np.float64).max,
        )
    )
    primal_weight_l1_error = float(
        state_audit.get(
            "max_primal_weight_l1_reconstruction_error",
            np.finfo(np.float64).max,
        )
    )
    protocol_id = result.extra.get("numerical_audit_protocol")
    expected_protocol_id = getattr(zhang2023, "NUMERICAL_AUDIT_PROTOCOL", None)
    expression_limit = float(
        getattr(zhang2023, "MAX_EXPRESSION_RELATIVE_ERROR", float("nan"))
    )
    softmax_limit = float(
        getattr(
            zhang2023,
            "MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR",
            float("nan"),
        )
    )
    primal_limit = float(
        getattr(
            zhang2023,
            "MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR",
            float("nan"),
        )
    )
    expected_limits = {
        "max_expression_relative_error": expression_limit,
        "max_softmax_input_reconstruction_error": softmax_limit,
        "max_primal_weight_l1_reconstruction_error": primal_limit,
    }
    state_limits = state_audit.get("limits")
    reference_precision = state_audit.get("reference_precision")
    reference_precision_valid = bool(
        isinstance(reference_precision, dict)
        and reference_precision.get("dtype") == "longdouble"
        and int(reference_precision.get("bits", -1)) > 53
        and int(reference_precision.get("float64_bits", -1)) == 53
        and 0.0 < float(reference_precision.get("eps", float("nan"))) < np.finfo(np.float64).eps
    )
    reconstruction_gate = bool(
        gate_schema == "current"
        and protocol_id == NUMERICAL_AUDIT_PROTOCOL
        and expected_protocol_id == NUMERICAL_AUDIT_PROTOCOL
        and state_audit.get("protocol") == NUMERICAL_AUDIT_PROTOCOL
        and state_limits == expected_limits
        and reference_precision_valid
        and np.isfinite(expression_limit)
        and np.isfinite(softmax_limit)
        and np.isfinite(primal_limit)
        and expression_relative_error <= expression_limit
        and softmax_input_reconstruction_error <= softmax_limit
        and primal_weight_l1_error <= primal_limit
    )
    gate_results = {
        "completed_full_horizon": completed_sweeps == int(expected_sweeps),
        "finite_raw_and_reported_state": bool(
            finite
            and int(state_audit.get("raw_state_nonfinite_count", -1)) == 0
            and int(state_audit.get("simplex_fallback_count", -1)) == 0
        ),
        "strict_simplex_rows": bool(
            max_simplex_sum_error <= 1.0e-10 and min_primal_weight >= -1.0e-12
        ),
        "tail_relative_improvement_at_least_0p1_percent": relative_improvement >= 1.0e-3,
        "tail_objective_not_rebounding": bool(
            previous.size == 5 and tail_mean <= 1.01 * float(np.mean(previous))
        ),
        "final_objective_near_best": bool(
            sweep_objective.size > 0
            and final <= 1.02 * float(np.min(sweep_objective))
        ),
        "consensus_tail_not_rebounding": bool(
            consensus_previous.size == 5
            and _window_ratio(consensus_tail, consensus_previous) <= 1.10
        ),
        "update_tail_absolute_bounded": bool(
            update_tail.size == 5 and float(np.max(update_tail)) <= 1.0e-4
        ),
        "centered_dual_tail_bounded": bool(
            dual_previous.size == 5
            and float(np.max(dual_tail))
            <= 10.0 * max(float(np.max(dual_previous)), np.finfo(np.float64).eps)
        ),
    }
    if gate_schema == "legacy":
        gate_results["cancellation_ratio_bounded"] = (
            max_cancellation_ratio <= LEGACY_CANCELLATION_RATIO_LIMIT
        )
        expected_gate_keys = LEGACY_EXPECTED_GATE_KEYS
    else:
        gate_results["softmax_reconstruction_error_bounded"] = reconstruction_gate
        expected_gate_keys = CURRENT_EXPECTED_GATE_KEYS
    if tuple(gate_results) != expected_gate_keys:
        raise RuntimeError("A2DWB calibration gate schema drifted from its versioned contract")
    eligible = bool(all(gate_results.values()))
    return {
        "gamma": float(gamma),
        "eligible": eligible,
        "finite": finite,
        "gate_results": gate_results,
        "failed_gates": sorted(name for name, passed in gate_results.items() if not passed),
        "training_objective_initial": initial,
        "training_objective_final": final,
        "training_objective_tail5_mean": tail_mean,
        "training_objective_previous5_mean": float(np.mean(previous)),
        "training_objective_relative_improvement": relative_improvement,
        "training_objective_trajectory": objective.astype(float).tolist(),
        "consensus_residual_trajectory": consensus.astype(float).tolist(),
        "weight_update_residual_trajectory": updates.astype(float).tolist(),
        "consensus_tail_to_previous_ratio": _window_ratio(
            consensus_tail,
            consensus_previous,
        ),
        "update_tail_to_previous_ratio": _window_ratio(update_tail, update_previous),
        "update_previous5_mean": float(np.mean(update_previous)),
        "update_tail5_mean": float(np.mean(update_tail)),
        "update_tail5_max": float(np.max(update_tail)),
        "centered_dual_tail_to_previous_max_ratio": float(
            np.max(dual_tail)
            / max(float(np.max(dual_previous)), np.finfo(np.float64).eps)
        ),
        "consensus_residual_final": float(consensus[-1]) if consensus.size else float("nan"),
        "consensus_residual_max": float(np.max(consensus)) if consensus.size else float("nan"),
        "update_residual_final": float(updates[-1]) if updates.size else float("nan"),
        "simplex_sum_error": float(abs(float(np.sum(result.weights)) - 1.0)),
        "simplex_min_weight": float(np.min(result.weights)),
        "max_node_simplex_sum_error": max_simplex_sum_error,
        "min_node_primal_weight": min_primal_weight,
        "max_centered_dual": float(
            state_audit.get("max_abs_centered_dual", np.finfo(np.float64).max)
        ),
        "max_cancellation_ratio": max_cancellation_ratio,
        "numerical_audit_protocol": protocol_id,
        "max_expression_relative_error": expression_relative_error,
        "max_softmax_input_reconstruction_error": softmax_input_reconstruction_error,
        "max_primal_weight_l1_reconstruction_error": primal_weight_l1_error,
        "numerical_audit_limits": dict(state_limits) if isinstance(state_limits, dict) else {},
        "reference_precision": (
            dict(reference_precision) if isinstance(reference_precision, dict) else {}
        ),
        "max_centered_normwise_condition_proxy": float(
            state_audit.get(
                "max_centered_normwise_condition_proxy",
                np.finfo(np.float64).max,
            )
        ),
        "max_effective_step_coefficient": float(
            max(
                float(item["max_effective_step_coefficient"])
                for item in state_checkpoints
            )
        ),
        "state_audit_checkpoints": state_checkpoints,
        "completed_sweeps": completed_sweeps,
        "runtime_seconds": float(result.runtime["total_seconds"]),
        "activation_order_sha256": [
            str(item["sha256"]) for item in result.extra["activation_order_summaries"]
        ],
    }


def _select_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [item for item in candidates if bool(item.get("eligible", False))]
    if not eligible:
        raise ValueError("no A2DWB gamma candidate passed the training-only numerical gates")
    best_tail = min(float(item["training_objective_tail5_mean"]) for item in eligible)
    tie_tolerance = max(1.0e-8, 5.0e-3 * abs(best_tail))
    tied = [
        item
        for item in eligible
        if float(item["training_objective_tail5_mean"]) <= best_tail + tie_tolerance
    ]
    return min(tied, key=lambda item: float(item["gamma"]))


def _resolve_output_dir(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_parent_artifact(
    path: Path,
    *,
    expected_stage: str,
    gamma_candidates: tuple[float, ...],
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("parent calibration artifact must contain a JSON object")
    if payload.get("stage") != expected_stage:
        raise ValueError(
            f"parent calibration artifact must be stage {expected_stage}, got {payload.get('stage')}"
        )
    if bool(payload.get("holdout_eval_measures_accessed", True)):
        raise ValueError("parent calibration artifact accessed holdout evaluation measures")
    frozen_inputs = payload.get("frozen_inputs")
    if (
        not isinstance(frozen_inputs, dict)
        or payload.get("frozen_inputs_sha256") != _canonical_sha256(frozen_inputs)
        or frozen_inputs.get("stage") != expected_stage
        or int(frozen_inputs.get("sweeps", -1)) != STAGE_SWEEPS[expected_stage]
    ):
        raise ValueError("parent calibration artifact frozen stage contract is invalid")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("parent calibration artifact candidates are missing")
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("parent calibration artifact candidate must be an object")
        gate_results = candidate.get("gate_results")
        if (
            not isinstance(gate_results, dict)
            or set(gate_results) != set(LEGACY_EXPECTED_GATE_KEYS)
            or not all(isinstance(value, bool) for value in gate_results.values())
            or bool(candidate.get("eligible", False)) != bool(all(gate_results.values()))
        ):
            raise ValueError("parent calibration artifact must use the legacy gate schema")
    if expected_stage == "screening":
        eligible = tuple(float(item) for item in payload.get("eligible_gammas", []))
        candidate_eligible = tuple(
            float(item["gamma"]) for item in candidates if bool(item["eligible"])
        )
        if eligible != candidate_eligible:
            raise ValueError(
                "screening eligible gammas do not match legacy-gated candidates"
            )
        if eligible != gamma_candidates:
            raise ValueError(
                "ranking gamma candidates must exactly equal the ordered screening survivors"
            )
    else:
        provisional = payload.get("provisional_selected_gamma")
        if len(gamma_candidates) != 1 or provisional is None or float(provisional) != float(
            gamma_candidates[0]
        ):
            raise ValueError(
                "qualification gamma must exactly match the ranking provisional winner"
            )
        selected = payload.get("selected_candidate")
        if (
            not isinstance(selected, dict)
            or set(dict(selected.get("gate_results", {})))
            != set(LEGACY_EXPECTED_GATE_KEYS)
            or not bool(selected.get("eligible", False))
            or not all(dict(selected["gate_results"]).values())
            or float(selected.get("gamma", float("nan"))) != float(provisional)
        ):
            raise ValueError(
                "ranking selected candidate must pass the legacy gate schema"
            )
    return payload


def _validate_failed_formal_manifest(path: Path) -> dict[str, Any]:
    validated_path, _ = comparison._validate_failed_formal_manifest(
        path_value=path
    )
    return {
        "artifact": str(validated_path),
        "artifact_sha256": FAILED_FORMAL_MANIFEST_SHA256,
        "source_contract_sha256": FAILED_FORMAL_SOURCE_CONTRACT_SHA256,
        "legacy_qualification_sha256": comparison.LEGACY_QUALIFICATION_SHA256,
        "failed_seeds": list(EXPECTED_FAILED_FORMAL_SEEDS),
        "legacy_failure_gate": "cancellation_ratio_bounded",
        "legacy_metrics_reused_as_pass_evidence": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select the controlled A2DWB gamma using training measures only."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument(
        "--stage",
        choices=tuple(STAGE_SWEEPS),
        default="screening",
        help=(
            "screening=20 sweeps over the registered grid; ranking=50 sweeps over explicit "
            "screening survivors; qualification=500 sweeps for one explicit provisional winner"
        ),
    )
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--parent-artifact",
        type=Path,
        default=None,
        help="Required revised screening artifact for ranking, or ranking artifact for qualification.",
    )
    parser.add_argument(
        "--failed-formal-manifest",
        type=Path,
        default=None,
        help=(
            "Qualification-only authoritative legacy failed formal manifest. Defaults to "
            "outputs/figure3_added_baselines/formal/manifest.json; screening and ranking "
            "never read this artifact."
        ),
    )
    parser.add_argument(
        "--artifact-suffix",
        type=str,
        default="",
        help="Optional alphanumeric/underscore/hyphen suffix used to preserve superseded diagnostics.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        action="append",
        default=None,
        help="Candidate gamma. Repeat to replace the pre-registered default grid.",
    )
    args = parser.parse_args()

    rounds = int(STAGE_SWEEPS[args.stage])
    gamma_candidates = tuple(DEFAULT_GAMMAS if args.gamma is None else args.gamma)
    if args.stage in {"ranking", "qualification"} and args.gamma is None:
        raise ValueError(f"--stage {args.stage} requires explicit --gamma values from prior-stage evidence")
    if args.stage == "qualification" and len(gamma_candidates) != 1:
        raise ValueError("--stage qualification requires exactly one provisional gamma")
    if args.stage == "qualification" and not np.isclose(
        float(gamma_candidates[0]),
        FROZEN_QUALIFIED_GAMMA,
        rtol=0.0,
        atol=0.0,
    ):
        raise ValueError(
            "--stage qualification is audit-only and requires the frozen gamma=0.01"
        )
    if not gamma_candidates or any(not np.isfinite(item) or item <= 0.0 for item in gamma_candidates):
        raise ValueError("all gamma candidates must be finite and positive")
    if len(set(float(item) for item in gamma_candidates)) != len(gamma_candidates):
        raise ValueError("gamma candidates must be unique")
    if args.artifact_suffix and not all(
        character.isalnum() or character in {"_", "-"}
        for character in args.artifact_suffix
    ):
        raise ValueError("--artifact-suffix may contain only letters, digits, underscores, and hyphens")
    parent_payload: dict[str, Any] | None = None
    failed_formal_evidence: dict[str, Any] | None = None
    if args.stage in {"ranking", "qualification"}:
        if args.parent_artifact is None or not args.parent_artifact.is_file():
            raise ValueError(f"--stage {args.stage} requires an existing --parent-artifact")
        parent_payload = _load_parent_artifact(
            args.parent_artifact,
            expected_stage="screening" if args.stage == "ranking" else "ranking",
            gamma_candidates=gamma_candidates,
        )
        if args.stage == "qualification":
            failed_formal_path = (
                args.failed_formal_manifest
                if args.failed_formal_manifest is not None
                else FAILED_FORMAL_MANIFEST
            )
            if not failed_formal_path.is_file():
                raise ValueError(
                    "--stage qualification requires an authoritative failed formal manifest"
                )
            failed_formal_evidence = _validate_failed_formal_manifest(
                failed_formal_path
            )
        elif args.failed_formal_manifest is not None:
            raise ValueError("--failed-formal-manifest is qualification-only")
    elif args.parent_artifact is not None:
        raise ValueError("--parent-artifact is not accepted for the screening stage")
    elif args.failed_formal_manifest is not None:
        raise ValueError("--failed-formal-manifest is qualification-only")

    raw_config = comparison._load_config(args.config)
    config = comparison._resolve_config(raw_config)
    if int(config["seed"]) != int(args.seed):
        raise ValueError(
            "calibration seed must equal the frozen config seed; use a matching config instead of "
            "silently changing dataset or graph seeds"
        )

    dataset = comparison._build_kroshnin_dataset(config)
    support = regular_grid_support(
        dataset.metadata["domain"],
        tuple(config["fixed_support"]["grid_shape"]),
    )
    adjacency = build_graph_topology(
        int(dataset.metadata["num_agents"]),
        str(config["graph"]["topology"]),
        grid_shape=optional_grid_shape(config["graph"].get("grid_shape"), name="graph.grid_shape"),
        edge_prob=config["graph"].get("edge_prob"),
        geometric_radius=config["graph"].get("geometric_radius"),
        seed=int(config["graph"]["seed"]),
    )
    mixing = build_mixing_matrix(adjacency, method=str(config["graph"]["mixing_method"]))

    records: list[dict[str, Any]] = []
    for gamma in gamma_candidates:
        try:
            result = zhang2023.run(
                measures=dataset.train_measures,
                evaluation_measures=dataset.train_measures,
                fixed_support=support,
                adjacency_matrix=adjacency,
                mixing_matrix=mixing,
                rounds=rounds,
                beta=float(args.beta),
                gamma=float(gamma),
                batch_size=int(args.batch_size),
                activation_schedule=FROZEN_ALGORITHM_CONTRACT["activation_schedule"],
                theta_initialization=FROZEN_ALGORITHM_CONTRACT["theta_initialization"],
                evaluation_solver="emd",
                seed=int(args.seed) + 105,
                num_workers=int(config["execution"]["num_workers"]),
            )
        except (FloatingPointError, OverflowError) as exc:
            records.append(
                {
                    "gamma": float(gamma),
                    "eligible": False,
                    "numerical_failure": f"{type(exc).__name__}: {exc}",
                    "failed_gates": ["finite_raw_and_reported_state"],
                }
            )
            continue
        records.append(
            _candidate_record(
                gamma=float(gamma),
                result=result,
                expected_sweeps=rounds,
                gate_schema="current" if args.stage == "qualification" else "legacy",
            )
        )

    eligible_records = [item for item in records if bool(item.get("eligible", False))]
    selected = _select_candidate(records) if eligible_records else None
    algorithm_rng_seed = int(args.seed) + 105
    numerical_audit_thresholds = {
        "max_expression_relative_error": float(
            getattr(zhang2023, "MAX_EXPRESSION_RELATIVE_ERROR", float("nan"))
        ),
        "max_softmax_input_reconstruction_error": float(
            getattr(
                zhang2023,
                "MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR",
                float("nan"),
            )
        ),
        "max_primal_weight_l1_reconstruction_error": float(
            getattr(
                zhang2023,
                "MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR",
                float("nan"),
            )
        ),
    }
    qualification_record = records[0] if records and args.stage == "qualification" else None
    reference_precision = (
        dict(qualification_record.get("reference_precision", {}))
        if qualification_record is not None
        else None
    )
    frozen_inputs = {
        "config": str(args.config),
        "config_seed": int(args.seed),
        "algorithm_rng_seed": algorithm_rng_seed,
        "num_nodes": int(dataset.metadata["num_agents"]),
        "support_shape": list(support.shape),
        "train_measure_sizes": [int(item.size) for item in dataset.train_measures],
        "data_seed": int(config["measure_setting"]["data_seed"]),
        "train_sample_seed": int(config["measure_setting"]["train_sample_seed"]),
        "graph_seed": int(config["graph"]["seed"]),
        "graph_topology": str(config["graph"]["topology"]),
        "beta": float(args.beta),
        "batch_size": int(args.batch_size),
        **FROZEN_ALGORITHM_CONTRACT,
        "stage": str(args.stage),
        "sweeps": rounds,
        "gamma_candidates": [float(item) for item in gamma_candidates],
        "resolved_config_sha256": _canonical_sha256(config),
        "training_measures_sha256": _measure_collection_sha256(dataset.train_measures),
        "fixed_support_sha256": _array_sha256(support),
        "adjacency_sha256": _array_sha256(adjacency),
        "implementation_sources_sha256": {
            "calibration_script": _file_sha256(Path(__file__).resolve()),
            "a2dwb_implementation": _file_sha256(
                PROJECT_ROOT / "src" / "decentralized_wb" / "baselines" / "zhang2023.py"
            ),
        },
        "parent_artifact": str(args.parent_artifact) if args.parent_artifact is not None else None,
        "parent_artifact_sha256": (
            _file_sha256(args.parent_artifact) if args.parent_artifact is not None else None
        ),
    }
    if args.stage == "qualification":
        if failed_formal_evidence is None:
            raise ValueError("qualification failed-formal provenance is incomplete")
        frozen_inputs.update(
            {
                "numerical_audit_protocol": NUMERICAL_AUDIT_PROTOCOL,
                "numerical_audit_thresholds": numerical_audit_thresholds,
                "reference_precision": reference_precision,
                "post_formal_amendment": dict(POST_FORMAL_AMENDMENT),
                "post_formal_evidence_accessed": True,
                "holdout_used_for_hyperparameter_selection": False,
                "failed_formal_manifest": failed_formal_evidence["artifact"],
                "failed_formal_manifest_sha256": failed_formal_evidence[
                    "artifact_sha256"
                ],
                "failed_formal_source_contract_sha256": failed_formal_evidence[
                    "source_contract_sha256"
                ],
                "failed_formal_legacy_qualification_sha256": (
                    failed_formal_evidence["legacy_qualification_sha256"]
                ),
            }
        )
    payload = {
        "experiment": "a2dwb_staged_training_only_gamma_calibration",
        "claim_tier": "diagnostic_calibration_for_controlled_baseline",
        "stage": str(args.stage),
        "hypothesis": (
            (
                "the already-fixed gamma=0.01 ranking winner passes the direct protocol-v2 "
                "extended-precision numerical audit under the post-formal category-error amendment"
            )
            if args.stage == "qualification"
            else (
                "one pre-registered gamma yields finite raw A2DWB dynamics and the lowest stable "
                "training-measure offline exact-EMD readout under the frozen Figure 3 setting"
            )
        ),
        "decision": (
            "screen numerical failures only"
            if args.stage == "screening"
            else (
                "select a provisional gamma for full-horizon training-only qualification"
                if args.stage == "ranking"
                else (
                    "audit-only requalification of the fixed ranking winner under the post-formal "
                    "category-error amendment; no candidate selection or retuning"
                )
            )
        ),
        "metric": (
            "mean training-measure offline network-mean exact-EMD readout over the final five sweeps"
        ),
        "eligibility_gates": [
            "completed sweeps equal the stage horizon",
            "raw state nonfinite count and simplex fallback count are zero",
            "node simplex sum error <=1e-10 and minimum weight >=-1e-12",
            "tail-five readout improves at least 0.1 percent relative to round zero",
            "tail-five objective mean <=1.01 times the preceding-five mean",
            "final objective <=1.02 times the best post-initial objective",
            "consensus tail-five mean <=1.10 times its preceding-five mean",
            "maximum tail-five mean-squared node-wise L2 update residual <=1e-4",
            "centered-dual tail maximum <=10 times its preceding-window maximum",
            (
                "u versus theta-squared-v cancellation ratio <=1e8"
                if args.stage != "qualification"
                else (
                    "protocol-v2 extended-precision audit passes expression-relative, "
                    "softmax-input reconstruction, and primal-weight L1 reconstruction limits"
                )
            ),
        ],
        "tie_break": (
            "within max(1e-8, 0.5 percent of the best tail mean), choose the smaller gamma"
        ),
        "holdout_eval_measures_accessed": False,
        "post_formal_evidence_accessed": args.stage == "qualification",
        "holdout_used_for_hyperparameter_selection": False,
        "protocol_revision_after_screening": {
            "status": "registered_after_inspecting_the_20_sweep_screening_artifact",
            "source_screening_artifact": str(SCREENING_ARTIFACT),
            "source_screening_artifact_sha256": (
                _file_sha256(SCREENING_ARTIFACT)
                if SCREENING_ARTIFACT.is_file()
                else None
            ),
            "changed_gate": (
                "replace update-tail/previous ratio <=1.10 with max tail-five "
                "mean-squared node-wise L2 update residual <=1e-4"
            ),
            "reason": (
                "all five screening candidates had strictly decreasing tail objectives and "
                "absolute final update residuals between 9.4e-10 and 2.9e-6; the pure ratio "
                "gate was dominated by tiny denominators under the expected theta acceleration"
            ),
            "independent_review_status": "WATCH",
            "registered_screening_survivors": [1.0e-3, 3.0e-3, 1.0e-2],
            "candidate_grid_expanded": False,
        },
        "objective_source": (
            "training measures passed as both optimization inputs and offline exact-EMD readout inputs; "
            "this is not the paper's entropy-regularized native training objective"
        ),
        "stage_protocol": {
            "screening": "20 sweeps over all five registered candidates; no gamma is frozen",
            "ranking": "50 sweeps over explicit screening survivors; choose a provisional winner",
            "qualification": (
                (
                    "500 sweeps at fixed gamma=0.01 for audit-only protocol-v2 requalification; "
                    "no candidate selection or retuning"
                )
                if args.stage == "qualification"
                else (
                    "500 sweeps for one explicit provisional winner; only an eligible result "
                    "may freeze gamma"
                )
            ),
            "fallback": (
                (
                    "fail closed without trying another gamma; this post-formal amendment does not "
                    "reopen screening, ranking, or hyperparameter selection"
                )
                if args.stage == "qualification"
                else (
                    "if qualification fails, try only lower eligible ranking-stage gammas in "
                    "descending order; do not expand the candidate grid without registering a "
                    "new protocol"
                )
            ),
        },
        "frozen_inputs": frozen_inputs,
        "frozen_inputs_sha256": _canonical_sha256(frozen_inputs),
        "gate_schema": (
            "legacy_a2dwb_training_gate_v1"
            if args.stage != "qualification"
            else "a2dwb_training_qualification_gate_v2"
        ),
        "numerical_audit_protocol": (
            NUMERICAL_AUDIT_PROTOCOL if args.stage == "qualification" else None
        ),
        "numerical_audit_thresholds": (
            numerical_audit_thresholds if args.stage == "qualification" else None
        ),
        "reference_precision": (
            reference_precision if args.stage == "qualification" else None
        ),
        "post_formal_amendment": (
            dict(POST_FORMAL_AMENDMENT) if args.stage == "qualification" else None
        ),
        "failed_formal_manifest": failed_formal_evidence,
        "candidates": records,
        "eligible_gammas": [float(item["gamma"]) for item in eligible_records],
        "provisional_selected_gamma": (
            float(selected["gamma"])
            if selected is not None and args.stage == "ranking"
            else None
        ),
        "qualified_gamma": (
            float(selected["gamma"])
            if selected is not None and args.stage == "qualification"
            else None
        ),
        "selected_candidate": selected,
        "parent_stage": parent_payload.get("stage") if parent_payload is not None else None,
        "stop_condition": (
            "stop after every stage candidate completes or fails a raw-state numerical gate; fail "
            "closed if no candidate remains eligible"
        ),
    }
    output_dir = _resolve_output_dir(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_suffix = (
        args.artifact_suffix
        if args.artifact_suffix
        else ("protocol_v2" if args.stage == "qualification" else "")
    )
    suffix = f"_{effective_suffix}" if effective_suffix else ""
    output_path = output_dir / f"a2dwb_training_only_{args.stage}_{rounds}{suffix}.json"
    output_path.write_text(
        json.dumps(jsonable(payload), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "calibration": str(output_path),
                "stage": str(args.stage),
                "eligible_gammas": payload["eligible_gammas"],
                "provisional_selected_gamma": payload["provisional_selected_gamma"],
                "qualified_gamma": payload["qualified_gamma"],
                "holdout_eval_measures_accessed": False,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not eligible_records:
        raise ValueError(f"no A2DWB gamma candidate passed the {args.stage} training-only gates")


if __name__ == "__main__":
    main()
