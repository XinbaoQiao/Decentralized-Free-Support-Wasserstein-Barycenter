from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.added_baseline_provenance import (  # noqa: E402
    artifact_record,
    validate_merged_provenance,
)


RELATIVE_GAP = 1.0e-3
EXPECTED_SEED_COUNT = 5
ORIGINAL_METHODS = (
    "ours_decentralized_free_support_itg",
    "uribe_2018_distributed_agd",
    "dvurechenskii_2018_apdsgd",
    "kroshnin_2019_accelerated_dual",
)
CONTROLLED_METHODS = (
    "zhang_2023_a2dwb",
)
ALL_METHODS = ORIGINAL_METHODS + CONTROLLED_METHODS
TABLE_METHODS = (
    "uribe_2018_distributed_agd",
    "dvurechenskii_2018_apdsgd",
    "kroshnin_2019_accelerated_dual",
    "zhang_2023_a2dwb",
    "ours_decentralized_free_support_itg",
)
METHOD_LABELS = {
    "ours_decentralized_free_support_itg": r"Ours (\cref{alg:interpolation_then_gossip})",
    "uribe_2018_distributed_agd": r"Uribe et al.~\citep{8619160}",
    "dvurechenskii_2018_apdsgd": r"Dvurechenskii et al.~\citep{NEURIPS2018_161882dd}",
    "kroshnin_2019_accelerated_dual": r"Kroshnin et al.~\citep{pmlr-v97-kroshnin19a}",
    "baheri_2025_log_gossip_sinkhorn": r"Baheri--Vahid~\citep{baheri2025geometry}",
    "zhang_2023_a2dwb": r"A$^2$DWB~\citep{zhang2023asynchronous}",
}
SUPPORT_TYPES = {
    "ours_decentralized_free_support_itg": "Free",
    "uribe_2018_distributed_agd": "Fixed",
    "dvurechenskii_2018_apdsgd": "Fixed",
    "kroshnin_2019_accelerated_dual": "Fixed",
    "baheri_2025_log_gossip_sinkhorn": "Fixed",
    "zhang_2023_a2dwb": "Fixed",
}
PROTOCOL_AMENDMENT_SCHEMA = (
    "a2dwb_post_formal_protocol_amendment_provenance_v1"
)
EXPECTED_FAILED_FORMAL_SEEDS = [3431, 3457]
EXPECTED_PROTOCOL_AMENDMENT = {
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
EXPECTED_NUMERICAL_AUDIT_PROTOCOL = (
    "a2dwb_softmax_centered_extended_precision_v2"
)
EXPECTED_NUMERICAL_AUDIT_THRESHOLD_KEYS = {
    "max_expression_relative_error",
    "max_softmax_input_reconstruction_error",
    "max_primal_weight_l1_reconstruction_error",
}


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _seed(metrics: dict[str, Any], path: Path) -> int:
    resolved = metrics.get("resolved_config")
    if not isinstance(resolved, dict) or "seed" not in resolved:
        raise ValueError(f"metrics missing resolved_config.seed: {path}")
    return int(resolved["seed"])


def _protocol_amendment(
    curves: dict[int, tuple[Path, dict[str, Any]]],
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for seed, (_, payload) in sorted(curves.items()):
        root = payload.get("provenance_root")
        record = root.get("protocol_amendment") if isinstance(root, dict) else None
        if not isinstance(record, dict):
            raise ValueError(
                f"curve metrics seed {seed} is missing protocol amendment provenance"
            )
        records.append(record)
    if any(record != records[0] for record in records[1:]):
        raise ValueError("protocol amendment provenance must be identical across every seed")

    record = records[0]
    if (
        record.get("schema") != PROTOCOL_AMENDMENT_SCHEMA
        or any(record.get(field) != value for field, value in EXPECTED_PROTOCOL_AMENDMENT.items())
    ):
        raise ValueError("protocol amendment provenance has invalid amendment fields")
    qualification = record.get("qualification")
    thresholds = record.get("numerical_audit_thresholds")
    reference_precision = record.get("reference_precision")
    legacy = record.get("failed_formal_manifest")
    if (
        not isinstance(qualification, dict)
        or not qualification.get("artifact")
        or not _is_sha256(qualification.get("sha256"))
        or record.get("numerical_audit_protocol")
        != EXPECTED_NUMERICAL_AUDIT_PROTOCOL
        or not isinstance(thresholds, dict)
        or set(thresholds) != EXPECTED_NUMERICAL_AUDIT_THRESHOLD_KEYS
        or any(
            not math.isfinite(float(value)) or float(value) < 0.0
            for value in thresholds.values()
        )
        or not isinstance(reference_precision, dict)
        or reference_precision.get("dtype") != "longdouble"
        or int(reference_precision.get("bits", -1)) <= 53
        or int(reference_precision.get("float64_bits", -1)) != 53
        or float(reference_precision.get("eps", float("nan"))) <= 0.0
        or not isinstance(legacy, dict)
        or not legacy.get("artifact")
        or not _is_sha256(legacy.get("sha256"))
        or not _is_sha256(legacy.get("source_contract_sha256"))
        or not _is_sha256(legacy.get("legacy_qualification_sha256"))
        or legacy.get("failed_seeds") != EXPECTED_FAILED_FORMAL_SEEDS
        or legacy.get("legacy_failure_gate") != record.get("legacy_gate")
        or legacy.get("legacy_metrics_reused_as_pass_evidence") is not False
    ):
        raise ValueError("protocol amendment provenance has invalid evidence fields")
    return json.loads(json.dumps(record, allow_nan=False))


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _by_seed(paths: list[Path], *, source: str) -> dict[int, tuple[Path, dict[str, Any]]]:
    if len(paths) != EXPECTED_SEED_COUNT:
        raise ValueError(f"{source} requires exactly {EXPECTED_SEED_COUNT} seed metrics")
    result: dict[int, tuple[Path, dict[str, Any]]] = {}
    for path in paths:
        metrics = _load_json(path)
        seed = _seed(metrics, path)
        if seed in result:
            raise ValueError(f"duplicate {source} seed {seed}")
        result[seed] = (path, metrics)
    return result


def _run(metrics: dict[str, Any], method_id: str, *, source: str) -> dict[str, Any]:
    matches = [
        item
        for item in metrics.get("runs", [])
        if isinstance(item, dict) and str(item.get("method_id")) == method_id
    ]
    if len(matches) != 1:
        raise ValueError(f"{source} must contain exactly one run for {method_id}")
    return matches[0]


def _finite_float(value: Any, *, field: str, nonnegative: bool = False) -> float:
    number = float(value)
    if not math.isfinite(number) or (nonnegative and number < 0.0):
        raise ValueError(f"{field} must be finite" + (" and nonnegative" if nonnegative else ""))
    return number


def _integer(value: Any, *, field: str, nonnegative: bool = False) -> int:
    number = int(value)
    if float(value) != float(number) or (nonnegative and number < 0):
        raise ValueError(f"{field} must be an integer" + (" and nonnegative" if nonnegative else ""))
    return number


def _trajectory(
    metrics: dict[str, Any],
    run: dict[str, Any],
    method_id: str,
) -> tuple[list[int], list[float], dict[str, Any]]:
    trajectory = run.get("trajectory")
    if not isinstance(trajectory, dict):
        raise ValueError(f"{method_id} missing trajectory")
    rounds = [_integer(value, field=f"{method_id}.trajectory.rounds") for value in trajectory.get("rounds", [])]
    objectives = [
        _finite_float(value, field=f"{method_id}.trajectory.objective_values")
        for value in trajectory.get("objective_values", [])
    ]
    if not rounds or len(rounds) != len(objectives):
        raise ValueError(f"{method_id} trajectory rounds/objectives must be nonempty and aligned")
    if any(right <= left for left, right in zip(rounds, rounds[1:])):
        raise ValueError(f"{method_id} trajectory rounds must be strictly increasing")
    if method_id in CONTROLLED_METHODS:
        if rounds[0] != 0:
            raise ValueError(f"{method_id} must provide its native round-zero checkpoint")
    elif rounds[0] != 0:
        common = metrics.get("common_initialization")
        if not isinstance(common, dict) or "initial_wb_objective" not in common:
            raise ValueError(f"{method_id} requires common_initialization.initial_wb_objective")
        rounds = [0] + rounds
        objectives = [
            _finite_float(common["initial_wb_objective"], field="common_initialization.initial_wb_objective")
        ] + objectives
    return rounds, objectives, trajectory


def _stable_checkpoint(
    rounds: list[int],
    objectives: list[float],
) -> tuple[int | None, int | None]:
    best = min(objectives)
    scale = max(abs(best), float.fromhex("0x1.0p-1022"))
    within = [(value - best) / scale <= RELATIVE_GAP for value in objectives]
    stable = True
    first_stable: int | None = None
    for index in range(len(rounds) - 1, -1, -1):
        stable = stable and within[index]
        if stable:
            first_stable = index
    if first_stable is None:
        return None, None
    return first_stable, rounds[first_stable]


def _uses_baheri_native_projective_stop(
    run: dict[str, Any],
    *,
    final_native_round: int,
) -> bool:
    if str(run.get("method_id")) != "baheri_2025_log_gossip_sinkhorn":
        return False
    extra = run.get("extra")
    if not isinstance(extra, dict):
        return False
    reason = str(extra.get("stopping_reason", "")).lower()
    native_stop = (
        extra.get("converged") is True
        and extra.get("convergence_metric")
        == "projective_log_scaling_residual"
        and "tolerance" in reason
    )
    if native_stop and _integer(
        extra.get("completed_rounds", -1),
        field="baheri_2025_log_gossip_sinkhorn.extra.completed_rounds",
        nonnegative=True,
    ) != final_native_round:
        raise ValueError(
            "Baheri--Vahid native stop must coincide with its final completed outer checkpoint"
        )
    return native_stop


def _display_rounds(
    run: dict[str, Any],
    method_id: str,
    native_rounds: list[int],
    trajectory: dict[str, Any],
) -> list[int]:
    if method_id not in CONTROLLED_METHODS:
        return list(native_rounds)
    messages = _checkpoint_values(
        trajectory,
        "cumulative_directed_messages",
        native_rounds,
        method_id=method_id,
    )
    communication = run.get("communication")
    if not isinstance(communication, dict):
        raise ValueError(f"{method_id} missing communication audit")
    if method_id == "baheri_2025_log_gossip_sinkhorn":
        divisor = _integer(
            communication.get("num_directed_messages_per_gossip", -1),
            field=f"{method_id}.communication.num_directed_messages_per_gossip",
            nonnegative=True,
        )
        offset = 0
    else:
        divisor = _integer(
            communication.get("num_directed_messages_per_sweep", -1),
            field=f"{method_id}.communication.num_directed_messages_per_sweep",
            nonnegative=True,
        )
        offset = _integer(
            communication.get("initialization_directed_messages", -1),
            field=f"{method_id}.communication.initialization_directed_messages",
            nonnegative=True,
        )
        if messages[0] != offset:
            raise ValueError(f"{method_id} round-zero messages differ from initialization")
    if divisor <= 0:
        raise ValueError(f"{method_id} communication-round divisor must be positive")
    numerators = [value - offset for value in messages]
    if any(value < 0 or value % divisor for value in numerators):
        raise ValueError(f"{method_id} checkpoints do not map to whole displayed rounds")
    displayed = [value // divisor for value in numerators]
    if any(right <= left for left, right in zip(displayed, displayed[1:])):
        raise ValueError(f"{method_id} displayed rounds must be strictly increasing")
    return displayed


def _checkpoint_values(
    trajectory: dict[str, Any],
    field: str,
    rounds: list[int],
    *,
    method_id: str,
) -> list[int]:
    raw = trajectory.get(field)
    if not isinstance(raw, list) or len(raw) != len(rounds):
        raise ValueError(f"{method_id} missing aligned audit field trajectory.{field}")
    values = [_integer(item, field=f"{method_id}.trajectory.{field}", nonnegative=True) for item in raw]
    if any(right < left for left, right in zip(values, values[1:])):
        raise ValueError(f"{method_id}.trajectory.{field} must be cumulative and nondecreasing")
    return values


def _mean_std(samples: list[float]) -> dict[str, Any]:
    if not samples:
        raise ValueError("cannot aggregate empty samples")
    mean = sum(samples) / len(samples)
    variance = (
        sum((value - mean) ** 2 for value in samples) / (len(samples) - 1)
        if len(samples) > 1
        else 0.0
    )
    return {"mean": mean, "std": math.sqrt(variance), "samples": samples}


def _original_sample(
    curve_metrics: dict[str, Any],
    timing_metrics: dict[str, Any],
    method_id: str,
) -> dict[str, Any]:
    curve_run = _run(curve_metrics, method_id, source="curve metrics")
    timing_run = _run(timing_metrics, method_id, source="timing metrics")
    rounds, objectives, trajectory = _trajectory(curve_metrics, curve_run, method_id)
    display_rounds = _display_rounds(curve_run, method_id, rounds, trajectory)
    stable_index, _ = _stable_checkpoint(rounds, objectives)
    stable_observed = stable_index is not None
    observation_index = len(rounds) - 1 if stable_index is None else stable_index
    observation_native_round = rounds[observation_index]
    checkpoint_round = display_rounds[observation_index]
    stable_round = checkpoint_round if stable_observed else None

    timing_rounds, timing_objectives, _ = _trajectory(timing_metrics, timing_run, method_id)
    if timing_rounds != rounds[: len(timing_rounds)]:
        raise ValueError(f"{method_id} timing rounds are not a prefix of curve rounds")
    for timing_value, curve_value in zip(timing_objectives, objectives):
        if not math.isclose(timing_value, curve_value, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{method_id} timing objective is not a prefix of the curve objective")

    extra = timing_run.get("extra")
    if not isinstance(extra, dict):
        raise ValueError(f"{method_id} timing run missing extra")
    observed_rounds = _integer(
        extra.get("completed_rounds", -1),
        field=f"{method_id}.timing.extra.completed_rounds",
        nonnegative=True,
    )
    if observed_rounds <= 0:
        raise ValueError(f"{method_id} timing run has no completed rounds")
    runtime = timing_run.get("runtime")
    if not isinstance(runtime, dict) or "total_seconds" not in runtime:
        raise ValueError(f"{method_id} timing run missing runtime.total_seconds")
    observed_seconds = _finite_float(
        runtime["total_seconds"],
        field=f"{method_id}.timing.runtime.total_seconds",
        nonnegative=True,
    )

    communication = curve_run.get("communication")
    computation = curve_run.get("computation")
    if not isinstance(communication, dict) or not isinstance(computation, dict):
        raise ValueError(f"{method_id} curve run missing communication/computation")
    full_rounds = _integer(
        communication.get("rounds", -1),
        field=f"{method_id}.communication.rounds",
        nonnegative=True,
    )
    computation_rounds = _integer(
        computation.get("rounds", -1),
        field=f"{method_id}.computation.rounds",
        nonnegative=True,
    )
    if full_rounds <= 0 or computation_rounds != full_rounds:
        raise ValueError(f"{method_id} full-run resource rounds mismatch")
    full_communication = _integer(
        communication.get("communication_scalars", -1),
        field=f"{method_id}.communication.communication_scalars",
        nonnegative=True,
    )
    full_compute = _integer(
        computation.get("training_cost_entries", -1),
        field=f"{method_id}.computation.training_cost_entries",
        nonnegative=True,
    ) + _integer(
        computation.get("objective_cost_entries", -1),
        field=f"{method_id}.computation.objective_cost_entries",
        nonnegative=True,
    )
    num_nodes = _integer(
        computation.get("num_measures", -1),
        field=f"{method_id}.computation.num_measures",
        nonnegative=True,
    )
    numerator_comm = full_communication * observation_native_round
    numerator_compute = full_compute * observation_native_round
    if numerator_comm % full_rounds or numerator_compute % full_rounds:
        raise ValueError(f"{method_id} resources are not exactly macro-round linear")
    return {
        "stable_round": stable_round,
        "stable_observed": stable_observed,
        "right_censored": not stable_observed,
        "checkpoint_round": checkpoint_round,
        "checkpoint_native_round": observation_native_round,
        "observation_horizon_round": display_rounds[-1],
        "support_count": _integer(
            curve_run.get("support_count", -1),
            field=f"{method_id}.support_count",
            nonnegative=True,
        ),
        "compute": numerator_compute // full_rounds,
        "communication": numerator_comm // full_rounds,
        "node_activations": num_nodes * observation_native_round,
        "wall_clock": observed_seconds * observation_native_round / observed_rounds,
        "checkpoint_observation_time_seconds": (
            observed_seconds * observation_native_round / observed_rounds
        ),
        "objective": objectives[-1],
        "objective_checkpoint": rounds[-1],
        "resource_source": "controlled_timing_estimate_and_verified_round_linear_curve_totals",
        "round_semantics": str(extra.get("display_round_semantics", "one_synchronous_global_round")),
        "convergence_criterion": "external_exact_emd_stable_relative_gap_to_run_minimum",
    }


def _controlled_sample(
    curve_metrics: dict[str, Any],
    method_id: str,
) -> dict[str, Any]:
    run = _run(curve_metrics, method_id, source="curve metrics")
    rounds, objectives, trajectory = _trajectory(curve_metrics, run, method_id)
    display_rounds = _display_rounds(run, method_id, rounds, trajectory)
    extra = run.get("extra")
    if not isinstance(extra, dict):
        raise ValueError(f"{method_id} missing extra audit payload")
    if extra.get("claim_tier") != "controlled-baseline":
        raise ValueError(f"{method_id} claim_tier must be controlled-baseline")
    initialization_audit: dict[str, Any] = {}
    trace_rounds: list[int] = []
    if method_id == "baheri_2025_log_gossip_sinkhorn":
        epsilon = _finite_float(
            extra.get("epsilon"),
            field=f"{method_id}.extra.epsilon",
            nonnegative=True,
        )
        if not math.isclose(epsilon, 0.08, rel_tol=0.0, abs_tol=1.0e-15):
            raise ValueError(f"{method_id} controlled comparator requires project-chosen epsilon=0.08")
        if extra.get("initialization") != "shared_uniform":
            raise ValueError(
                f"{method_id} controlled comparator requires the actual shared_uniform initialization"
            )
        raw_initialization_audit = extra.get("initialization_audit")
        if (
            not isinstance(raw_initialization_audit, dict)
            or raw_initialization_audit.get("round_zero_is_shared_uniform") is not True
            or raw_initialization_audit.get("round_zero_requires_central_aggregation") is not False
            or raw_initialization_audit.get("round_zero_directed_messages") != 0
            or raw_initialization_audit.get("paper_native_initial_s_preserved") is not True
            or raw_initialization_audit.get("paper_native_s_last_preserved") is not True
            or raw_initialization_audit.get("paper_native_neighbor_cache_preserved") is not True
            or raw_initialization_audit.get("paper_algorithm_one_initialization_exact") is not False
            or raw_initialization_audit.get("round_zero_objective_uses_actual_algorithm_state")
            is not True
        ):
            raise ValueError(
                f"{method_id} is missing the audited shared-uniform controlled initialization"
            )
        initialization_audit = raw_initialization_audit
        trace_rounds = list(display_rounds)
        communication_trace = trajectory.get("communication_checkpoints")
        if (
            not trace_rounds
            or len(trace_rounds) != len(objectives)
            or trace_rounds[0] != 0
            or any(right <= left for left, right in zip(trace_rounds, trace_rounds[1:]))
        ):
            raise ValueError(
                f"{method_id} must expose only completed-outer objective checkpoints "
                "on cumulative communication Rounds"
            )
        if communication_trace is not None:
            if not isinstance(communication_trace, dict):
                raise ValueError(f"{method_id} per-communication trace must be an object")
            raw_rounds = communication_trace.get("rounds")
            raw_values = communication_trace.get("objective_values")
            if (
                communication_trace.get("schema")
                != "baheri_post_gossip_objective_trace_v2"
                or not isinstance(raw_rounds, list)
                or not isinstance(raw_values, list)
                or len(raw_rounds) != len(raw_values)
                or raw_rounds != list(range(len(raw_rounds)))
                or communication_trace.get("objective_source") != "fixed_support_eval_emd"
                or communication_trace.get("readout_type") != "offline_network_mean"
                or communication_trace.get("fed_back_into_algorithm") is not False
            ):
                raise ValueError(
                    f"{method_id} per-communication trace must contain every real "
                    "communication checkpoint as offline exact-EMD audit evidence"
                )
        common = curve_metrics.get("common_initialization")
        if (
            not isinstance(common, dict)
            or not math.isclose(
                objectives[0],
                _finite_float(
                    common.get("initial_wb_objective"),
                    field="common_initialization.initial_wb_objective",
                ),
                rel_tol=1.0e-12,
                abs_tol=1.0e-12,
            )
        ):
            raise ValueError(
                f"{method_id} outer objective trace is not attached to the "
                "actual shared-uniform start"
            )
    if _uses_baheri_native_projective_stop(
        run,
        final_native_round=rounds[-1],
    ):
        stable_index = len(rounds) - 1
        stable_observed = True
        convergence_criterion = "method_native_projective_log_scaling_residual_tolerance"
    else:
        stable_index, _ = _stable_checkpoint(rounds, objectives)
        stable_observed = stable_index is not None
        convergence_criterion = "external_exact_emd_stable_relative_gap_to_run_minimum"
    observation_index = len(rounds) - 1 if stable_index is None else stable_index
    checkpoint_round = display_rounds[observation_index]
    stable_round = checkpoint_round if stable_observed else None
    round_semantics = extra.get("display_round_semantics")
    if not isinstance(round_semantics, str) or not round_semantics:
        raise ValueError(f"{method_id} missing display_round_semantics")
    native_round_semantics = round_semantics
    round_semantics = (
        "normalized_full_network_communication_phase"
        if method_id == "baheri_2025_log_gossip_sinkhorn"
        else "normalized_full_network_1024_activation_sweep"
    )

    compute_values = trajectory.get("cumulative_compute_cost_entries")
    if isinstance(compute_values, list):
        compute = _checkpoint_values(
            trajectory,
            "cumulative_compute_cost_entries",
            rounds,
            method_id=method_id,
        )[observation_index]
        compute_source = "trajectory.cumulative_compute_cost_entries"
    elif method_id == "zhang_2023_a2dwb":
        samples = _checkpoint_values(
            trajectory,
            "cumulative_stochastic_samples",
            rounds,
            method_id=method_id,
        )
        communication = run.get("communication")
        computation = run.get("computation")
        if not isinstance(communication, dict) or not isinstance(computation, dict):
            raise ValueError(f"{method_id} missing computation audit needed for checkpoint compute")
        payload_dim = _integer(
            communication.get("payload_dim", -1),
            field=f"{method_id}.communication.payload_dim",
            nonnegative=True,
        )
        eval_count = _integer(
            computation.get("objective_eval_count", -1),
            field=f"{method_id}.computation.objective_eval_count",
            nonnegative=True,
        )
        objective_entries = _integer(
            computation.get("objective_cost_entries", -1),
            field=f"{method_id}.computation.objective_cost_entries",
            nonnegative=True,
        )
        if eval_count != len(rounds) or eval_count <= 0 or objective_entries % eval_count:
            raise ValueError(f"{method_id} objective compute audit is not checkpoint-aligned")
        compute = samples[observation_index] * payload_dim + (observation_index + 1) * (
            objective_entries // eval_count
        )
        compute_source = (
            "trajectory.cumulative_stochastic_samples * communication.payload_dim + "
            "checkpoint_count * audited objective entries per evaluation"
        )
    else:
        raise ValueError(f"{method_id} missing trajectory.cumulative_compute_cost_entries")

    communication_values = trajectory.get("cumulative_communication_scalars")
    if isinstance(communication_values, list):
        communication = _checkpoint_values(
            trajectory,
            "cumulative_communication_scalars",
            rounds,
            method_id=method_id,
        )[observation_index]
        communication_source = "trajectory.cumulative_communication_scalars"
    elif method_id == "zhang_2023_a2dwb":
        messages = _checkpoint_values(
            trajectory,
            "cumulative_directed_messages",
            rounds,
            method_id=method_id,
        )
        communication_payload = run.get("communication")
        if not isinstance(communication_payload, dict):
            raise ValueError(f"{method_id} missing communication payload")
        payload_dim = _integer(
            communication_payload.get("payload_dim", -1),
            field=f"{method_id}.communication.payload_dim",
            nonnegative=True,
        )
        communication = messages[observation_index] * payload_dim
        communication_source = (
            "trajectory.cumulative_directed_messages * communication.payload_dim"
        )
    else:
        raise ValueError(f"{method_id} missing trajectory.cumulative_communication_scalars")

    activations = _checkpoint_values(
        trajectory,
        "cumulative_node_activations",
        rounds,
        method_id=method_id,
    )[observation_index]
    runtime_values = trajectory.get("cumulative_runtime_seconds")
    if not isinstance(runtime_values, list) or len(runtime_values) != len(rounds):
        raise ValueError(f"{method_id} missing aligned trajectory.cumulative_runtime_seconds")
    parsed_runtime = [
        _finite_float(
            value,
            field=f"{method_id}.trajectory.cumulative_runtime_seconds",
            nonnegative=True,
        )
        for value in runtime_values
    ]
    if any(right < left for left, right in zip(parsed_runtime, parsed_runtime[1:])):
        raise ValueError(f"{method_id} cumulative runtime must be nondecreasing")
    wall_clock = parsed_runtime[observation_index]
    wall_source = "trajectory.cumulative_runtime_seconds_at_stable_or_censor_checkpoint"
    return {
        "stable_round": stable_round,
        "stable_observed": stable_observed,
        "right_censored": not stable_observed,
        "checkpoint_round": checkpoint_round,
        "checkpoint_native_round": rounds[observation_index],
        "observation_horizon_round": display_rounds[-1],
        "support_count": _integer(
            run.get("support_count", -1),
            field=f"{method_id}.support_count",
            nonnegative=True,
        ),
        "compute": compute,
        "communication": communication,
        "node_activations": activations,
        "wall_clock": wall_clock,
        "checkpoint_observation_time_seconds": wall_clock,
        "objective": objectives[-1],
        "objective_checkpoint": rounds[-1],
        "resource_source": {
            "compute": compute_source,
            "communication": communication_source,
            "node_activations": "trajectory.cumulative_node_activations",
            "wall_clock": wall_source,
        },
        "round_semantics": round_semantics,
        "native_checkpoint_semantics": native_round_semantics,
        "convergence_criterion": convergence_criterion,
        **(
            {
                "outer_objective_trace": {
                    "round_start": trace_rounds[0],
                    "round_stop": trace_rounds[-1],
                    "num_checkpoints": len(trace_rounds),
                    "rounds_are_contiguous": False,
                    "round_zero_is_actual_algorithm_state": True,
                    "objective": (
                        "offline_exact_emd_of_arithmetic_mean_node_primal_weights_"
                        "after_each_completed_outer_iteration"
                    ),
                    "inner_gossip_objectives_recorded": False,
                    "observed_oscillation_preserved": True,
                    "interpolation": False,
                    "monotonicization": False,
                    "post_stop_padding": False,
                },
                "initialization_audit": initialization_audit,
            }
            if method_id == "baheri_2025_log_gossip_sinkhorn"
            else {}
        ),
    }


def _aggregate_samples(
    samples: list[dict[str, Any]],
    *,
    method_id: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        field: _mean_std([float(sample[field]) for sample in samples])
        for field in (
            "checkpoint_round",
            "compute",
            "communication",
            "node_activations",
            "wall_clock",
            "objective",
        )
    }
    observed = [bool(sample["stable_observed"]) for sample in samples]
    if any(bool(sample["right_censored"]) == is_observed for sample, is_observed in zip(samples, observed)):
        raise ValueError("stable_observed and right_censored must be complementary")
    stable_samples = [
        int(sample["stable_round"]) if sample["stable_round"] is not None else None
        for sample in samples
    ]
    censor_bounds = [
        None if is_observed else int(sample["checkpoint_round"])
        for sample, is_observed in zip(samples, observed)
    ]
    observed_values: list[float] = []
    for value, is_observed in zip(stable_samples, observed):
        if not is_observed:
            continue
        if value is None:
            raise ValueError("observed stable checkpoint must contain a stable round")
        observed_values.append(float(value))
    result["stable_round"] = {
        "mean": (
            _mean_std(observed_values)["mean"]
            if observed_values and all(observed)
            else None
        ),
        "std": (
            _mean_std(observed_values)["std"]
            if observed_values and all(observed)
            else None
        ),
        "samples": stable_samples,
        "stable_observed_samples": observed,
        "right_censored_samples": [not value for value in observed],
        "right_censor_lower_bounds": censor_bounds,
        "num_observed": int(sum(observed)),
        "num_right_censored": int(len(observed) - sum(observed)),
    }
    result["resources_include_right_censored_lower_bounds"] = not all(observed)
    result["round_semantics"] = sorted({str(sample["round_semantics"]) for sample in samples})
    result["resource_sources"] = [sample["resource_source"] for sample in samples]
    support_counts = sorted({int(sample["support_count"]) for sample in samples})
    objective_checkpoints = sorted({int(sample["objective_checkpoint"]) for sample in samples})
    if len(support_counts) != 1:
        raise ValueError("support count must be constant across seeds")
    if len(objective_checkpoints) != 1:
        raise ValueError(
            f"appendix WB objective for {method_id} must use one common final native "
            f"checkpoint across seeds, got {objective_checkpoints}"
        )
    result["support_count"] = support_counts[0]
    result["objective_checkpoint"] = objective_checkpoints[0]
    result["convergence_criteria"] = sorted(
        {str(sample.get("convergence_criterion", "")) for sample in samples}
    )
    return result


def _format_mean_std(payload: dict[str, Any], *, digits: int = 1, scientific: bool = False) -> str:
    if scientific:
        return f"{payload['mean']:.2e} $\\pm$ {payload['std']:.2e}"
    return f"{payload['mean']:.{digits}f} $\\pm$ {payload['std']:.{digits}f}"


def _latex_integer(value: int) -> str:
    return f"{int(value):,}".replace(",", r"{,}")


def _format_stable_round(
    payload: dict[str, Any],
) -> str:
    num_observed = int(payload["num_observed"])
    num_censored = int(payload["num_right_censored"])
    if num_censored == 0:
        return _format_mean_std(payload, digits=1)
    bounds = [
        int(value)
        for value in payload["right_censor_lower_bounds"]
        if value is not None
    ]
    if not bounds:
        raise ValueError("right-censored stable-round summary is missing its lower bound")
    bound_text = (
        _latex_integer(bounds[0])
        if len(set(bounds)) == 1
        else f"{_latex_integer(min(bounds))}--{_latex_integer(max(bounds))}"
    )
    return f"{num_observed}/{num_observed + num_censored} hit; $>{bound_text}$"


def _format_observation_resource(
    payload: dict[str, Any],
    *,
    censored: bool,
    digits: int = 1,
    scientific: bool = False,
) -> str:
    if not censored:
        return _format_mean_std(payload, digits=digits, scientific=scientific)
    if scientific:
        return rf"$\geq$ {payload['mean']:.2e}"
    return rf"$\geq$ {payload['mean']:.{digits}f}"


def _latex_table(methods: dict[str, dict[str, Any]]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Five-seed decentralized WB objective and resource audit. "
        r"Resource columns are evaluated at the observed method-specific stop/stable checkpoint or, "
        r"when stability is not observed, at the right-censor horizon. The WB objective is the "
        r"external exact-EMD mean squared-$W_2$ value at that method's final recorded checkpoint. "
        r"Controlled comparators are "
        r"marked by $\dagger$.}",
        r"\label{tab:decentralized-baseline-comparison}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Method & Support & Stable round & Compute & Comm. & Node activations & Wall-clock & Final WB objective \\",
        r"\midrule",
    ]
    for method_id in TABLE_METHODS:
        method = methods[method_id]
        controlled = r"$^\dagger$" if method_id in CONTROLLED_METHODS else ""
        method_label = METHOD_LABELS[method_id]
        if controlled:
            method_label = method_label.replace(r"~\citep", controlled + r"~\citep", 1)
            controlled = ""
        censored = bool(method["resources_include_right_censored_lower_bounds"])
        wall = _format_observation_resource(
            method["wall_clock"],
            censored=censored,
            digits=2,
        )
        lines.append(
            "{}{} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                method_label,
                controlled,
                f"{int(method['support_count'])} ({SUPPORT_TYPES[method_id].lower()})",
                _format_stable_round(method["stable_round"]),
                _format_observation_resource(method["compute"], censored=censored, scientific=True),
                _format_observation_resource(
                    method["communication"],
                    censored=censored,
                    scientific=True,
                ),
                _format_observation_resource(
                    method["node_activations"],
                    censored=censored,
                    scientific=True,
                ),
                wall,
                _format_mean_std(method["objective"], digits=6),
            )
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{adjustbox}",
            r"\vspace{0.35em}",
            r"\begin{minipage}{0.98\linewidth}\footnotesize",
            r"Compute counts audited cost/softmax entries; communication counts transmitted scalars. "
            r"A stable-round entry ``$h/5$ hit; $>H$'' reports $h$ observed seeds and a horizon-$H$ "
            r"right-censor; $\geq$ resource values are means of stable-or-horizon checkpoint "
            r"observations and therefore lower bounds on latent stability resources. Symmetric "
            r"standard deviations are omitted for censored rows. "
            r"The original four methods use controlled timing-derived estimates. A$^2$DWB uses "
            r"checkpoint-aligned controlled-simulator time and cumulative audit fields; its row is "
            r"a fixed-support controlled comparator, not a paper-exact or equal-protocol speed claim. "
            r"For right-censored methods the figure uses an upward arrow without a bar-top text "
            r"label; fully observed rows report the five-seed sample standard deviation. "
            r"One A$^2$DWB Round is a normalized 1,024-activation sweep.",
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def render_appendix_table(
    *,
    curve_metric_paths: list[Path],
    timing_metric_paths: list[Path],
    output_tex: Path,
    output_json: Path,
) -> dict[str, Any]:
    curves = _by_seed(curve_metric_paths, source="curve metrics")
    timings = _by_seed(timing_metric_paths, source="timing metrics")
    if set(curves) != set(timings):
        raise ValueError("curve and timing metric seed sets must match exactly")
    seeds = sorted(curves)
    provenance_root = validate_merged_provenance(
        curve_metric_paths=[curves[seed][0] for seed in seeds],
        curve_payloads=[curves[seed][1] for seed in seeds],
        timing_metric_paths=[timings[seed][0] for seed in seeds],
    )
    protocol_amendment = _protocol_amendment(curves)
    provenance_root = dict(provenance_root)
    provenance_root.pop("baheri_projective_stop_replacements", None)
    methods: dict[str, dict[str, Any]] = {}
    per_seed: dict[str, dict[str, Any]] = {}
    for method_id in ALL_METHODS:
        samples: list[dict[str, Any]] = []
        for seed in seeds:
            curve_path, curve_metrics = curves[seed]
            timing_path, timing_metrics = timings[seed]
            sample = (
                _original_sample(curve_metrics, timing_metrics, method_id)
                if method_id in ORIGINAL_METHODS
                else _controlled_sample(curve_metrics, method_id)
            )
            sample["curve_metrics"] = str(curve_path)
            sample["timing_metrics"] = str(timing_path) if method_id in ORIGINAL_METHODS else None
            samples.append(sample)
            per_seed.setdefault(str(seed), {})[method_id] = sample
        methods[method_id] = _aggregate_samples(samples, method_id=method_id)
        methods[method_id]["label"] = METHOD_LABELS[method_id]
        methods[method_id]["support"] = SUPPORT_TYPES[method_id].lower()
        methods[method_id]["claim_tier"] = (
            "controlled-baseline" if method_id in CONTROLLED_METHODS else "project-comparison-baseline"
        )
        methods[method_id]["timing_comparability"] = (
            "checkpoint-aligned controlled simulator observation; not the original four-method timing protocol"
            if method_id in CONTROLLED_METHODS
            else "original four-method controlled truncated timing estimate"
        )

    sidecar = {
        "table": str(output_tex),
        "source_curve_metrics": [str(path) for path in curve_metric_paths],
        "source_timing_metrics": [str(path) for path in timing_metric_paths],
        "seeds": seeds,
        "num_seeds": len(seeds),
        "stable_checkpoint_definition": {
            "metric": "stable_relative_gap_to_run_minimum",
            "relative_gap": RELATIVE_GAP,
            "stability_requirement": "all subsequent checkpoints remain within the neighborhood",
            "grid": "method-specific observed checkpoints",
            "scope": "common external-objective criterion for every included method",
            "right_censor_rule": (
                "if no qualifying suffix exists, stable_round is null and resources/time are "
                "reported at the final checkpoint as lower bounds"
            ),
        },
        "units": {
            "round": (
                "original Figure 3 Round for the original four; normalized full-network "
                "1024-activation sweep for A2DWB"
            ),
            "compute": "audited cost_or_softmax_entries",
            "communication": "transmitted_scalars",
            "node_activations": "node_activation_events",
            "wall_clock": "checkpoint_observation_seconds",
            "wb_objective": "offline_exact_emd_at_method_final_checkpoint",
        },
        "controlled_comparator_constraints": {
            "shared_support": "same_unjittered_8x8_64_point_grid",
            "right_censor_visual_semantics": "upward_arrow_no_bar_top_text",
            "fully_observed_uncertainty": "five_seed_sample_standard_deviation",
        },
        "methods": methods,
        "per_seed": per_seed,
        "provenance_root": provenance_root,
        "protocol_amendment": protocol_amendment,
    }
    output_tex.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_tex.write_text(_latex_table(methods), encoding="utf-8")
    sidecar["rendered_artifacts"] = {
        "table_tex": artifact_record(output_tex),
    }
    output_json.write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
    return sidecar


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the five-method appendix resource audit table.")
    parser.add_argument("--curve-metrics", type=Path, nargs="+", required=True)
    parser.add_argument("--timing-metrics", type=Path, nargs="+", required=True)
    parser.add_argument("--output-tex", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    render_appendix_table(
        curve_metric_paths=list(args.curve_metrics),
        timing_metric_paths=list(args.timing_metrics),
        output_tex=args.output_tex,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
