"""Gate, launch, and validate the two controlled additional Figure 3 baselines.

This script only orchestrates per-seed runner jobs and writes a manifest. It
does not merge metrics, render figures, or modify manuscript artifacts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "configs" / "decentralized_baseline_added_algorithms_1024.yaml"
RUNNER = PROJECT_ROOT / "scripts" / "run_decentralized_baseline_comparison.py"
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "tmp"
    / "figure3_added_baselines"
    / "formal"
)
MANIFEST = OUTPUT_ROOT / "manifest.json"
LEGACY_FORMAL_ROOT = (
    PROJECT_ROOT / "outputs" / "figure3_added_baselines" / "formal"
)
LEGACY_FORMAL_MANIFEST = LEGACY_FORMAL_ROOT / "manifest.json"
METRICS_FILENAME = "baseline_comparison_metrics.json"
SEEDS = (3407, 3419, 3431, 3443, 3457)
EXPECTED_ROUNDS = list(range(501))
BAHERI_ID = "baheri_2025_log_gossip_sinkhorn"
A2DWB_ID = "zhang_2023_a2dwb"
EXPECTED_METHODS = {BAHERI_ID, A2DWB_ID}
REQUIRED_CUMULATIVE_FIELDS = {
    BAHERI_ID: (
        "cumulative_runtime_seconds",
        "cumulative_compute_cost_entries",
        "cumulative_communication_scalars",
        "cumulative_directed_messages",
        "cumulative_active_broadcasts",
        "cumulative_outer_event_directed_messages",
        "cumulative_node_activations",
    ),
    A2DWB_ID: (
        "cumulative_runtime_seconds",
        "cumulative_compute_cost_entries",
        "cumulative_communication_scalars",
        "cumulative_directed_messages",
        "cumulative_broadcasts",
        "cumulative_stochastic_samples",
        "cumulative_node_activations",
    ),
}
A2DWB_STATE_CHECKPOINT_FIELDS = (
    "theta",
    "max_abs_u",
    "max_abs_theta_squared_v",
    "max_abs_omega",
    "max_abs_delta",
    "max_abs_centered_dual",
    "max_cancellation_ratio",
    "max_centered_normwise_condition_proxy",
    "max_expression_relative_error",
    "max_softmax_input_reconstruction_error",
    "max_primal_weight_l1_reconstruction_error",
    "max_simplex_sum_error",
    "min_primal_weight",
    "max_effective_step_coefficient",
)
A2DWB_NUMERICAL_AUDIT_PROTOCOL = "a2dwb_softmax_centered_extended_precision_v2"
A2DWB_FLOAT64_UNIT_ROUNDOFF = 2.0**-53
A2DWB_DUAL_RECONSTRUCTION_GAMMA3 = (
    3.0 * A2DWB_FLOAT64_UNIT_ROUNDOFF
    / (1.0 - 3.0 * A2DWB_FLOAT64_UNIT_ROUNDOFF)
)
A2DWB_MAX_EXPRESSION_RELATIVE_ERROR = 32.0 * A2DWB_DUAL_RECONSTRUCTION_GAMMA3
A2DWB_MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR = 1.0e-12
A2DWB_MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR = 1.0e-10
A2DWB_MAX_SIMPLEX_SUM_ERROR = 1.0e-10
A2DWB_MIN_PRIMAL_WEIGHT = -1.0e-12
THREAD_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
SOURCE_CONTRACT_PATHS = {
    "baseline_runner": RUNNER,
    "orchestrator": Path(__file__).resolve(),
    "baheri2025": PROJECT_ROOT / "src" / "decentralized_wb" / "baselines" / "baheri2025.py",
    "zhang2023": PROJECT_ROOT / "src" / "decentralized_wb" / "baselines" / "zhang2023.py",
}


class ExperimentContractError(RuntimeError):
    """Raised when qualification or a formal artifact fails closed."""


@dataclass(frozen=True)
class Job:
    seed: int
    output_dir: Path
    command: tuple[str, ...]

    @property
    def metrics_path(self) -> Path:
        return self.output_dir / METRICS_FILENAME


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ExperimentContractError(f"{_display_path(path)} must contain a YAML mapping")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _build_source_contract(
    config_path: Path,
    *,
    source_paths: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    paths = {
        "formal_config": Path(config_path).resolve(),
        **(SOURCE_CONTRACT_PATHS if source_paths is None else source_paths),
    }
    files = [
        {
            "role": role,
            "path": _display_path(path),
            "size_bytes": int(path.stat().st_size),
            "sha256": _sha256(path),
        }
        for role, path in sorted(paths.items())
    ]
    canonical_payload = {
        "schema": "figure3_added_baselines_source_contract_v1",
        "files": files,
    }
    return {
        **canonical_payload,
        "canonical_sha256": _canonical_sha256(canonical_payload),
    }


def _verify_source_contract(
    frozen: Mapping[str, Any],
    config_path: Path,
    *,
    source_paths: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    expected_sha256 = str(frozen.get("canonical_sha256", ""))
    try:
        observed = _build_source_contract(config_path, source_paths=source_paths)
    except OSError as exc:
        return {
            "status": "failed",
            "expected_canonical_sha256": expected_sha256,
            "observed_canonical_sha256": None,
            "error": f"cannot re-read frozen source contract: {exc}",
        }
    observed_sha256 = str(observed["canonical_sha256"])
    if observed != dict(frozen):
        return {
            "status": "failed",
            "expected_canonical_sha256": expected_sha256,
            "observed_canonical_sha256": observed_sha256,
            "error": "source contract changed while formal jobs were running",
        }
    return {
        "status": "passed",
        "expected_canonical_sha256": expected_sha256,
        "observed_canonical_sha256": observed_sha256,
    }


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _load_runner_module() -> Any:
    spec = importlib.util.spec_from_file_location("_added_baseline_runner", RUNNER)
    if spec is None or spec.loader is None:
        raise ExperimentContractError("cannot import the baseline runner qualification gate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def qualification_gate(config_path: Path) -> dict[str, Any]:
    """Run the runner-owned A2DWB training-only qualification gate."""
    config = _load_yaml(config_path)
    baseline = dict(dict(config.get("baselines", {})).get(A2DWB_ID, {}))
    if not baseline:
        raise ExperimentContractError("config is missing the A2DWB baseline")
    required = bool(baseline.pop("require_training_qualification", False))
    artifact = baseline.pop("gamma_qualification_artifact", None)
    try:
        evidence = _load_runner_module()._validate_a2dwb_training_qualification(
            config=config,
            baseline_config=baseline,
            required=required,
            artifact_value=artifact,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ExperimentContractError(f"A2DWB qualification gate failed: {exc}") from exc
    if not isinstance(evidence, dict):
        raise ExperimentContractError("A2DWB qualification gate returned no evidence")
    artifact_hash = evidence.get("artifact_sha256")
    if not _is_sha256(artifact_hash):
        raise ExperimentContractError("qualification evidence is missing its SHA256")
    return evidence


def _job_command(
    *,
    python: str,
    config_path: Path,
    output_dir: Path,
    seed: int,
) -> tuple[str, ...]:
    command = [
        python,
        _display_path(RUNNER),
        "--config",
        _display_path(config_path),
        "--output-dir",
        _display_path(output_dir),
    ]
    overrides = {
        "seed": int(seed),
        "measure_setting.data_seed": int(seed),
        "measure_setting.train_sample_seed": int(seed) + 1,
        "measure_setting.eval_sample_seed": int(seed) + 2,
        "graph.seed": int(seed) + 20,
    }
    for key, value in overrides.items():
        command.extend(("--override", f"{key}={value}"))
    return tuple(command)


def build_jobs(
    *,
    config_path: Path = CONFIG,
    output_root: Path = OUTPUT_ROOT,
    seeds: Sequence[int] = SEEDS,
    python: str = sys.executable,
) -> list[Job]:
    return [
        Job(
            seed=int(seed),
            output_dir=output_root / f"seed_{int(seed)}" / "run",
            command=_job_command(
                python=python,
                config_path=config_path,
                output_dir=output_root / f"seed_{int(seed)}" / "run",
                seed=int(seed),
            ),
        )
        for seed in seeds
    ]


def _require_finite(payload: Any, *, path: str = "metrics") -> None:
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            _require_finite(value, path=f"{path}.{key}")
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            _require_finite(value, path=f"{path}[{index}]")
    elif isinstance(payload, float) and not math.isfinite(payload):
        raise ExperimentContractError(f"{path} contains a non-finite value")


def _numeric_series(trajectory: Mapping[str, Any], key: str) -> list[float]:
    values = trajectory.get(key)
    if not isinstance(values, list) or len(values) != 501:
        raise ExperimentContractError(f"trajectory.{key} must contain exactly 501 checkpoints")
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise ExperimentContractError(f"trajectory.{key} must be finite")
    return result


def _summary_mapping(run: Mapping[str, Any]) -> dict[str, float]:
    communication = run.get("communication")
    computation = run.get("computation")
    if not isinstance(communication, Mapping) or not isinstance(computation, Mapping):
        raise ExperimentContractError("run is missing communication or computation summary")
    return {
        "cumulative_compute_cost_entries": (
            float(computation.get("training_cost_entries", float("nan")))
            + float(computation.get("objective_cost_entries", float("nan")))
        ),
        "cumulative_communication_scalars": float(
            communication.get("communication_scalars", float("nan"))
        ),
        "cumulative_directed_messages": float(
            communication.get("directed_messages", float("nan"))
        ),
        "cumulative_node_activations": float(
            communication.get("node_activations", float("nan"))
        ),
        "cumulative_active_broadcasts": float(
            communication.get("active_broadcasts", float("nan"))
        ),
        "cumulative_outer_event_directed_messages": float(
            communication.get("outer_event_directed_messages", float("nan"))
        ),
        "cumulative_broadcasts": float(
            communication.get("broadcasts", float("nan"))
        ),
        "cumulative_stochastic_samples": float(
            computation.get("stochastic_samples", float("nan"))
        ),
    }


def _validate_cumulative_trajectory(
    run: Mapping[str, Any],
    trajectory: Mapping[str, Any],
    method_id: str,
) -> list[str]:
    required = REQUIRED_CUMULATIVE_FIELDS[method_id]
    keys = sorted(key for key in trajectory if str(key).startswith("cumulative_"))
    missing = [key for key in required if key not in trajectory]
    if missing:
        raise ExperimentContractError(
            f"{method_id} trajectory is missing required cumulative field {missing[0]}"
        )
    for key in keys:
        values = _numeric_series(trajectory, key)
        if any(value < 0.0 for value in values):
            raise ExperimentContractError(f"trajectory.{key} must be nonnegative")
        if any(current < previous for previous, current in zip(values, values[1:])):
            raise ExperimentContractError(f"trajectory.{key} must be nondecreasing")
    summaries = _summary_mapping(run)
    for key in required:
        if key == "cumulative_runtime_seconds":
            continue
        expected = summaries[key]
        if not math.isfinite(expected) or _numeric_series(trajectory, key)[-1] != expected:
            raise ExperimentContractError(
                f"{method_id} trajectory.{key} terminal value must match its summary"
            )

    if method_id == BAHERI_ID:
        zero_at_round_zero = (
            "cumulative_communication_scalars",
            "cumulative_directed_messages",
            "cumulative_active_broadcasts",
            "cumulative_outer_event_directed_messages",
            "cumulative_node_activations",
        )
        computation = run["computation"]
        expected_compute_zero = (
            float(computation.get("histogram_projection_cost_entries", float("nan")))
            + float(computation.get("kernel_initialization_cost_entries", float("nan")))
            + float(computation.get("objective_cost_entries_per_evaluation", float("nan")))
        )
    else:
        zero_at_round_zero = (
            "cumulative_node_activations",
            "cumulative_stochastic_samples",
        )
        communication = run["communication"]
        computation = run["computation"]
        round_zero_bindings = {
            "cumulative_broadcasts": "initialization_broadcasts",
            "cumulative_directed_messages": "initialization_directed_messages",
            "cumulative_communication_scalars": "initialization_communication_scalars",
        }
        for key, summary_key in round_zero_bindings.items():
            if _numeric_series(trajectory, key)[0] != float(
                communication.get(summary_key, float("nan"))
            ):
                raise ExperimentContractError(
                    f"{method_id} trajectory.{key} round 0 must match {summary_key}"
                )
        expected_compute_zero = (
            float(computation.get("initial_cache_cost_entries", float("nan")))
            + float(computation.get("objective_cost_entries_per_evaluation", float("nan")))
        )
    for key in zero_at_round_zero:
        if _numeric_series(trajectory, key)[0] != 0.0:
            raise ExperimentContractError(
                f"{method_id} trajectory.{key} native round 0 must be zero"
            )
    if (
        not math.isfinite(expected_compute_zero)
        or _numeric_series(trajectory, "cumulative_compute_cost_entries")[0]
        != expected_compute_zero
    ):
        raise ExperimentContractError(
            f"{method_id} cumulative compute native round 0 does not match initialization"
        )
    return keys


def _validate_run(run: Mapping[str, Any]) -> dict[str, Any]:
    method_id = str(run.get("method_id", ""))
    trajectory = run.get("trajectory")
    extra = run.get("extra")
    if not isinstance(trajectory, dict) or not isinstance(extra, dict):
        raise ExperimentContractError(f"{method_id} is missing trajectory or extra audit data")
    if trajectory.get("rounds") != EXPECTED_ROUNDS:
        raise ExperimentContractError(f"{method_id} rounds must be exactly 0..500")
    for key in ("objective_values", "consensus_residual", "weight_update_residual"):
        _numeric_series(trajectory, key)
    if float(trajectory["weight_update_residual"][0]) != 0.0:
        raise ExperimentContractError(f"{method_id} native round 0 must have zero update residual")
    cumulative_keys = _validate_cumulative_trajectory(run, trajectory, method_id)
    if extra.get("claim_tier") != "controlled-baseline":
        raise ExperimentContractError(f"{method_id} claim tier must be controlled-baseline")
    if extra.get("readout_type") != "offline_network_mean":
        raise ExperimentContractError(f"{method_id} readout must be offline_network_mean")
    if extra.get("centralized_at_evaluation") is not True:
        raise ExperimentContractError(f"{method_id} evaluation must be marked centralized")
    if int(extra.get("requested_rounds", -1)) != 500 or int(extra.get("completed_rounds", -1)) != 500:
        raise ExperimentContractError(f"{method_id} must complete all 500 outer rounds")
    if str(dict(run.get("objective", {})).get("source", "")).lower() != "emd":
        raise ExperimentContractError(f"{method_id} objective source must be exact EMD")

    evidence: dict[str, Any] = {
        "method_id": method_id,
        "rounds": 500,
        "native_round_zero": True,
        "cumulative_fields": cumulative_keys,
    }
    if method_id == BAHERI_ID:
        initialization = extra.get("initialization_equations")
        if not isinstance(initialization, dict) or initialization.get("z") != "s":
            raise ExperimentContractError("Baheri native round 0 initialization audit is missing")
        cap_hit_rate = float(extra.get("cap_hit_rate", float("nan")))
        if not math.isfinite(cap_hit_rate) or not 0.0 <= cap_hit_rate <= 0.05:
            raise ExperimentContractError("Baheri cap_hit_rate must be finite and <= 0.05")
        evidence["cap_hit_rate"] = cap_hit_rate
    elif method_id == A2DWB_ID:
        if extra.get("numerical_audit_protocol") != A2DWB_NUMERICAL_AUDIT_PROTOCOL:
            raise ExperimentContractError(
                "A2DWB numerical audit protocol must be the frozen revision 2 protocol"
            )
        state_audit = extra.get("state_audit")
        if not isinstance(state_audit, dict):
            raise ExperimentContractError("A2DWB state_audit is missing")
        if state_audit.get("protocol") != A2DWB_NUMERICAL_AUDIT_PROTOCOL:
            raise ExperimentContractError(
                "A2DWB state_audit protocol must match the frozen revision 2 protocol"
            )
        expected_limits = {
            "max_expression_relative_error": A2DWB_MAX_EXPRESSION_RELATIVE_ERROR,
            "max_softmax_input_reconstruction_error": (
                A2DWB_MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
            ),
            "max_primal_weight_l1_reconstruction_error": (
                A2DWB_MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
            ),
        }
        if state_audit.get("limits") != expected_limits:
            raise ExperimentContractError(
                "A2DWB state_audit limits do not match the frozen revision 2 limits"
            )
        if state_audit.get("binding_metrics") != list(expected_limits):
            raise ExperimentContractError(
                "A2DWB state_audit binding metric schema drifted"
            )
        if state_audit.get("passes_numerical_audit") is not True:
            raise ExperimentContractError(
                "A2DWB state_audit did not pass its direct numerical error gate"
            )
        reference_precision = state_audit.get("reference_precision")
        if (
            not isinstance(reference_precision, Mapping)
            or reference_precision.get("dtype") != "longdouble"
            or int(reference_precision.get("bits", -1)) <= 53
            or int(reference_precision.get("float64_bits", -1)) != 53
            or not 0.0
            < float(reference_precision.get("eps", float("nan")))
            < 2.0**-52
        ):
            raise ExperimentContractError(
                "A2DWB state_audit extended reference precision is invalid"
            )
        if int(state_audit.get("raw_state_nonfinite_count", -1)) != 0:
            raise ExperimentContractError("A2DWB raw-state nonfinite count must be zero")
        if int(state_audit.get("simplex_fallback_count", -1)) != 0:
            raise ExperimentContractError("A2DWB simplex fallback count must be zero")
        checkpoints = state_audit.get("checkpoints")
        if not isinstance(checkpoints, list) or len(checkpoints) != len(EXPECTED_ROUNDS):
            raise ExperimentContractError(
                "A2DWB state_audit.checkpoints must contain exactly 501 checkpoints"
            )
        for expected_round, checkpoint in zip(EXPECTED_ROUNDS, checkpoints):
            if not isinstance(checkpoint, Mapping):
                raise ExperimentContractError("A2DWB state audit checkpoint must be a mapping")
            if checkpoint.get("round") != expected_round:
                raise ExperimentContractError(
                    "A2DWB state audit checkpoint rounds must be exactly 0..500"
                )
            for field in A2DWB_STATE_CHECKPOINT_FIELDS:
                if field not in checkpoint:
                    raise ExperimentContractError(
                        f"A2DWB state audit checkpoint is missing {field}"
                    )
                value = float(checkpoint[field])
                if not math.isfinite(value):
                    raise ExperimentContractError(
                        f"A2DWB state audit checkpoint {field} must be finite"
                    )
        aggregate_specs = {
            "max_simplex_sum_error": (
                max,
                A2DWB_MAX_SIMPLEX_SUM_ERROR,
                "at most",
            ),
            "min_primal_weight": (
                min,
                A2DWB_MIN_PRIMAL_WEIGHT,
                "at least",
            ),
            "max_cancellation_ratio": (
                max,
                None,
                None,
            ),
            "max_centered_normwise_condition_proxy": (
                max,
                None,
                None,
            ),
            "max_expression_relative_error": (
                max,
                A2DWB_MAX_EXPRESSION_RELATIVE_ERROR,
                "at most",
            ),
            "max_softmax_input_reconstruction_error": (
                max,
                A2DWB_MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR,
                "at most",
            ),
            "max_primal_weight_l1_reconstruction_error": (
                max,
                A2DWB_MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR,
                "at most",
            ),
        }
        aggregate_values: dict[str, float] = {}
        for field, (reducer, boundary, direction) in aggregate_specs.items():
            if field not in state_audit:
                raise ExperimentContractError(f"A2DWB state_audit is missing {field}")
            value = float(state_audit[field])
            if not math.isfinite(value):
                raise ExperimentContractError(f"A2DWB state_audit.{field} must be finite")
            checkpoint_extreme = reducer(float(item[field]) for item in checkpoints)
            if value != checkpoint_extreme:
                raise ExperimentContractError(
                    f"A2DWB state_audit.{field} must match its checkpoint extreme"
                )
            if boundary is not None:
                within_boundary = (
                    value >= boundary if direction == "at least" else value <= boundary
                )
                if not within_boundary:
                    raise ExperimentContractError(
                        f"A2DWB state_audit.{field} must be {direction} {boundary}"
                    )
            aggregate_values[field] = value
        condition_proxy = state_audit.get("state_decomposition_condition_proxy")
        if (
            not isinstance(condition_proxy, Mapping)
            or condition_proxy.get("metric") != "max_cancellation_ratio"
            or condition_proxy.get("binding") is not False
            or float(condition_proxy.get("max", float("nan")))
            != aggregate_values["max_cancellation_ratio"]
        ):
            raise ExperimentContractError(
                "A2DWB legacy cancellation proxy must be retained as non-binding telemetry"
            )
        activation_summary = state_audit.get("activation_summary")
        if (
            not isinstance(activation_summary, Mapping)
            or int(activation_summary.get("activation_count", -1)) != 500 * 1024
        ):
            raise ExperimentContractError(
                "A2DWB activation-level numerical audit must cover all 512000 activations"
            )
        for field in (
            "max_centered_normwise_condition_proxy",
            "max_expression_relative_error",
            "max_softmax_input_reconstruction_error",
            "max_primal_weight_l1_reconstruction_error",
            "max_cancellation_ratio",
        ):
            activation_value = float(activation_summary.get(field, float("nan")))
            if (
                not math.isfinite(activation_value)
                or activation_value < 0.0
                or activation_value > aggregate_values[field]
            ):
                raise ExperimentContractError(
                    f"A2DWB activation-level {field} is not covered by checkpoint extrema"
                )
        qualification = extra.get("training_only_gamma_qualification")
        qualification_hash = (
            qualification.get("artifact_sha256") if isinstance(qualification, dict) else None
        )
        if not _is_sha256(qualification_hash):
            raise ExperimentContractError("A2DWB qualification hash is missing")
        evidence["qualification_sha256"] = qualification_hash
        evidence["state_audit_nonfinite_count"] = 0
        evidence["state_audit_fallback_count"] = 0
        evidence.update(aggregate_values)
    return evidence


def validate_metrics(
    metrics_path: Path,
    *,
    expected_seed: int,
    expected_qualification_sha256: str | None = None,
) -> dict[str, Any]:
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentContractError(f"cannot read metrics {_display_path(metrics_path)}: {exc}") from exc
    if not isinstance(metrics, dict):
        raise ExperimentContractError("metrics root must be a JSON object")
    _require_finite(metrics)
    resolved = metrics.get("resolved_config")
    if not isinstance(resolved, dict):
        raise ExperimentContractError("metrics is missing resolved_config")
    setting = dict(resolved.get("measure_setting", {}))
    graph = dict(resolved.get("graph", {}))
    expected_seeds = {
        "data_seed": int(expected_seed),
        "train_sample_seed": int(expected_seed) + 1,
        "eval_sample_seed": int(expected_seed) + 2,
    }
    if int(resolved.get("seed", -1)) != int(expected_seed):
        raise ExperimentContractError("resolved seed does not match the job")
    if any(int(setting.get(key, -1)) != value for key, value in expected_seeds.items()):
        raise ExperimentContractError("resolved measure seeds do not match the Figure 3 convention")
    if int(graph.get("seed", -1)) != int(expected_seed) + 20:
        raise ExperimentContractError("resolved graph seed does not match the Figure 3 convention")
    thread_environment = metrics.get("thread_environment")
    if thread_environment != THREAD_ENV:
        raise ExperimentContractError("metrics thread environment is not the frozen CPU-only environment")
    runs = metrics.get("runs")
    if not isinstance(runs, list) or len(runs) != 2 or not all(isinstance(run, dict) for run in runs):
        raise ExperimentContractError("metrics must contain exactly two baseline runs")
    method_ids = [str(run.get("method_id", "")) for run in runs]
    if set(method_ids) != EXPECTED_METHODS or len(set(method_ids)) != 2:
        raise ExperimentContractError("metrics must contain only Baheri and A2DWB")
    validations = [_validate_run(run) for run in runs]
    qualification_hash = next(
        item["qualification_sha256"] for item in validations if item["method_id"] == A2DWB_ID
    )
    if (
        expected_qualification_sha256 is not None
        and qualification_hash != expected_qualification_sha256
    ):
        raise ExperimentContractError("A2DWB qualification hash differs from the pre-run gate")
    return {
        "status": "passed",
        "seed": int(expected_seed),
        "method_ids": sorted(method_ids),
        "qualification_sha256": qualification_hash,
        "runs": validations,
    }


def _run_job(
    job: Job,
    *,
    qualification_sha256: str,
    source_contract_sha256: str,
) -> dict[str, Any]:
    environment = os.environ.copy()
    environment.update(THREAD_ENV)
    started = time.perf_counter()
    result = subprocess.run(
        list(job.command),
        cwd=PROJECT_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    elapsed_seconds = float(time.perf_counter() - started)
    record: dict[str, Any] = {
        "seed": job.seed,
        "command": list(job.command),
        "metrics_path": _display_path(job.metrics_path),
        "returncode": int(result.returncode),
        "elapsed_seconds": elapsed_seconds,
        "metrics_sha256": None,
        "source_contract_sha256": source_contract_sha256,
        "validation": {
            "status": "not_run",
            "source_contract_sha256": source_contract_sha256,
        },
    }
    if result.returncode != 0:
        record["validation"] = {
            "status": "failed",
            "error": result.stderr[-4000:],
            "source_contract_sha256": source_contract_sha256,
        }
        return record
    try:
        validation = validate_metrics(
            job.metrics_path,
            expected_seed=job.seed,
            expected_qualification_sha256=qualification_sha256,
        )
        validation["source_contract_sha256"] = source_contract_sha256
        record["metrics_sha256"] = _sha256(job.metrics_path)
        record["validation"] = validation
    except ExperimentContractError as exc:
        record["validation"] = {
            "status": "failed",
            "error": str(exc),
            "source_contract_sha256": source_contract_sha256,
        }
    return record


def _write_manifest(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _assert_fresh_protocol_v2_targets(
    *,
    output_root: Path,
    manifest_path: Path,
) -> None:
    resolved_output = output_root.resolve()
    resolved_manifest = manifest_path.resolve()
    legacy_root = LEGACY_FORMAL_ROOT.resolve()
    legacy_manifest = LEGACY_FORMAL_MANIFEST.resolve()
    if (
        resolved_output == legacy_root
        or resolved_output in legacy_root.parents
        or legacy_root in resolved_output.parents
        or resolved_manifest == legacy_manifest
        or legacy_root in resolved_manifest.parents
    ):
        raise ExperimentContractError(
            "formal protocol-v2 targets must not collide with immutable legacy formal evidence"
        )
    if output_root.exists():
        raise ExperimentContractError(
            f"formal protocol-v2 output root already exists: {output_root}"
        )
    if manifest_path.exists():
        raise ExperimentContractError(
            f"formal protocol-v2 manifest already exists: {manifest_path}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_parallel <= 0:
        parser.error("--max-parallel must be positive")

    config_path = args.config.resolve()
    output_root = args.output_root.resolve()
    manifest_path = args.manifest.resolve() if args.manifest is not None else output_root / "manifest.json"
    _assert_fresh_protocol_v2_targets(
        output_root=output_root,
        manifest_path=manifest_path,
    )
    frozen_source_contract = _build_source_contract(config_path)
    source_contract_sha256 = str(frozen_source_contract["canonical_sha256"])
    qualification = qualification_gate(config_path)
    jobs = build_jobs(config_path=config_path, output_root=output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    if args.dry_run:
        records = [
            {
                "seed": job.seed,
                "command": list(job.command),
                "metrics_path": _display_path(job.metrics_path),
                "returncode": None,
                "elapsed_seconds": 0.0,
                "metrics_sha256": None,
                "source_contract_sha256": source_contract_sha256,
                "validation": {
                    "status": "dry_run",
                    "source_contract_sha256": source_contract_sha256,
                },
            }
            for job in jobs
        ]
        source_contract_verification = {
            "status": "not_run_dry_run",
            "expected_canonical_sha256": source_contract_sha256,
            "observed_canonical_sha256": None,
        }
    else:
        records = []
        with ThreadPoolExecutor(max_workers=args.max_parallel) as executor:
            futures = {
                executor.submit(
                    _run_job,
                    job,
                    qualification_sha256=str(qualification["artifact_sha256"]),
                    source_contract_sha256=source_contract_sha256,
                ): job
                for job in jobs
            }
            for future in as_completed(futures):
                records.append(future.result())
        records.sort(key=lambda item: int(item["seed"]))
        source_contract_verification = _verify_source_contract(
            frozen_source_contract,
            config_path,
        )

    manifest = {
        "experiment": "figure3_added_controlled_baselines",
        "claim_tier": "controlled-baseline",
        "dry_run": bool(args.dry_run),
        "config": _display_path(config_path),
        "output_root": _display_path(output_root),
        "max_parallel": int(args.max_parallel),
        "thread_environment": THREAD_ENV,
        "qualification": qualification,
        "source_contract": {
            **frozen_source_contract,
            "post_run_verification": source_contract_verification,
        },
        "jobs": records,
        "postprocessing": {
            "merged": False,
            "plotted": False,
            "appendix_written": False,
        },
    }
    _write_manifest(manifest_path, manifest)
    print(json.dumps({"manifest": str(manifest_path)}, sort_keys=True))
    jobs_passed = all(
        item["validation"]["status"] in {"passed", "dry_run"} for item in records
    )
    source_contract_passed = source_contract_verification["status"] in {
        "passed",
        "not_run_dry_run",
    }
    return 0 if jobs_passed and source_contract_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
