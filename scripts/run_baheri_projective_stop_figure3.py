"""Run and validate the five-seed Baheri projective-stop Figure 3 repair.

This is a controlled fixed-support adaptation, not a paper-exact reproduction.
It reruns only Baheri--Vahid; the other five Figure 3 methods remain frozen.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "configs" / "decentralized_baseline_added_algorithms_1024.yaml"
RUNNER = PROJECT_ROOT / "scripts" / "run_decentralized_baseline_comparison.py"
BAHERI_SOURCE = PROJECT_ROOT / "src" / "decentralized_wb" / "baselines" / "baheri2025.py"
COMMON_SOURCE = PROJECT_ROOT / "src" / "decentralized_wb" / "baselines" / "common.py"
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "tmp"
    / "figure3_added_baselines"
    / "baheri_run"
)
METRICS_FILENAME = "baseline_comparison_metrics.json"
SEEDS = (3407, 3419, 3431, 3443, 3457)
METHOD_ID = "baheri_2025_log_gossip_sinkhorn"
DISABLED_CONTROLLED_METHOD_ID = "zhang_2023_a2dwb"
EXPECTED_NUM_NODES = 1024
EXPECTED_SUPPORT_SIZE = 64
EXPECTED_DIRECTED_MESSAGES_PER_ROUND = 19_456
EXPECTED_METRIC = "projective_log_scaling_residual"
EXPECTED_TOLERANCE = 1.0e-6
EXPECTED_PATIENCE = 2
EXPECTED_MIN_ROUNDS = 1
EXPECTED_INITIALIZATION = "shared_uniform"
EXPECTED_MONITORING_ROUND_LIMIT = None
SOURCE_CONTRACT_SCHEMA = "baheri_projective_stop_source_contract_v3"
MANIFEST_SCHEMA = "baheri_projective_stop_formal_manifest_v2"
MANIFEST_EXPERIMENT = (
    "figure3_baheri_shared_uniform_projective_stop_outer_only"
)
THREAD_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
SOURCE_PATHS = {
    "formal_config": CONFIG,
    "baseline_runner": RUNNER,
    "orchestrator": Path(__file__).resolve(),
    "project_dependencies": PROJECT_ROOT / "pyproject.toml",
    "baseline_package": PROJECT_ROOT / "src" / "decentralized_wb" / "baselines" / "__init__.py",
    "baheri2025": BAHERI_SOURCE,
    "baseline_common": COMMON_SOURCE,
    "agent_parallel": PROJECT_ROOT / "src" / "decentralized_wb" / "agent_parallel.py",
    "continuous_measures": PROJECT_ROOT / "src" / "decentralized_wb" / "continuous.py",
    "distributions": PROJECT_ROOT / "src" / "decentralized_wb" / "distributions.py",
    "experiment_artifacts": PROJECT_ROOT / "src" / "decentralized_wb" / "experiment_artifacts.py",
    "gossip": PROJECT_ROOT / "src" / "decentralized_wb" / "gossip.py",
    "graph": PROJECT_ROOT / "src" / "decentralized_wb" / "graph.py",
    "initialization": PROJECT_ROOT / "src" / "decentralized_wb" / "initialization.py",
    "interpolate": PROJECT_ROOT / "src" / "decentralized_wb" / "interpolate.py",
    "metrics": PROJECT_ROOT / "src" / "decentralized_wb" / "metrics.py",
    "mixing": PROJECT_ROOT / "src" / "decentralized_wb" / "mixing.py",
    "ot_solver": PROJECT_ROOT / "src" / "decentralized_wb" / "ot_solver.py",
    "runner": PROJECT_ROOT / "src" / "decentralized_wb" / "runner.py",
    "synthetic_data": PROJECT_ROOT / "src" / "decentralized_wb" / "synthetic_sharp_features.py",
}
RUNTIME_DISTRIBUTIONS = ("numpy", "scipy", "POT", "PyYAML")


class ExperimentContractError(RuntimeError):
    """Raised when a projective-stop formal artifact fails closed."""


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
        return str(path.resolve())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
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


def _artifact_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": _display_path(resolved),
        "sha256": _sha256(resolved),
        "size_bytes": int(resolved.stat().st_size),
    }


def _source_contract(
    paths: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    selected = SOURCE_PATHS if paths is None else paths
    files = [
        {"role": role, **_artifact_record(path)}
        for role, path in sorted(selected.items())
    ]
    canonical = {
        "schema": SOURCE_CONTRACT_SCHEMA,
        "files": files,
        "runtime_environment": {
            "python_implementation": platform.python_implementation(),
            "python_version": platform.python_version(),
            "packages": {
                distribution: metadata.version(distribution)
                for distribution in RUNTIME_DISTRIBUTIONS
            },
        },
    }
    return {**canonical, "canonical_sha256": _canonical_sha256(canonical)}


def _job_command(
    *,
    seed: int,
    config_path: Path,
    output_dir: Path,
    python: str,
) -> tuple[str, ...]:
    command = [
        python,
        str(RUNNER),
        "--config",
        str(config_path),
        "--output-dir",
        str(output_dir),
    ]
    overrides: dict[str, Any] = {
        "seed": int(seed),
        "measure_setting.data_seed": int(seed),
        "measure_setting.train_sample_seed": int(seed) + 1,
        "measure_setting.eval_sample_seed": int(seed) + 2,
        "graph.seed": int(seed) + 20,
        f"baselines.{DISABLED_CONTROLLED_METHOD_ID}.enabled": False,
    }
    for key, value in overrides.items():
        command.extend(("--override", f"{key}={json.dumps(value)}"))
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
                seed=int(seed),
                config_path=config_path,
                output_dir=output_root / f"seed_{int(seed)}" / "run",
                python=python,
            ),
        )
        for seed in seeds
    ]


def _command_for_manifest(command: Sequence[str]) -> list[str]:
    """Serialize one replayable logical command without rewriting overrides."""
    serialized = list(command)
    if not serialized:
        raise ExperimentContractError("job command must be nonempty")
    serialized[0] = "python"
    if len(serialized) > 1:
        serialized[1] = _display_path(Path(serialized[1]))
    for flag in ("--config", "--output-dir"):
        positions = [index for index, token in enumerate(serialized) if token == flag]
        if len(positions) != 1 or positions[0] + 1 >= len(serialized):
            raise ExperimentContractError(
                f"job command must contain exactly one {flag} value"
            )
        value_index = positions[0] + 1
        serialized[value_index] = _display_path(Path(serialized[value_index]))
    return serialized


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentContractError(f"cannot read metrics {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ExperimentContractError("metrics root must be a mapping")
    return payload


def _finite_series(
    payload: Mapping[str, Any],
    field: str,
    *,
    length: int,
) -> list[float]:
    raw = payload.get(field)
    if not isinstance(raw, list) or len(raw) != length:
        raise ExperimentContractError(
            f"trajectory.{field} must contain exactly {length} checkpoints"
        )
    values = [float(value) for value in raw]
    if not all(math.isfinite(value) for value in values):
        raise ExperimentContractError(f"trajectory.{field} must be finite")
    return values


def _monotone_int_series(
    payload: Mapping[str, Any],
    field: str,
    *,
    length: int,
) -> list[int]:
    raw = payload.get(field)
    if not isinstance(raw, list) or len(raw) != length:
        raise ExperimentContractError(
            f"trajectory.{field} must contain exactly {length} checkpoints"
        )
    values: list[int] = []
    for value in raw:
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ExperimentContractError(
                f"trajectory.{field} must contain integer-valued checkpoints"
            ) from exc
        if not math.isfinite(numeric) or not numeric.is_integer():
            raise ExperimentContractError(
                f"trajectory.{field} must contain integer-valued checkpoints"
            )
        values.append(int(numeric))
    if any(value < 0 for value in values) or any(
        right < left for left, right in zip(values, values[1:])
    ):
        raise ExperimentContractError(
            f"trajectory.{field} must be nonnegative and monotone"
        )
    return values


def _int_series(
    payload: Mapping[str, Any],
    field: str,
    *,
    length: int,
) -> list[int]:
    raw = payload.get(field)
    if not isinstance(raw, list) or len(raw) != length:
        raise ExperimentContractError(
            f"trajectory.{field} must contain exactly {length} checkpoints"
        )
    values: list[int] = []
    for value in raw:
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ExperimentContractError(
                f"trajectory.{field} must contain integer-valued checkpoints"
            ) from exc
        if not math.isfinite(numeric) or not numeric.is_integer():
            raise ExperimentContractError(
                f"trajectory.{field} must contain integer-valued checkpoints"
            )
        values.append(int(numeric))
    return values


def _close(left: float, right: float, *, atol: float = 1.0e-12) -> bool:
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=atol)


def _first_valid_projective_stop(
    residuals: Sequence[float],
) -> bool:
    values = [float(value) for value in residuals]
    required = max(EXPECTED_MIN_ROUNDS, EXPECTED_PATIENCE)
    if len(values) < required:
        return False
    if not all(
        value <= EXPECTED_TOLERANCE
        for value in values[-EXPECTED_PATIENCE:]
    ):
        return False
    previous = values[:-1]
    return not (
        len(previous) >= required
        and all(
            value <= EXPECTED_TOLERANCE
            for value in previous[-EXPECTED_PATIENCE:]
        )
    )


def validate_metrics_payload(
    metrics: Mapping[str, Any],
    *,
    expected_seed: int,
) -> dict[str, Any]:
    resolved = metrics.get("resolved_config")
    if not isinstance(resolved, Mapping) or int(resolved.get("seed", -1)) != int(
        expected_seed
    ):
        raise ExperimentContractError("resolved seed does not match the job")
    measure = resolved.get("measure_setting")
    graph = resolved.get("graph")
    support = resolved.get("fixed_support")
    baselines = resolved.get("baselines")
    budget = resolved.get("budget")
    evaluation = resolved.get("evaluation")
    if (
        not isinstance(measure, Mapping)
        or measure.get("mode") != "kroshnin_2019_truncated_gaussians"
        or int(measure.get("num_measures", -1)) != EXPECTED_NUM_NODES
        or int(measure.get("dimension", -1)) != 2
        or int(measure.get("data_seed", -1)) != int(expected_seed)
        or int(measure.get("train_sample_seed", -1)) != int(expected_seed) + 1
        or int(measure.get("eval_sample_seed", -1)) != int(expected_seed) + 2
        or not isinstance(graph, Mapping)
        or graph.get("topology") != "exponential"
        or graph.get("mixing_method") != "metropolis"
        or int(graph.get("seed", -1)) != int(expected_seed) + 20
        or not isinstance(support, Mapping)
        or support.get("grid_shape") != [8, 8]
        or not isinstance(baselines, Mapping)
        or not isinstance(budget, Mapping)
        or int(budget.get("rounds", -1)) != 500
        or not isinstance(budget.get("convergence"), Mapping)
        or budget["convergence"].get("enabled") is not False
        or not isinstance(evaluation, Mapping)
        or evaluation.get("objective_solver") != "emd"
        or float(evaluation.get("sinkhorn_reg", math.nan)) != 0.05
    ):
        raise ExperimentContractError("shared Figure 3 data/support/graph contract changed")
    method_config = baselines.get(METHOD_ID)
    disabled_config = baselines.get(DISABLED_CONTROLLED_METHOD_ID)
    if (
        not isinstance(method_config, Mapping)
        or method_config.get("enabled") is not True
        or method_config.get("convergence_metric") != EXPECTED_METRIC
        or float(method_config.get("convergence_tolerance", math.nan))
        != EXPECTED_TOLERANCE
        or int(method_config.get("convergence_patience", -1)) != EXPECTED_PATIENCE
        or int(method_config.get("min_rounds", -1)) != EXPECTED_MIN_ROUNDS
        or float(method_config.get("epsilon", math.nan)) != 0.08
        or float(method_config.get("ridge", math.nan)) != 1.0e-12
        or float(method_config.get("event_threshold", math.nan)) != 0.0
        or method_config.get("quantization_bits") is not None
        or float(method_config.get("message_clip_min", math.nan)) != -50.0
        or float(method_config.get("message_clip_max", math.nan)) != 50.0
        or float(method_config.get("inner_tolerance", math.nan)) != 1.0e-6
        or int(method_config.get("inner_step_cap", -1)) != 64
        or method_config.get("initialization") != EXPECTED_INITIALIZATION
        or method_config.get("inner_objective_monitoring_round_limit")
        is not EXPECTED_MONITORING_ROUND_LIMIT
        or not isinstance(disabled_config, Mapping)
        or disabled_config.get("enabled") is not False
    ):
        raise ExperimentContractError("Baheri projective-stop method contract changed")
    if metrics.get("thread_environment") != THREAD_ENV:
        raise ExperimentContractError("thread/device environment changed")

    runs = [run for run in metrics.get("runs", []) if isinstance(run, Mapping)]
    if len(runs) != 1 or runs[0].get("method_id") != METHOD_ID:
        raise ExperimentContractError("formal repair must contain only Baheri--Vahid")
    run = runs[0]
    trajectory = run.get("trajectory")
    extra = run.get("extra")
    communication = run.get("communication")
    if not isinstance(trajectory, Mapping) or not isinstance(extra, Mapping):
        raise ExperimentContractError("Baheri run is missing trajectory/extra")
    if not isinstance(communication, Mapping):
        raise ExperimentContractError("Baheri run is missing communication audit")

    common_initialization = metrics.get("common_initialization")
    if (
        not isinstance(common_initialization, Mapping)
        or common_initialization.get("method")
        != "shared_fixed_support_uniform_initialization"
        or common_initialization.get("grid_shape") != [8, 8]
        or int(common_initialization.get("support_count", -1))
        != EXPECTED_SUPPORT_SIZE
        or common_initialization.get("objective_solver") != "emd"
    ):
        raise ExperimentContractError(
            "shared uniform initialization contract is missing"
        )
    common_initial_objective = float(
        common_initialization.get("initial_wb_objective", math.nan)
    )
    if not math.isfinite(common_initial_objective):
        raise ExperimentContractError(
            "shared uniform initial objective must be finite"
        )

    completed = int(extra.get("completed_rounds", -1))
    checkpoint_count = completed + 1
    if (
        int(extra.get("requested_rounds", -1)) != 500
        or completed < max(EXPECTED_MIN_ROUNDS, EXPECTED_PATIENCE)
        or extra.get("converged") is not True
        or extra.get("convergence_metric") != EXPECTED_METRIC
        or float(extra.get("convergence_tolerance", math.nan))
        != EXPECTED_TOLERANCE
        or int(extra.get("convergence_patience", -1)) != EXPECTED_PATIENCE
        or int(extra.get("min_rounds", -1)) != EXPECTED_MIN_ROUNDS
        or extra.get("stopping_reason") != f"{EXPECTED_METRIC}_tolerance"
    ):
        raise ExperimentContractError(
            "Baheri did not stop under the configured projective policy"
        )
    if trajectory.get("rounds") != list(range(checkpoint_count)):
        raise ExperimentContractError("Baheri native outer checkpoints are incomplete")
    projective = _finite_series(
        trajectory,
        "projective_log_scaling_residual",
        length=checkpoint_count,
    )
    raw = _finite_series(
        trajectory,
        "raw_log_scaling_max_abs_delta",
        length=checkpoint_count,
    )
    convergence = _finite_series(
        trajectory,
        "convergence_residual_values",
        length=checkpoint_count,
    )
    if (
        projective != convergence
        or projective[0] != 0.0
        or raw[0] != 0.0
        or trajectory.get("convergence_metric") != EXPECTED_METRIC
        or not _first_valid_projective_stop(projective[1:])
        or raw[-1] <= EXPECTED_TOLERANCE
    ):
        raise ExperimentContractError(
            "projective patience/gauge audit does not prove the first valid stop"
        )

    objective_values = _finite_series(
        trajectory,
        "objective_values",
        length=checkpoint_count,
    )
    for field in (
        "consensus_residual",
        "weight_update_residual",
        "cumulative_runtime_seconds",
    ):
        _finite_series(trajectory, field, length=checkpoint_count)
    if not _close(objective_values[0], common_initial_objective):
        raise ExperimentContractError(
            "algorithm Round 0 differs from the common uniform objective"
        )

    raw_inner_steps = extra.get("actual_inner_steps_per_round")
    inner_residuals = extra.get("inner_consensus_residual_per_round")
    active = extra.get("active_broadcasts_per_round")
    if (
        not isinstance(raw_inner_steps, list)
        or len(raw_inner_steps) != completed
        or not isinstance(inner_residuals, list)
        or len(inner_residuals) != completed
        or active != [EXPECTED_NUM_NODES] * completed
    ):
        raise ExperimentContractError("inner consensus/event prefix changed")
    inner_steps: list[int] = []
    for value in raw_inner_steps:
        numeric = float(value)
        if (
            not math.isfinite(numeric)
            or not numeric.is_integer()
            or not 1 <= int(numeric) <= 64
        ):
            raise ExperimentContractError(
                "inner step counts must be positive integers within the cap"
            )
        inner_steps.append(int(numeric))
    if any(
        not math.isfinite(float(value))
        or float(value) > EXPECTED_TOLERANCE
        for value in inner_residuals
    ):
        raise ExperimentContractError("inner consensus tolerance was not reached")

    display_rounds = _finite_series(
        trajectory,
        "cumulative_communication_rounds",
        length=checkpoint_count,
    )
    expected_display_rounds = [0]
    for steps in inner_steps:
        expected_display_rounds.append(expected_display_rounds[-1] + steps)
    total_display_rounds = expected_display_rounds[-1]
    if display_rounds != [float(value) for value in expected_display_rounds]:
        raise ExperimentContractError(
            "outer checkpoints do not equal cumulative communication rounds"
        )
    directed_per_round = int(
        communication.get("num_directed_messages_per_gossip", -1)
    )
    if directed_per_round != EXPECTED_DIRECTED_MESSAGES_PER_ROUND:
        raise ExperimentContractError(
            "full-network directed-message normalization changed"
        )
    expected_outer_messages = [
        int(round_value * directed_per_round)
        for round_value in expected_display_rounds
    ]
    expected_outer_scalars = [
        int(value * EXPECTED_SUPPORT_SIZE)
        for value in expected_outer_messages
    ]
    cumulative_messages = _monotone_int_series(
        trajectory,
        "cumulative_directed_messages",
        length=checkpoint_count,
    )
    cumulative_scalars = _monotone_int_series(
        trajectory,
        "cumulative_communication_scalars",
        length=checkpoint_count,
    )
    if (
        cumulative_messages != expected_outer_messages
        or cumulative_scalars != expected_outer_scalars
        or int(communication.get("directed_messages", -1))
        != expected_outer_messages[-1]
        or int(communication.get("communication_scalars", -1))
        != expected_outer_scalars[-1]
        or float(communication.get("communication_round_equivalents", math.nan))
        != float(total_display_rounds)
        or int(communication.get("actual_inner_steps", -1))
        != total_display_rounds
        or int(communication.get("outer_event_directed_messages", -1))
        != completed * directed_per_round
        or int(communication.get("first_inner_step_directed_messages", -1))
        != completed * directed_per_round
        or int(communication.get("event_only_directed_messages", -1)) != 0
    ):
        raise ExperimentContractError("communication stop checkpoint is inconsistent")

    if "communication_checkpoints" in trajectory:
        raise ExperimentContractError(
            "inner-gossip objective checkpoints must not be recorded"
        )
    final_objective = float(run.get("final_wb_objective", math.nan))
    if (
        not math.isfinite(final_objective)
        or not _close(final_objective, objective_values[-1])
    ):
        raise ExperimentContractError(
            "outer-checkpoint terminal objective is inconsistent"
        )

    alignment = extra.get("paper_constraint_alignment")
    initialization_audit = extra.get("initialization_audit")
    stopping = extra.get("outer_stopping_semantics")
    projective_per_round = extra.get(
        "projective_log_scaling_residual_per_round"
    )
    raw_per_round = extra.get("raw_log_scaling_max_abs_delta_per_round")
    convergence_per_round = extra.get("convergence_residual_values_per_round")
    if (
        extra.get("initialization") != EXPECTED_INITIALIZATION
        or extra.get("communication_checkpoint_semantics") != "not_recorded"
        or extra.get("result_weights_source")
        != "exp_normalized_arithmetic_mean_of_log_states_at_completed_outer_checkpoint"
        or extra.get("offline_consensus_aggregation")
        != "paper_shared_candidate_exp_normalize_mean_log_state_after_inner_consensus"
        or not isinstance(initialization_audit, Mapping)
        or initialization_audit.get("schema")
        != "baheri_initialization_audit_v1"
        or initialization_audit.get("requested_mode")
        != EXPECTED_INITIALIZATION
        or initialization_audit.get("algorithm_round_zero_log_scaling")
        != "all_zero_local_constant"
        or initialization_audit.get("algorithm_round_zero_weights")
        != "uniform_one_over_support_size"
        or initialization_audit.get("round_zero_is_shared_uniform") is not True
        or initialization_audit.get(
            "round_zero_objective_uses_actual_algorithm_state"
        )
        is not True
        or initialization_audit.get("round_zero_requires_central_aggregation")
        is not False
        or int(initialization_audit.get("round_zero_directed_messages", -1))
        != 0
        or int(
            initialization_audit.get(
                "initial_neighbor_cache_directed_messages",
                -1,
            )
        )
        != 0
        or initialization_audit.get("paper_native_initial_s_preserved")
        is not True
        or initialization_audit.get("paper_native_s_last_preserved")
        is not True
        or initialization_audit.get("paper_native_neighbor_cache_preserved")
        is not True
        or initialization_audit.get("paper_algorithm_one_initialization_exact")
        is not False
        or not _close(
            float(initialization_audit.get("round_zero_weight_min", math.nan)),
            1.0 / EXPECTED_SUPPORT_SIZE,
            atol=1.0e-15,
        )
        or not _close(
            float(initialization_audit.get("round_zero_weight_max", math.nan)),
            1.0 / EXPECTED_SUPPORT_SIZE,
            atol=1.0e-15,
        )
        or not isinstance(alignment, Mapping)
        or alignment.get("common_fixed_support") is not True
        or alignment.get("uniform_agent_weight") is not True
        or float(alignment.get("entropic_epsilon", math.nan)) != 0.08
        or float(alignment.get("ridge", math.nan)) != 1.0e-12
        or alignment.get("graph_doubly_stochastic_validated") is not True
        or alignment.get("graph_undirected_symmetric") is not True
        or alignment.get("graph_connected") is not True
        or alignment.get("always_gossip_delta_zero") is not True
        or alignment.get("full_precision_packets") is not True
        or alignment.get("paper_native_initialization") is not False
        or alignment.get("shared_uniform_comparison_initialization") is not True
        or alignment.get("same_free_support_feasible_set_as_ours") is not False
        or not isinstance(stopping, Mapping)
        or stopping.get("paper_eq14_raw_residual") != "max_abs(z_new-z_old)"
        or stopping.get("controlled_adaptation")
        != "hilbert_projective_log_scaling_residual"
        or stopping.get("controlled_residual")
        != "max_nodes(max(delta_z)-min(delta_z))"
        or stopping.get("stop_timing")
        != "immediately_after_completed_outer_iteration"
        or stopping.get("post_stop_updates") is not False
        or projective_per_round != projective[1:]
        or raw_per_round != raw[1:]
        or convergence_per_round != convergence[1:]
    ):
        raise ExperimentContractError(
            "shared initialization/constraint/controlled-stop disclosure is incomplete"
        )

    computation = run.get("computation")
    runtime = run.get("runtime")
    if (
        not isinstance(computation, Mapping)
        or int(computation.get("objective_eval_count", -1)) != checkpoint_count
        or not isinstance(runtime, Mapping)
        or "monitored_checkpoint_eval_count" in computation
        or "additional_diagnostic_objective_overhead_excluded" in runtime
    ):
        raise ExperimentContractError(
            "outer-only objective/resource audit is inconsistent"
        )
    return {
        "status": "passed",
        "seed": int(expected_seed),
        "method_id": METHOD_ID,
        "initialization": EXPECTED_INITIALIZATION,
        "round_zero_wb_objective": common_initial_objective,
        "completed_outer_rounds": completed,
        "inner_steps_per_outer_round": inner_steps,
        "display_communication_rounds": total_display_rounds,
        "outer_objective_checkpoint_count": checkpoint_count,
        "final_projective_residual": projective[-1],
        "final_raw_log_scaling_residual": raw[-1],
        "final_wb_objective": final_objective,
        "directed_messages": cumulative_messages[-1],
        "communication_scalars": cumulative_scalars[-1],
        "post_stop_updates": False,
    }


def validate_metrics(path: Path, *, expected_seed: int) -> dict[str, Any]:
    return validate_metrics_payload(_load_json(path), expected_seed=expected_seed)


def _run_job(
    job: Job,
    *,
    source_contract_sha256: str,
) -> dict[str, Any]:
    job.output_dir.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment.update(THREAD_ENV)
    start = time.perf_counter()
    completed = subprocess.run(
        job.command,
        cwd=PROJECT_ROOT,
        env=environment,
        check=False,
        text=True,
        capture_output=True,
    )
    elapsed_seconds = float(time.perf_counter() - start)
    if completed.returncode != 0:
        raise ExperimentContractError(
            f"seed {job.seed} failed with code {completed.returncode}: "
            f"{completed.stderr[-2000:]}"
        )
    validation = validate_metrics(job.metrics_path, expected_seed=job.seed)
    return {
        "seed": job.seed,
        "command": _command_for_manifest(job.command),
        "metrics": _artifact_record(job.metrics_path),
        "elapsed_seconds": elapsed_seconds,
        "source_contract_sha256": source_contract_sha256,
        "validation": validation,
    }


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ExperimentContractError("formal config must be a mapping")
    return payload


def _preflight(config_path: Path, output_root: Path, manifest_path: Path) -> None:
    if output_root.exists() or manifest_path.exists():
        raise ExperimentContractError(
            f"formal output must be fresh: {output_root}"
        )
    config = _load_yaml(config_path)
    method = dict(dict(config.get("baselines", {})).get(METHOD_ID, {}))
    expected = {
        "convergence_metric": EXPECTED_METRIC,
        "convergence_tolerance": EXPECTED_TOLERANCE,
        "convergence_patience": EXPECTED_PATIENCE,
        "min_rounds": EXPECTED_MIN_ROUNDS,
        "initialization": EXPECTED_INITIALIZATION,
        "inner_objective_monitoring_round_limit": (
            EXPECTED_MONITORING_ROUND_LIMIT
        ),
    }
    if any(method.get(field) != value for field, value in expected.items()):
        raise ExperimentContractError(
            "formal config lacks the shared-uniform outer-only objective contract"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--max-parallel", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_parallel <= 0:
        parser.error("--max-parallel must be positive")
    config_path = args.config.resolve()
    output_root = args.output_root.resolve()
    manifest_path = (
        args.manifest.resolve()
        if args.manifest is not None
        else output_root / "manifest.json"
    )
    _preflight(config_path, output_root, manifest_path)
    source_contract = _source_contract(
        {
            **SOURCE_PATHS,
            "formal_config": config_path,
        }
    )
    source_sha256 = str(source_contract["canonical_sha256"])
    jobs = build_jobs(config_path=config_path, output_root=output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    if args.dry_run:
        records = [
            {
                "seed": job.seed,
                "command": _command_for_manifest(job.command),
                "metrics": None,
                "elapsed_seconds": 0.0,
                "source_contract_sha256": source_sha256,
                "validation": {"status": "dry_run"},
            }
            for job in jobs
        ]
        post_run_source = {
            "status": "not_run_dry_run",
            "observed_canonical_sha256": None,
        }
    else:
        records = []
        with ThreadPoolExecutor(max_workers=args.max_parallel) as executor:
            futures = {
                executor.submit(
                    _run_job,
                    job,
                    source_contract_sha256=source_sha256,
                ): job
                for job in jobs
            }
            for future in as_completed(futures):
                records.append(future.result())
        records.sort(key=lambda item: int(item["seed"]))
        observed_source = _source_contract(
            {
                **SOURCE_PATHS,
                "formal_config": config_path,
            }
        )
        if observed_source != source_contract:
            raise ExperimentContractError("source contract changed during formal execution")
        post_run_source = {
            "status": "passed",
            "observed_canonical_sha256": observed_source["canonical_sha256"],
        }
    observed_completed_outer = {
        str(record["seed"]): record["validation"].get(
            "completed_outer_rounds"
        )
        for record in records
    }
    observed_display_rounds = {
        str(record["seed"]): record["validation"].get(
            "display_communication_rounds"
        )
        for record in records
    }
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "experiment": MANIFEST_EXPERIMENT,
        "claim_tier": "controlled-baseline",
        "paper_exact": False,
        "config": _artifact_record(config_path),
        "output_root": _display_path(output_root),
        "dry_run": bool(args.dry_run),
        "max_parallel": int(args.max_parallel),
        "thread_environment": THREAD_ENV,
        "parameter_contract": {
            "shared": (
                "1024 agents; identical measures/seeds/domain/64-location budget/"
                "exponential-Metropolis graph/exact-EMD evaluation"
            ),
            "method_native": (
                "fixed common support, epsilon=0.08 project-chosen controlled "
                "parameter, always-gossip delta=0, full precision"
            ),
            "controlled_initialization": (
                "every node starts from the same local z=0 / uniform 1/64 "
                "fixed-support weights used by the shared Figure 3 reference; "
                "this replaces the paper-native initial z only and requires "
                "zero centralized aggregation and zero initial messages"
            ),
            "paper_native_initialization_status": (
                "available in the implementation but not used in this "
                "fair-comparison experiment"
            ),
            "objective_trace": (
                "exact-EMD objective of normalize(exp(mean_i z_i)) only after "
                "each completed outer iteration, placed at its cumulative "
                "normalized communication Round; inner-gossip objectives are "
                "not evaluated, interpolated, monotone-filtered, or fed back"
            ),
            "nonalignable": (
                "Baheri fixed-support entropic feasible set differs from our "
                "free-support exact-EMD feasible set"
            ),
        },
        "stopping_contract": {
            "metric": EXPECTED_METRIC,
            "formula": "max_nodes(max(delta_z)-min(delta_z))",
            "tolerance": EXPECTED_TOLERANCE,
            "patience": EXPECTED_PATIENCE,
            "min_rounds": EXPECTED_MIN_ROUNDS,
            "stop_is_data_dependent": True,
            "observed_completed_outer_rounds_by_seed": observed_completed_outer,
            "observed_display_communication_rounds_by_seed": (
                observed_display_rounds
            ),
            "post_stop_updates": False,
            "paper_eq14_status": (
                "raw log-v infinity norm is additive-gauge dependent; this "
                "Hilbert/projective metric is an explicit controlled adaptation"
            ),
        },
        "source_contract": {
            **source_contract,
            "post_run_verification": post_run_source,
        },
        "jobs": records,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({"manifest": _display_path(manifest_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
