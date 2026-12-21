"""Run the controlled Figure 3 EMD-versus-Sinkhorn paired experiment.

The scientific configs are compared before runtime-only method selection is
applied. Each job runs in a separate CPU-only process and is resumable only
after semantic validation of its metrics artifact.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_1024.yaml"
VARIANT_CONFIG = PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_1024_sinkhorn.yaml"
SOURCE_ARCHIVE = PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "sinkhorn_variant" / "figure3"
MANIFEST_PATH = OUTPUT_ROOT / "manifest.json"
SUMMARY_PATH = OUTPUT_ROOT / "summary.json"
RUNNER = PROJECT_ROOT / "scripts" / "run_decentralized_baseline_comparison.py"
OT_SOLVER_SOURCE = PROJECT_ROOT / "src" / "decentralized_wb" / "ot_solver.py"
CORE_RUNNER_SOURCE = PROJECT_ROOT / "src" / "decentralized_wb" / "runner.py"
INTERPOLATE_SOURCE = PROJECT_ROOT / "src" / "decentralized_wb" / "interpolate.py"
METRICS_SOURCE = PROJECT_ROOT / "src" / "decentralized_wb" / "metrics.py"
AGENT_PARALLEL_SOURCE = PROJECT_ROOT / "src" / "decentralized_wb" / "agent_parallel.py"
PYPROJECT = PROJECT_ROOT / "pyproject.toml"
SOURCE_TREE_ROOT = PROJECT_ROOT / "src" / "decentralized_wb"
METRICS_FILENAME = "baseline_comparison_metrics.json"
RESOLVED_CONFIG_FILENAME = "resolved_config.yaml"
PROVENANCE_FILENAME = "sinkhorn_variant_provenance.json"
OURS_METHOD_ID = "ours_decentralized_free_support_itg"
ALL_METHOD_IDS = (
    OURS_METHOD_ID,
    "uribe_2018_distributed_agd",
    "dvurechenskii_2018_apdsgd",
    "kroshnin_2019_accelerated_dual",
    "baheri_2025_log_gossip_sinkhorn",
)
DEFAULT_SEEDS = (3407, 3419, 3431, 3443, 3457)
EXPECTED_AGENTS = 1024
EXPECTED_ROUNDS = 500
EXPECTED_UPDATE_CALLS = EXPECTED_AGENTS * EXPECTED_ROUNDS
EXPECTED_EVALUATION_SOLVER = "emd"
EXPECTED_TAU = 0.05
EXPECTED_SINKHORN_NUMERIC_CONTRACT = {
    "library": "POT",
    "method": "sinkhorn",
    "numItermax": 1000,
    "stopThr": 1.0e-9,
    "warn": True,
    "warmstart": None,
    "dtype": "float64",
    "cost_metric": "sqeuclidean",
    "cost_scaling": "none",
    "marginal_tol": 1.0e-6,
    "fallback_policy": "caller_controlled_allow_emd_fallback_default_true",
    "convergence_policy": "final_error_lt_stopThr_and_niter_lt_numItermax_minus_one",
    "iterations_semantics": "executed_iterations_equals_niter_plus_one",
}
STABLE_RELATIVE_GAP = 1.0e-3
CLAIM_TIER = "controlled_baseline"
THREAD_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
RUNTIME_ONLY_OVERRIDES = {
    f"baselines.{method_id}.enabled": False for method_id in ALL_METHOD_IDS if method_id != OURS_METHOD_ID
}
ALLOWED_METADATA_PATHS = {"claim_tier", "requested_change", "output_dir"}


class ExperimentContractError(RuntimeError):
    """Raised when a config, existing artifact, or result violates the experiment contract."""


@dataclass(frozen=True)
class Job:
    solver: str
    seed: int
    config_path: Path
    output_dir: Path
    log_path: Path
    command: tuple[str, ...]

    @property
    def job_id(self) -> str:
        return f"{self.solver}_seed_{self.seed}"

    @property
    def metrics_path(self) -> Path:
        return self.output_dir / METRICS_FILENAME

    @property
    def resolved_config_path(self) -> Path:
        return self.output_dir / RESOLVED_CONFIG_FILENAME

    @property
    def provenance_path(self) -> Path:
        return self.output_dir / PROVENANCE_FILENAME


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@lru_cache(maxsize=1)
def _load_baseline_runner_module() -> Any:
    spec = importlib.util.spec_from_file_location("_sinkhorn_variant_baseline_runner", RUNNER)
    if spec is None or spec.loader is None:
        raise ExperimentContractError("cannot load baseline runner for resolved-config validation")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _expected_resolved_config(job: Job) -> dict[str, Any]:
    module = _load_baseline_runner_module()
    raw = _load_yaml(job.config_path)
    command = list(job.command)
    for index, value in enumerate(command[:-1]):
        if value == "--override":
            module.apply_override(raw, command[index + 1])
        elif value == "--output-dir":
            raw["output_dir"] = command[index + 1]
    resolved = module._resolve_config(raw)
    if not isinstance(resolved, dict):
        raise ExperimentContractError("baseline runner returned a non-mapping resolved config")
    return resolved


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _flatten(payload: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(payload, dict):
        flattened: dict[str, Any] = {}
        for key in sorted(payload):
            path = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten(payload[key], path))
        return flattened
    if isinstance(payload, list):
        flattened = {}
        for index, value in enumerate(payload):
            path = f"{prefix}[{index}]"
            flattened.update(_flatten(value, path))
        return flattened
    return {prefix: payload}


def assert_controlled_config_diff(
    base: Mapping[str, Any],
    variant: Mapping[str, Any],
) -> dict[str, Any]:
    """Prove that Sinkhorn is the only scientific config change."""

    base_flat = _flatten(dict(base))
    variant_flat = _flatten(dict(variant))
    changed: dict[str, dict[str, Any]] = {}
    for path in sorted(set(base_flat) | set(variant_flat)):
        base_value = base_flat.get(path, {"missing": True})
        variant_value = variant_flat.get(path, {"missing": True})
        if base_value != variant_value:
            changed[path] = {"base": base_value, "variant": variant_value}

    solver_path = f"baselines.{OURS_METHOD_ID}.solver"
    allowed = ALLOWED_METADATA_PATHS | {solver_path}
    scientific_changes = {path: values for path, values in changed.items() if path not in ALLOWED_METADATA_PATHS}
    unexpected = sorted(set(changed) - allowed)
    if unexpected:
        raise ExperimentContractError(
            "controlled config diff contains unexpected changes: " + ", ".join(unexpected)
        )
    if scientific_changes != {solver_path: {"base": "emd", "variant": "sinkhorn"}}:
        raise ExperimentContractError(
            f"expected exactly ours solver emd->sinkhorn, observed {scientific_changes!r}"
        )
    for label, payload in (("base", base), ("variant", variant)):
        evaluation = dict(payload.get("evaluation", {}))
        if str(evaluation.get("objective_solver", "")).lower() != EXPECTED_EVALUATION_SOLVER:
            raise ExperimentContractError(f"{label} evaluation.objective_solver must remain exact EMD")
        if not math.isclose(float(evaluation.get("sinkhorn_reg", -1.0)), EXPECTED_TAU):
            raise ExperimentContractError(f"{label} evaluation.sinkhorn_reg must remain {EXPECTED_TAU}")
        ours = dict(dict(payload.get("baselines", {})).get(OURS_METHOD_ID, {}))
        if not bool(ours.get("enabled")):
            raise ExperimentContractError(f"{label} ours baseline must be enabled before compute-only selection")
    return {
        "status": "passed",
        "allowed_metadata_paths": sorted(ALLOWED_METADATA_PATHS),
        "scientific_change": scientific_changes,
        "all_observed_changes": changed,
        "evaluation_contract": {
            "objective_solver": EXPECTED_EVALUATION_SOLVER,
            "sinkhorn_reg": EXPECTED_TAU,
        },
    }


def _seed_overrides(seed: int) -> dict[str, Any]:
    return {
        "seed": int(seed),
        "measure_setting.data_seed": int(seed),
        "measure_setting.train_sample_seed": int(seed) + 1,
        "measure_setting.eval_sample_seed": int(seed) + 2,
        "graph.seed": int(seed) + 20,
    }


def _job_command(*, python: str, config_path: Path, output_dir: Path, seed: int) -> tuple[str, ...]:
    command = [
        python,
        _display_path(RUNNER),
        "--config",
        _display_path(config_path),
        "--output-dir",
        _display_path(output_dir),
    ]
    overrides = {**_seed_overrides(seed), **RUNTIME_ONLY_OVERRIDES}
    for key, value in overrides.items():
        raw_value = str(value).lower() if isinstance(value, bool) else str(value)
        command.extend(("--override", f"{key}={raw_value}"))
    return tuple(command)


def build_jobs(
    *,
    seeds: Sequence[int],
    base_config: Path = BASE_CONFIG,
    variant_config: Path = VARIANT_CONFIG,
    output_root: Path = OUTPUT_ROOT,
    python: str = sys.executable,
) -> list[Job]:
    jobs: list[Job] = []
    for seed in seeds:
        for solver, config_path in (("emd", base_config), ("sinkhorn", variant_config)):
            output_dir = output_root / solver / f"seed_{int(seed)}" / "run"
            jobs.append(
                Job(
                    solver=solver,
                    seed=int(seed),
                    config_path=config_path,
                    output_dir=output_dir,
                    log_path=output_root / "logs" / f"{solver}_seed_{int(seed)}.log",
                    command=_job_command(
                        python=python,
                        config_path=config_path,
                        output_dir=output_dir,
                        seed=int(seed),
                    ),
                )
            )
    return jobs


def _single_ours_run(metrics: Mapping[str, Any]) -> Mapping[str, Any]:
    runs = metrics.get("runs")
    if not isinstance(runs, list):
        raise ExperimentContractError("metrics.runs must be a list")
    if len(runs) != 1 or not isinstance(runs[0], dict):
        raise ExperimentContractError("metrics must contain exactly one compute-selected run")
    if str(runs[0].get("method_id", "")) != OURS_METHOD_ID:
        raise ExperimentContractError(f"metrics run must be {OURS_METHOD_ID}")
    return runs[0]


def _ot_audit_evidence(extra: Mapping[str, Any], *, solver: str) -> dict[str, Any]:
    audit = extra.get("ot_solver_audit")
    if not isinstance(audit, dict):
        raise ExperimentContractError("metrics missing extra.ot_solver_audit")

    scopes = audit.get("scopes")
    if not isinstance(scopes, dict):
        raise ExperimentContractError("OT audit missing purpose-scoped counters")
    expected_scope_names = {
        "update_local_ot",
        "round_diagnostic",
        "exact_emd_evaluation",
        "unspecified",
    }
    if set(scopes) != expected_scope_names:
        raise ExperimentContractError("OT audit scopes must exactly match the frozen purpose set")

    def normalize_scope(name: str, payload: object) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ExperimentContractError(f"OT audit scope {name} must be a mapping")
        requested = payload.get("solver_requested")
        effective = payload.get("effective_solver")
        iterations = payload.get("iterations")
        if not isinstance(requested, dict) or not isinstance(effective, dict) or not isinstance(iterations, dict):
            raise ExperimentContractError(f"OT audit scope {name} is missing counts or iterations")
        normalized = {
            "solver_requested": {key: int(requested.get(key, -1)) for key in ("emd", "sinkhorn")},
            "effective_solver": {key: int(effective.get(key, -1)) for key in ("emd", "sinkhorn")},
            "effective_solver_status": payload.get("effective_solver_status"),
            "sinkhorn_calls": int(payload.get("sinkhorn_calls", -1)),
            "converged_count": int(payload.get("converged_count", -1)),
            "nonconverged_count": int(payload.get("nonconverged_count", -1)),
            "fallback_count": int(payload.get("fallback_count", -1)),
            "iterations": {
                "count": int(iterations.get("count", -1)),
                "total": int(iterations.get("total", -1)),
                "min": iterations.get("min"),
                "max": iterations.get("max"),
                "mean": iterations.get("mean"),
            },
            "max_final_error": payload.get("max_final_error"),
        }
        aliases = {
            "sinkhorn_converged": "converged_count",
            "sinkhorn_not_converged": "nonconverged_count",
            "emd_fallbacks": "fallback_count",
        }
        for alias, primary in aliases.items():
            if int(payload.get(alias, normalized[primary])) != normalized[primary]:
                raise ExperimentContractError(f"OT audit scope {name} alias {alias} disagrees")
        if "sinkhorn_iterations" in payload and payload["sinkhorn_iterations"] != iterations:
            raise ExperimentContractError(f"OT audit scope {name} iteration aliases disagree")
        if (
            "max_sinkhorn_final_error" in payload
            and payload["max_sinkhorn_final_error"] != normalized["max_final_error"]
        ):
            raise ExperimentContractError(f"OT audit scope {name} max-error aliases disagree")
        if min(
            *normalized["solver_requested"].values(),
            *normalized["effective_solver"].values(),
            normalized["sinkhorn_calls"],
            normalized["converged_count"],
            normalized["nonconverged_count"],
            normalized["fallback_count"],
            normalized["iterations"]["count"],
            normalized["iterations"]["total"],
        ) < 0:
            raise ExperimentContractError(f"OT audit scope {name} contains negative counts")
        return normalized

    normalized_scopes = {
        name: normalize_scope(name, scopes[name])
        for name in sorted(expected_scope_names)
    }
    expected_by_solver = {
        "sinkhorn": {
            "update_local_ot": {"emd": 0, "sinkhorn": EXPECTED_UPDATE_CALLS},
            "round_diagnostic": {"emd": 0, "sinkhorn": EXPECTED_UPDATE_CALLS},
            "exact_emd_evaluation": {"emd": EXPECTED_UPDATE_CALLS, "sinkhorn": 0},
            "unspecified": {"emd": 0, "sinkhorn": 0},
        },
        "emd": {
            "update_local_ot": {"emd": EXPECTED_UPDATE_CALLS, "sinkhorn": 0},
            "round_diagnostic": {"emd": EXPECTED_UPDATE_CALLS, "sinkhorn": 0},
            "exact_emd_evaluation": {"emd": EXPECTED_UPDATE_CALLS, "sinkhorn": 0},
            "unspecified": {"emd": 0, "sinkhorn": 0},
        },
    }
    expected_scopes = expected_by_solver.get(solver)
    if expected_scopes is None:
        raise ExperimentContractError(f"unsupported audit solver: {solver}")
    for name, expected_counts in expected_scopes.items():
        scope = normalized_scopes[name]
        expected_sinkhorn = expected_counts["sinkhorn"]
        expected_status = "sinkhorn" if expected_sinkhorn else ("emd" if expected_counts["emd"] else "none")
        if (
            scope["solver_requested"] != expected_counts
            or scope["effective_solver"] != expected_counts
            or scope["effective_solver_status"] != expected_status
            or scope["sinkhorn_calls"] != expected_sinkhorn
            or scope["converged_count"] != expected_sinkhorn
            or scope["nonconverged_count"] != 0
            or scope["fallback_count"] != 0
        ):
            raise ExperimentContractError(f"{solver} {name} scope does not match the frozen pure-solver counts")
        iteration = scope["iterations"]
        if expected_sinkhorn:
            mean = iteration["mean"]
            minimum = iteration["min"]
            maximum = iteration["max"]
            maximum_error = scope["max_final_error"]
            if (
                iteration["count"] != expected_sinkhorn
                or iteration["total"] < expected_sinkhorn
                or not isinstance(minimum, int)
                or not isinstance(maximum, int)
                or minimum < 1
                or maximum < minimum
                or not isinstance(mean, (int, float))
                or not math.isfinite(float(mean))
                or not math.isclose(
                    float(mean),
                    iteration["total"] / iteration["count"],
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-12,
                )
                or not isinstance(maximum_error, (int, float))
                or not (0.0 <= float(maximum_error) < EXPECTED_SINKHORN_NUMERIC_CONTRACT["stopThr"])
            ):
                raise ExperimentContractError(f"{solver} {name} scope has inconsistent Sinkhorn numerics")
        elif (
            iteration != {"count": 0, "total": 0, "min": None, "max": None, "mean": None}
            or scope["max_final_error"] is not None
        ):
            raise ExperimentContractError(f"{solver} {name} zero-Sinkhorn scope has unexpected numerics")

    aggregate = normalize_scope("aggregate", audit)
    summed_requested = {
        key: sum(scope["solver_requested"][key] for scope in normalized_scopes.values())
        for key in ("emd", "sinkhorn")
    }
    summed_effective = {
        key: sum(scope["effective_solver"][key] for scope in normalized_scopes.values())
        for key in ("emd", "sinkhorn")
    }
    sinkhorn_scopes = [scope for scope in normalized_scopes.values() if scope["sinkhorn_calls"]]
    expected_aggregate = {
        "solver_requested": summed_requested,
        "effective_solver": summed_effective,
        "sinkhorn_calls": sum(scope["sinkhorn_calls"] for scope in normalized_scopes.values()),
        "converged_count": sum(scope["converged_count"] for scope in normalized_scopes.values()),
        "nonconverged_count": sum(scope["nonconverged_count"] for scope in normalized_scopes.values()),
        "fallback_count": sum(scope["fallback_count"] for scope in normalized_scopes.values()),
        "iterations": {
            "count": sum(scope["iterations"]["count"] for scope in normalized_scopes.values()),
            "total": sum(scope["iterations"]["total"] for scope in normalized_scopes.values()),
            "min": min((scope["iterations"]["min"] for scope in sinkhorn_scopes), default=None),
            "max": max((scope["iterations"]["max"] for scope in sinkhorn_scopes), default=None),
        },
        "max_final_error": max(
            (float(scope["max_final_error"]) for scope in sinkhorn_scopes),
            default=None,
        ),
    }
    expected_aggregate["iterations"]["mean"] = (
        None
        if expected_aggregate["iterations"]["count"] == 0
        else expected_aggregate["iterations"]["total"] / expected_aggregate["iterations"]["count"]
    )
    expected_status = (
        "mixed"
        if summed_effective["emd"] and summed_effective["sinkhorn"]
        else ("sinkhorn" if summed_effective["sinkhorn"] else "emd")
    )
    if aggregate["effective_solver_status"] != expected_status:
        raise ExperimentContractError("OT aggregate effective solver status disagrees with scopes")
    for key in ("solver_requested", "effective_solver", "sinkhorn_calls", "converged_count", "nonconverged_count", "fallback_count"):
        if aggregate[key] != expected_aggregate[key]:
            raise ExperimentContractError(f"OT aggregate {key} does not equal scope sum")
    if aggregate["iterations"] != expected_aggregate["iterations"]:
        raise ExperimentContractError("OT aggregate iterations do not equal scoped numerics")
    if aggregate["max_final_error"] != expected_aggregate["max_final_error"]:
        raise ExperimentContractError("OT aggregate max_final_error does not equal scope maximum")

    numeric_contract = audit.get("numeric_contract")
    if not isinstance(numeric_contract, dict) or numeric_contract != EXPECTED_SINKHORN_NUMERIC_CONTRACT:
        raise ExperimentContractError(
            f"OT numeric contract mismatch: expected {EXPECTED_SINKHORN_NUMERIC_CONTRACT!r}"
        )
    return {
        **aggregate,
        "numeric_contract": dict(numeric_contract),
        "scopes": normalized_scopes,
    }


def validate_metrics(
    metrics_path: Path,
    *,
    solver: str,
    seed: int,
    job: Job | None = None,
) -> dict[str, Any]:
    """Validate one formal job and return comparison-ready scalar evidence."""

    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentContractError(f"cannot read valid metrics {_display_path(metrics_path)}: {exc}") from exc
    if not isinstance(metrics, dict):
        raise ExperimentContractError("metrics root must be a JSON object")
    resolved = metrics.get("resolved_config")
    if not isinstance(resolved, dict):
        raise ExperimentContractError("metrics missing resolved_config")
    resolved_config_path = metrics_path.parent / RESOLVED_CONFIG_FILENAME
    if not resolved_config_path.is_file():
        raise ExperimentContractError("metrics sibling resolved_config.yaml is missing")
    if _load_yaml(resolved_config_path) != resolved:
        raise ExperimentContractError("resolved_config.yaml differs from metrics.resolved_config")
    if job is not None:
        if job.metrics_path.resolve() != metrics_path.resolve() or job.solver != solver or job.seed != int(seed):
            raise ExperimentContractError("metrics validation Job identity does not match the artifact")
        if resolved != _expected_resolved_config(job):
            raise ExperimentContractError("resolved config differs from the full Job-derived expected config")
    if int(resolved.get("seed", -1)) != int(seed):
        raise ExperimentContractError(f"metrics seed mismatch for {solver} seed {seed}")
    resolved_measures = resolved.get("measure_setting")
    expected_seed_contract = {
        "data_seed": int(seed),
        "train_sample_seed": int(seed) + 1,
        "eval_sample_seed": int(seed) + 2,
    }
    if not isinstance(resolved_measures, dict) or any(
        int(resolved_measures.get(key, -1)) != value for key, value in expected_seed_contract.items()
    ):
        raise ExperimentContractError("resolved measure seed contract does not match the paired seed")
    resolved_graph = resolved.get("graph")
    if not isinstance(resolved_graph, dict) or int(resolved_graph.get("seed", -1)) != int(seed) + 20:
        raise ExperimentContractError("resolved graph seed does not match the paired seed")
    measure_setting = metrics.get("measure_setting")
    if not isinstance(measure_setting, dict) or int(measure_setting.get("num_measures", -1)) != EXPECTED_AGENTS:
        raise ExperimentContractError("metrics must contain exactly 1024 agents")
    budget = resolved.get("budget")
    if not isinstance(budget, dict) or int(budget.get("rounds", -1)) != EXPECTED_ROUNDS:
        raise ExperimentContractError("resolved budget must be 500 rounds")
    evaluation = resolved.get("evaluation")
    if not isinstance(evaluation, dict):
        raise ExperimentContractError("resolved config missing evaluation")
    if str(evaluation.get("objective_solver", "")).lower() != EXPECTED_EVALUATION_SOLVER:
        raise ExperimentContractError("reported WB objective must use exact EMD evaluation")
    if not math.isclose(float(evaluation.get("sinkhorn_reg", -1.0)), EXPECTED_TAU):
        raise ExperimentContractError(f"resolved evaluation tau must be {EXPECTED_TAU}")

    baselines = resolved.get("baselines")
    if not isinstance(baselines, dict):
        raise ExperimentContractError("resolved config missing baselines")
    ours_config = baselines.get(OURS_METHOD_ID)
    if not isinstance(ours_config, dict) or str(ours_config.get("solver", "")).lower() != solver:
        raise ExperimentContractError(f"resolved ours solver must be {solver}")
    for method_id in ALL_METHOD_IDS:
        method = baselines.get(method_id)
        if not isinstance(method, dict):
            raise ExperimentContractError(f"resolved config missing baseline {method_id}")
        expected_enabled = method_id == OURS_METHOD_ID
        if bool(method.get("enabled")) is not expected_enabled:
            raise ExperimentContractError("runtime compute-only method selection was not applied exactly")

    run = _single_ours_run(metrics)
    extra = run.get("extra")
    if not isinstance(extra, dict) or str(extra.get("solver", "")).lower() != solver:
        raise ExperimentContractError(f"run extra.solver must be {solver}")
    expected_fallback_permission = solver != "sinkhorn"
    if extra.get("allow_emd_fallback") is not expected_fallback_permission:
        raise ExperimentContractError(
            f"run allow_emd_fallback must be {expected_fallback_permission} for solver {solver}"
        )
    if int(extra.get("requested_rounds", -1)) != EXPECTED_ROUNDS:
        raise ExperimentContractError("run requested_rounds must be 500")
    if int(extra.get("completed_rounds", -1)) != EXPECTED_ROUNDS:
        raise ExperimentContractError("run did not complete all 500 rounds")
    objective = run.get("objective")
    if not isinstance(objective, dict) or str(objective.get("source", "")).lower() != "emd":
        raise ExperimentContractError("run objective source must be exact EMD")
    trajectory = run.get("trajectory")
    if not isinstance(trajectory, dict):
        raise ExperimentContractError("run missing trajectory")
    trajectory_rounds = [int(value) for value in trajectory.get("rounds", [])]
    if trajectory_rounds != list(range(1, EXPECTED_ROUNDS + 1)):
        raise ExperimentContractError("run trajectory rounds must align exactly with rounds 1..500")
    objective_values = [float(value) for value in trajectory.get("objective_values", [])]
    if len(objective_values) != EXPECTED_ROUNDS:
        raise ExperimentContractError("run objective trajectory must contain all 500 rounds")
    cumulative_runtime_seconds = [
        float(value) for value in trajectory.get("cumulative_runtime_seconds", [])
    ]
    if len(cumulative_runtime_seconds) != EXPECTED_ROUNDS:
        raise ExperimentContractError("run cumulative runtime trajectory must contain all 500 rounds")
    if not all(math.isfinite(value) and value > 0.0 for value in cumulative_runtime_seconds):
        raise ExperimentContractError("cumulative runtime values must be finite and positive")
    if any(
        later < earlier
        for earlier, later in zip(cumulative_runtime_seconds, cumulative_runtime_seconds[1:])
    ):
        raise ExperimentContractError("cumulative runtime values must be monotonically nondecreasing")
    thread_environment = metrics.get("thread_environment")
    if (
        not isinstance(thread_environment, dict)
        or thread_environment.get("CUDA_VISIBLE_DEVICES") != ""
        or any(str(thread_environment.get(key)) != "1" for key in THREAD_ENV if key != "CUDA_VISIBLE_DEVICES")
    ):
        raise ExperimentContractError("metrics do not prove CPU-only single-thread BLAS/OMP execution")

    audit_counts = _ot_audit_evidence(extra, solver=solver)

    final_objective = float(run.get("final_wb_objective", float("nan")))
    runtime = run.get("runtime")
    if not isinstance(runtime, dict):
        raise ExperimentContractError("run missing runtime")
    full_runtime_seconds = float(runtime.get("total_seconds", float("nan")))
    if not math.isfinite(final_objective) or final_objective < 0.0:
        raise ExperimentContractError("final exact-EMD WB objective must be finite and nonnegative")
    if not math.isfinite(full_runtime_seconds) or full_runtime_seconds < 0.0:
        raise ExperimentContractError("runtime must be finite and nonnegative")
    if cumulative_runtime_seconds[-1] > full_runtime_seconds:
        raise ExperimentContractError("final cumulative runtime cannot exceed full runtime")
    initial_objective = float(
        dict(metrics.get("common_initialization", {})).get(
            "initial_wb_objective", float("nan")
        )
    )
    stable_evidence = stable_relative_gap_evidence(
        run,
        initial_objective=initial_objective,
    )
    stable_round = stable_evidence["stable_round"]
    time_to_stable_seconds = (
        None
        if stable_round is None
        else stable_round_time_seconds(
            run,
            stable_round=int(stable_round),
        )
    )
    return {
        "solver": solver,
        "seed": int(seed),
        "final_exact_emd_wb_objective": final_objective,
        "stable_relative_gap_0_1pct_reached": stable_evidence["reached"],
        "stable_relative_gap_0_1pct_round": stable_round,
        "time_to_stable_seconds": time_to_stable_seconds,
        "horizon_round": EXPECTED_ROUNDS,
        "observed_time_through_horizon_seconds": cumulative_runtime_seconds[-1],
        "full_runtime_seconds": full_runtime_seconds,
        "objective_curve": {
            "rounds": [0, *trajectory_rounds],
            "values": [initial_objective, *objective_values],
        },
        "ot_solver_audit": audit_counts,
        "sinkhorn_audit": audit_counts if solver == "sinkhorn" else None,
    }


def stable_relative_gap_evidence(
    run: Mapping[str, Any],
    *,
    initial_objective: float,
) -> dict[str, Any]:
    """Return post-hoc suffix-stability evidence with explicit right censoring."""

    trajectory = run.get("trajectory")
    if not isinstance(trajectory, dict):
        raise ExperimentContractError("run missing trajectory")
    rounds = [int(value) for value in trajectory.get("rounds", [])]
    values = [float(value) for value in trajectory.get("objective_values", [])]
    if len(rounds) != len(values) or not rounds:
        raise ExperimentContractError("trajectory rounds/objectives must be nonempty and aligned")
    if rounds[0] != 0:
        rounds.insert(0, 0)
        values.insert(0, float(initial_objective))
    if not all(math.isfinite(value) for value in values):
        raise ExperimentContractError("trajectory objective contains a non-finite value")
    best = min(values)
    scale = max(abs(best), sys.float_info.epsilon)
    within = [(value - best) / scale <= STABLE_RELATIVE_GAP for value in values]
    horizon_round = int(rounds[-1])
    if not within[-1]:
        return {
            "reached": False,
            "stable_round": None,
            "horizon_round": horizon_round,
        }
    stable = True
    earliest = horizon_round
    for index in range(len(within) - 1, -1, -1):
        stable = stable and within[index]
        if stable:
            earliest = rounds[index]
    return {
        "reached": True,
        "stable_round": int(earliest),
        "horizon_round": horizon_round,
    }


def stable_relative_gap_round(
    run: Mapping[str, Any],
    *,
    initial_objective: float,
) -> int | None:
    """Return the observed stable round, or ``None`` when right-censored."""

    evidence = stable_relative_gap_evidence(run, initial_objective=initial_objective)
    stable_round = evidence["stable_round"]
    return None if stable_round is None else int(stable_round)


def stable_round_time_seconds(
    run: Mapping[str, Any],
    *,
    stable_round: int,
) -> float:
    """Map the post-hoc stable round to cumulative method time; round zero is free."""

    if stable_round == 0:
        return 0.0
    trajectory = run.get("trajectory")
    if not isinstance(trajectory, dict):
        raise ExperimentContractError("run missing trajectory")
    rounds = [int(value) for value in trajectory.get("rounds", [])]
    cumulative = [float(value) for value in trajectory.get("cumulative_runtime_seconds", [])]
    if len(rounds) != len(cumulative):
        raise ExperimentContractError("trajectory rounds/cumulative runtime must be aligned")
    try:
        index = rounds.index(int(stable_round))
    except ValueError as exc:
        raise ExperimentContractError("stable round is absent from cumulative runtime trajectory") from exc
    return float(cumulative[index])


def _nonempty_directory(path: Path) -> bool:
    return path.is_dir() and next(path.iterdir(), None) is not None


def _validate_existing_job(
    job: Job,
    *,
    source_hashes: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not job.output_dir.exists():
        return None
    if not job.output_dir.is_dir():
        raise ExperimentContractError(
            f"{job.job_id}: refusing to overwrite non-directory output path {_display_path(job.output_dir)}"
        )
    if not _nonempty_directory(job.output_dir):
        return None
    if not job.metrics_path.is_file() or not job.resolved_config_path.is_file() or not job.provenance_path.is_file():
        raise ExperimentContractError(
            f"{job.job_id}: refusing to overwrite non-empty invalid directory {_display_path(job.output_dir)}"
        )
    try:
        evidence = validate_metrics(job.metrics_path, solver=job.solver, seed=job.seed, job=job)
        _validate_job_provenance(
            job,
            _source_hashes(
                base_config=BASE_CONFIG,
                variant_config=VARIANT_CONFIG,
                source_archive=SOURCE_ARCHIVE,
            )
            if source_hashes is None
            else source_hashes,
        )
    except ExperimentContractError as exc:
        raise ExperimentContractError(
            f"{job.job_id}: refusing to overwrite non-empty invalid directory: {exc}"
        ) from exc
    return evidence


def _artifact_record(path: Path) -> dict[str, Any]:
    return {
        "path": _display_path(path),
        "size_bytes": int(path.stat().st_size),
        "sha256": _sha256(path),
    }


def _execute_job(
    job: Job,
    *,
    frozen_source_hashes: Mapping[str, Any],
    base_config: Path,
    variant_config: Path,
    source_archive: Path,
) -> tuple[Job, int]:
    _assert_frozen_sources(
        frozen_source_hashes,
        base_config=base_config,
        variant_config=variant_config,
        source_archive=source_archive,
    )
    job.output_dir.mkdir(parents=True, exist_ok=True)
    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(THREAD_ENV)
    with job.log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            job.command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
    _assert_frozen_sources(
        frozen_source_hashes,
        base_config=base_config,
        variant_config=variant_config,
        source_archive=source_archive,
    )
    return job, int(completed.returncode)


def _aggregate(values: Iterable[float]) -> dict[str, float]:
    samples = [float(value) for value in values]
    mean = sum(samples) / len(samples)
    squared_deviations = sum((value - mean) ** 2 for value in samples)
    population_variance = squared_deviations / len(samples)
    sample_variance = 0.0 if len(samples) == 1 else squared_deviations / (len(samples) - 1)
    return {
        "mean": mean,
        "population_std": math.sqrt(population_variance),
        "sample_std": math.sqrt(sample_variance),
    }


def _right_censored_aggregate(values: Iterable[float | int | None]) -> dict[str, Any]:
    samples = [None if value is None else float(value) for value in values]
    reached = [value for value in samples if value is not None]
    return {
        "reached_count": len(reached),
        "right_censored_count": len(samples) - len(reached),
        "total_count": len(samples),
        "stats": None if not reached else _aggregate(reached),
    }


def _trajectory_band(
    paired: Sequence[Mapping[str, Any]],
    *,
    solver: str,
) -> dict[str, Any]:
    if not paired:
        raise ExperimentContractError("cannot aggregate an empty paired experiment")
    curves = [dict(item[solver]["objective_curve"]) for item in paired]
    rounds = [int(value) for value in curves[0].get("rounds", [])]
    if rounds != list(range(EXPECTED_ROUNDS + 1)):
        raise ExperimentContractError("objective curve must align exactly with rounds 0..500")
    values_by_seed: list[list[float]] = []
    for curve in curves:
        curve_rounds = [int(value) for value in curve.get("rounds", [])]
        values = [float(value) for value in curve.get("values", [])]
        if curve_rounds != rounds or len(values) != len(rounds):
            raise ExperimentContractError("per-seed objective curves are not strictly round-aligned")
        if not all(math.isfinite(value) for value in values):
            raise ExperimentContractError("per-seed objective curve contains a non-finite value")
        values_by_seed.append(values)
    point_aggregates = [
        _aggregate(curve[index] for curve in values_by_seed)
        for index in range(len(rounds))
    ]
    return {
        "sample_count": len(values_by_seed),
        "rounds": rounds,
        "mean": [item["mean"] for item in point_aggregates],
        "sample_std": [item["sample_std"] for item in point_aggregates],
    }


def _python_source_tree(root: Path = SOURCE_TREE_ROOT) -> dict[str, Any]:
    files = []
    for path in sorted(root.rglob("*.py"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        files.append(
            {
                "path": relative,
                "size_bytes": int(path.stat().st_size),
                "sha256": _sha256(path),
            }
        )
    if not files:
        raise ExperimentContractError(f"Python source tree is empty: {_display_path(root)}")
    return {
        "root": _display_path(root),
        "file_count": len(files),
        "files": files,
        "tree_sha256": _json_sha256({"files": files}),
    }


def _source_hashes(*, base_config: Path, variant_config: Path, source_archive: Path) -> dict[str, Any]:
    return {
        "base_config": _artifact_record(base_config),
        "variant_config": _artifact_record(variant_config),
        "reference_archive": _artifact_record(source_archive) if source_archive.is_file() else None,
        "baseline_runner": _artifact_record(RUNNER),
        "ot_solver": _artifact_record(OT_SOLVER_SOURCE),
        "core_runner": _artifact_record(CORE_RUNNER_SOURCE),
        "interpolate": _artifact_record(INTERPOLATE_SOURCE),
        "metrics": _artifact_record(METRICS_SOURCE),
        "agent_parallel": _artifact_record(AGENT_PARALLEL_SOURCE),
        "orchestrator": _artifact_record(Path(__file__)),
        "pyproject": _artifact_record(PYPROJECT),
        "runtime_dependencies": {
            "python": sys.version.split()[0],
            "numpy": importlib.metadata.version("numpy"),
            "POT": importlib.metadata.version("POT"),
            "scipy": importlib.metadata.version("scipy"),
        },
        "decentralized_wb_python_tree": _python_source_tree(),
    }


def _assert_source_snapshot_matches(
    frozen: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> None:
    if dict(observed) != dict(frozen):
        raise ExperimentContractError("source or runtime dependency drift detected")


def _assert_frozen_sources(
    frozen: Mapping[str, Any],
    *,
    base_config: Path,
    variant_config: Path,
    source_archive: Path,
) -> None:
    _assert_source_snapshot_matches(
        frozen,
        _source_hashes(
            base_config=base_config,
            variant_config=variant_config,
            source_archive=source_archive,
        ),
    )


def _job_provenance(job: Job, source_hashes: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "job_id": job.job_id,
        "solver": job.solver,
        "seed": job.seed,
        "command": list(job.command),
        "source_hashes": dict(source_hashes),
        "expected_resolved_config_sha256": _json_sha256(_expected_resolved_config(job)),
        "metrics": _artifact_record(job.metrics_path),
        "resolved_config": _artifact_record(job.resolved_config_path),
    }


def _validate_job_provenance(job: Job, source_hashes: Mapping[str, Any]) -> None:
    try:
        payload = json.loads(job.provenance_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentContractError(f"{job.job_id} provenance is unreadable: {exc}") from exc
    expected = _job_provenance(job, source_hashes)
    if payload != expected:
        raise ExperimentContractError(f"{job.job_id} provenance/source hash mismatch")


def build_summary(
    *,
    jobs: Sequence[Job],
    diff_evidence: Mapping[str, Any],
    base_config: Path,
    variant_config: Path,
    source_archive: Path,
    source_hashes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    by_pair: dict[int, dict[str, dict[str, Any]]] = {}
    result_artifacts: list[dict[str, Any]] = []
    for job in jobs:
        if source_hashes is not None:
            _validate_job_provenance(job, source_hashes)
        evidence = validate_metrics(job.metrics_path, solver=job.solver, seed=job.seed, job=job)
        evidence["metrics"] = _artifact_record(job.metrics_path)
        evidence["resolved_config"] = _artifact_record(job.resolved_config_path)
        by_pair.setdefault(job.seed, {})[job.solver] = evidence
        result_artifacts.append(evidence["metrics"])

    paired: list[dict[str, Any]] = []
    for seed in sorted(by_pair):
        solvers = by_pair[seed]
        if set(solvers) != {"emd", "sinkhorn"}:
            raise ExperimentContractError(f"seed {seed} is missing one solver")
        emd = solvers["emd"]
        sinkhorn = solvers["sinkhorn"]
        stable_pair_comparable = bool(
            emd["stable_relative_gap_0_1pct_reached"]
            and sinkhorn["stable_relative_gap_0_1pct_reached"]
        )
        paired.append(
            {
                "seed": seed,
                "emd": emd,
                "sinkhorn": sinkhorn,
                "sinkhorn_minus_emd": {
                    "final_exact_emd_wb_objective": (
                        sinkhorn["final_exact_emd_wb_objective"] - emd["final_exact_emd_wb_objective"]
                    ),
                    "stable_relative_gap_0_1pct_round": (
                        sinkhorn["stable_relative_gap_0_1pct_round"]
                        - emd["stable_relative_gap_0_1pct_round"]
                        if stable_pair_comparable
                        else None
                    ),
                    "time_to_stable_seconds": (
                        sinkhorn["time_to_stable_seconds"] - emd["time_to_stable_seconds"]
                        if stable_pair_comparable
                        else None
                    ),
                },
                "sinkhorn_over_emd_time_to_stable_ratio": (
                    None
                    if not stable_pair_comparable or emd["time_to_stable_seconds"] == 0.0
                    else sinkhorn["time_to_stable_seconds"] / emd["time_to_stable_seconds"]
                ),
                "stable_comparison_right_censored": not stable_pair_comparable,
                "descriptive_full_runtime": {
                    "sinkhorn_minus_emd_seconds": (
                        sinkhorn["full_runtime_seconds"] - emd["full_runtime_seconds"]
                    ),
                    "sinkhorn_over_emd_ratio": (
                        None
                        if emd["full_runtime_seconds"] == 0.0
                        else sinkhorn["full_runtime_seconds"] / emd["full_runtime_seconds"]
                    ),
                },
            }
        )

    aggregates: dict[str, Any] = {}
    for solver in ("emd", "sinkhorn"):
        aggregates[solver] = {
            "final_exact_emd_wb_objective": _aggregate(
                item[solver]["final_exact_emd_wb_objective"] for item in paired
            ),
            "stable_relative_gap_0_1pct_round": _right_censored_aggregate(
                item[solver]["stable_relative_gap_0_1pct_round"] for item in paired
            ),
            "time_to_stable_seconds": _right_censored_aggregate(
                item[solver]["time_to_stable_seconds"] for item in paired
            ),
        }
    aggregates["paired_sinkhorn_minus_emd"] = {
        "final_exact_emd_wb_objective": _aggregate(
            item["sinkhorn_minus_emd"]["final_exact_emd_wb_objective"]
            for item in paired
        ),
        "stable_relative_gap_0_1pct_round": _right_censored_aggregate(
            item["sinkhorn_minus_emd"]["stable_relative_gap_0_1pct_round"]
            for item in paired
        ),
        "time_to_stable_seconds": _right_censored_aggregate(
            item["sinkhorn_minus_emd"]["time_to_stable_seconds"]
            for item in paired
        ),
    }
    descriptive_full_runtime_seconds = {
        solver: _aggregate(item[solver]["full_runtime_seconds"] for item in paired)
        for solver in ("emd", "sinkhorn")
    }
    descriptive_full_runtime_seconds["paired_sinkhorn_minus_emd"] = _aggregate(
        item["descriptive_full_runtime"]["sinkhorn_minus_emd_seconds"] for item in paired
    )
    trajectory_bands = {
        solver: _trajectory_band(paired, solver=solver)
        for solver in ("emd", "sinkhorn")
    }
    return {
        "schema_version": 1,
        "experiment": "figure3_sinkhorn_controlled_variant",
        "claim_tier": CLAIM_TIER,
        "created_at": _utc_now(),
        "hypothesis": "Changing only the local OT solver from EMD to Sinkhorn changes Figure 3 performance.",
        "decision": "Compare paired solver behavior without changing data, graph, budget, or exact-EMD evaluation.",
        "scope": {
            "paper_setting": "Figure 3 truncated-Gaussian setting",
            "comparison": "ours-only local-solver ablation (EMD versus Sinkhorn)",
            "complete_multibaseline_figure3_reproduction": False,
            "formal_seed_count": len(DEFAULT_SEEDS),
            "selected_seed_count": len(paired),
            "is_full_five_seed_protocol": sorted(by_pair) == sorted(DEFAULT_SEEDS),
        },
        "metrics": [
            "final exact-EMD WB objective",
            "first 0.1%-stable relative-to-run-minimum round",
            "wall-clock time to the first suffix-stable 0.1% round",
        ],
        "stop_condition": "Both solver jobs for every selected seed pass semantic and Sinkhorn-audit validation.",
        "compute_only_selection": {
            "enabled_method": OURS_METHOD_ID,
            "disabled_methods": list(ALL_METHOD_IDS[1:]),
            "scientific_config_change": False,
            "purpose": "skip unaffected baselines; paired comparison concerns only the ours solver",
        },
        "scientific_diff_guard": dict(diff_evidence),
        "source_hashes": dict(
            _source_hashes(
                base_config=base_config,
                variant_config=variant_config,
                source_archive=source_archive,
            )
            if source_hashes is None
            else source_hashes
        ),
        "result_metrics_hashes": result_artifacts,
        "stable_round_definition": {
            "metric": "stable_relative_gap_to_run_minimum",
            "relative_gap": STABLE_RELATIVE_GAP,
            "stability_requirement": "all subsequent rounds remain within the neighborhood",
            "initial_round_zero_included": True,
            "round_zero_time_seconds": 0.0,
            "time_source": "per-round cumulative runtime after update, diagnostics, and exact-EMD evaluation",
            "right_censoring": (
                "If the final observed point is outside the run-minimum band, no suffix-stable "
                "round is observed: stable round and time-to-stable are null."
            ),
        },
        "trajectory_bands": trajectory_bands,
        "paired_seeds": paired,
        "aggregates": aggregates,
        "descriptive_full_runtime_seconds": descriptive_full_runtime_seconds,
    }


def _new_manifest(
    *,
    jobs: Sequence[Job],
    diff_evidence: Mapping[str, Any],
    base_config: Path,
    variant_config: Path,
    source_archive: Path,
    source_hashes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    now = _utc_now()
    return {
        "schema_version": 1,
        "experiment": "figure3_sinkhorn_controlled_variant",
        "claim_tier": CLAIM_TIER,
        "status": "pending",
        "created_at": now,
        "updated_at": now,
        "thread_environment": dict(THREAD_ENV),
        "compute_only_selection": {
            "enabled_method": OURS_METHOD_ID,
            "disabled_methods": list(ALL_METHOD_IDS[1:]),
            "scientific_config_change": False,
        },
        "scientific_diff_guard": dict(diff_evidence),
        "source_hashes": dict(
            _source_hashes(
                base_config=base_config,
                variant_config=variant_config,
                source_archive=source_archive,
            )
            if source_hashes is None
            else source_hashes
        ),
        "jobs": {
            job.job_id: {
                "solver": job.solver,
                "seed": job.seed,
                "status": "pending",
                "command": list(job.command),
                "output_dir": _display_path(job.output_dir),
                "log": _display_path(job.log_path),
            }
            for job in jobs
        },
    }


def _assert_manifest_compatible(manifest: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    for key in (
        "schema_version",
        "experiment",
        "claim_tier",
        "thread_environment",
        "compute_only_selection",
        "scientific_diff_guard",
        "source_hashes",
    ):
        if manifest.get(key) != expected.get(key):
            raise ExperimentContractError(f"existing manifest is incompatible at {key}")
    if set(dict(manifest.get("jobs", {}))) != set(dict(expected.get("jobs", {}))):
        raise ExperimentContractError("existing manifest job set differs from requested seeds")
    immutable_fields = ("solver", "seed", "command", "output_dir", "log")
    manifest_jobs = dict(manifest.get("jobs", {}))
    expected_jobs = dict(expected.get("jobs", {}))
    for job_id in expected_jobs:
        actual_entry = dict(manifest_jobs[job_id])
        expected_entry = dict(expected_jobs[job_id])
        for field in immutable_fields:
            if actual_entry.get(field) != expected_entry.get(field):
                raise ExperimentContractError(f"existing manifest job {job_id} differs at {field}")


def run_experiment(
    *,
    seeds: Sequence[int],
    max_parallel: int,
    base_config: Path = BASE_CONFIG,
    variant_config: Path = VARIANT_CONFIG,
    source_archive: Path = SOURCE_ARCHIVE,
    output_root: Path = OUTPUT_ROOT,
    manifest_path: Path | None = None,
    summary_path: Path | None = None,
    python: str = sys.executable,
) -> dict[str, Any]:
    if max_parallel <= 0:
        raise ExperimentContractError("--max-parallel must be positive")
    _validate_selected_seeds(seeds, base_config=base_config)
    for path in (
        base_config,
        variant_config,
        RUNNER,
        OT_SOLVER_SOURCE,
        CORE_RUNNER_SOURCE,
        INTERPOLATE_SOURCE,
        METRICS_SOURCE,
        AGENT_PARALLEL_SOURCE,
        PYPROJECT,
    ):
        if not path.is_file():
            raise ExperimentContractError(f"required source file is missing: {_display_path(path)}")
    diff_evidence = assert_controlled_config_diff(_load_yaml(base_config), _load_yaml(variant_config))
    jobs = build_jobs(
        seeds=seeds,
        base_config=base_config,
        variant_config=variant_config,
        output_root=output_root,
        python=python,
    )
    source_hashes = _source_hashes(
        base_config=base_config,
        variant_config=variant_config,
        source_archive=source_archive,
    )
    _assert_frozen_sources(
        source_hashes,
        base_config=base_config,
        variant_config=variant_config,
        source_archive=source_archive,
    )
    manifest_path = output_root / "manifest.json" if manifest_path is None else manifest_path
    summary_path = output_root / "summary.json" if summary_path is None else summary_path
    expected_manifest = _new_manifest(
        jobs=jobs,
        diff_evidence=diff_evidence,
        base_config=base_config,
        variant_config=variant_config,
        source_archive=source_archive,
        source_hashes=source_hashes,
    )
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ExperimentContractError("existing manifest must be a JSON object")
        _assert_manifest_compatible(manifest, expected_manifest)
    else:
        manifest = expected_manifest

    pending: list[Job] = []
    for job in jobs:
        reused = _validate_existing_job(job, source_hashes=source_hashes)
        entry = manifest["jobs"][job.job_id]
        if reused is None:
            pending.append(job)
        else:
            entry.update(
                {
                    "status": "completed",
                    "last_action": "reused_validated",
                    "metrics": _artifact_record(job.metrics_path),
                    "resolved_config": _artifact_record(job.resolved_config_path),
                    "evidence": reused,
                }
            )
    manifest["status"] = "running"
    manifest["updated_at"] = _utc_now()
    _atomic_write_json(manifest_path, manifest)

    with ThreadPoolExecutor(max_workers=min(max_parallel, max(1, len(pending)))) as pool:
        futures = {}
        for job in pending:
            manifest["jobs"][job.job_id].update({"status": "running", "last_action": "executed"})
            futures[
                pool.submit(
                    _execute_job,
                    job,
                    frozen_source_hashes=source_hashes,
                    base_config=base_config,
                    variant_config=variant_config,
                    source_archive=source_archive,
                )
            ] = job
        manifest["updated_at"] = _utc_now()
        _atomic_write_json(manifest_path, manifest)
        for future in as_completed(futures):
            job, returncode = future.result()
            entry = manifest["jobs"][job.job_id]
            if returncode != 0:
                entry.update({"status": "failed", "returncode": returncode})
                manifest["status"] = "failed"
                manifest["updated_at"] = _utc_now()
                _atomic_write_json(manifest_path, manifest)
                raise ExperimentContractError(
                    f"{job.job_id} failed with exit code {returncode}; see {_display_path(job.log_path)}"
                )
            try:
                evidence = validate_metrics(job.metrics_path, solver=job.solver, seed=job.seed, job=job)
            except ExperimentContractError:
                entry.update({"status": "invalid", "returncode": returncode})
                manifest["status"] = "failed"
                manifest["updated_at"] = _utc_now()
                _atomic_write_json(manifest_path, manifest)
                raise
            _assert_frozen_sources(
                source_hashes,
                base_config=base_config,
                variant_config=variant_config,
                source_archive=source_archive,
            )
            _atomic_write_json(job.provenance_path, _job_provenance(job, source_hashes))
            entry.update(
                {
                    "status": "completed",
                    "returncode": returncode,
                    "metrics": _artifact_record(job.metrics_path),
                    "resolved_config": _artifact_record(job.resolved_config_path),
                    "evidence": evidence,
                }
            )
            manifest["updated_at"] = _utc_now()
            _atomic_write_json(manifest_path, manifest)

    _assert_frozen_sources(
        source_hashes,
        base_config=base_config,
        variant_config=variant_config,
        source_archive=source_archive,
    )
    summary = build_summary(
        jobs=jobs,
        diff_evidence=diff_evidence,
        base_config=base_config,
        variant_config=variant_config,
        source_archive=source_archive,
        source_hashes=source_hashes,
    )
    _assert_frozen_sources(
        source_hashes,
        base_config=base_config,
        variant_config=variant_config,
        source_archive=source_archive,
    )
    _atomic_write_json(summary_path, summary)
    manifest["status"] = "completed"
    manifest["summary"] = _artifact_record(summary_path)
    manifest["completed_at"] = _utc_now()
    manifest["updated_at"] = manifest["completed_at"]
    _atomic_write_json(manifest_path, manifest)
    return {
        "manifest": _display_path(manifest_path),
        "summary": _display_path(summary_path),
        "status": "completed",
        "num_jobs": len(jobs),
    }


def dry_run_payload(
    *,
    seeds: Sequence[int],
    max_parallel: int,
    base_config: Path = BASE_CONFIG,
    variant_config: Path = VARIANT_CONFIG,
    source_archive: Path = SOURCE_ARCHIVE,
    output_root: Path = OUTPUT_ROOT,
    python: str = sys.executable,
) -> dict[str, Any]:
    if max_parallel <= 0:
        raise ExperimentContractError("--max-parallel must be positive")
    _validate_selected_seeds(seeds, base_config=base_config)
    diff_evidence = assert_controlled_config_diff(_load_yaml(base_config), _load_yaml(variant_config))
    jobs = build_jobs(
        seeds=seeds,
        base_config=base_config,
        variant_config=variant_config,
        output_root=output_root,
        python=python,
    )
    return {
        "dry_run": True,
        "claim_tier": CLAIM_TIER,
        "max_parallel": int(max_parallel),
        "thread_environment": dict(THREAD_ENV),
        "scientific_diff_guard": diff_evidence,
        "source_hashes": _source_hashes(
            base_config=base_config,
            variant_config=variant_config,
            source_archive=source_archive,
        ),
        "compute_only_selection": {
            "enabled_method": OURS_METHOD_ID,
            "disabled_methods": list(ALL_METHOD_IDS[1:]),
            "scientific_config_change": False,
        },
        "jobs": [
            {
                "job_id": job.job_id,
                "solver": job.solver,
                "seed": job.seed,
                "command": list(job.command),
                "output_dir": _display_path(job.output_dir),
                "log": _display_path(job.log_path),
            }
            for job in jobs
        ],
    }


def _validate_selected_seeds(seeds: Sequence[int], *, base_config: Path) -> None:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ExperimentContractError("--seeds must be nonempty and unique")
    declared_seeds = tuple(
        int(value) for value in dict(_load_yaml(base_config).get("seed_sweep", {})).get("seeds", [])
    )
    unknown_seeds = sorted(set(int(seed) for seed in seeds) - set(declared_seeds))
    if unknown_seeds:
        raise ExperimentContractError(
            "selected seeds are outside the frozen Figure 3 sweep: " + ", ".join(map(str, unknown_seeds))
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the plan without writing files.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--max-parallel", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.max_parallel <= 0:
        raise SystemExit("--max-parallel must be positive")
    try:
        if args.dry_run:
            payload = dry_run_payload(seeds=args.seeds, max_parallel=args.max_parallel)
        else:
            payload = run_experiment(seeds=args.seeds, max_parallel=args.max_parallel)
    except ExperimentContractError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
