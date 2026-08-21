from __future__ import annotations

import hashlib
import json
import copy
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BAHERI_METHOD_ID = "baheri_2025_log_gossip_sinkhorn"
BAHERI_REPLACEMENT_SCHEMA = "baheri_projective_stop_metrics_replacement_v2"
BAHERI_MANIFEST_SCHEMA = "baheri_projective_stop_formal_manifest_v2"
BAHERI_MANIFEST_EXPERIMENT = (
    "figure3_baheri_shared_uniform_projective_stop_outer_only"
)
BAHERI_SOURCE_CONTRACT_SCHEMA = "baheri_projective_stop_source_contract_v3"
BAHERI_TERMINAL_AUDIT_SCHEMA = "baheri_projective_stop_terminal_consistency_v2"
BAHERI_FROZEN_OUTER_ROUNDS = 500
BAHERI_MAX_WEIGHT_L1_DELTA = 1.0e-8
BAHERI_MAX_WEIGHT_LINF_DELTA = 1.0e-9
BAHERI_MAX_OBJECTIVE_ABS_DELTA = 1.0e-10
BAHERI_REQUIRED_SOURCE_ROLES = frozenset(
    {
        "formal_config",
        "baseline_runner",
        "orchestrator",
        "project_dependencies",
        "baseline_package",
        "baheri2025",
        "baseline_common",
        "agent_parallel",
        "continuous_measures",
        "distributions",
        "experiment_artifacts",
        "gossip",
        "graph",
        "initialization",
        "interpolate",
        "metrics",
        "mixing",
        "ot_solver",
        "runner",
        "synthetic_data",
    }
)
STABLE_OUTER_ONLY_PROVENANCE_MODE = (
    "stable_self_contained_outer_only_after_history_cleanup"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "sha256": file_sha256(resolved),
        "size_bytes": int(resolved.stat().st_size),
    }


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_bound_artifact(
    record: Mapping[str, Any],
    path: Path,
    *,
    label: str,
) -> dict[str, Any]:
    recorded_path = _validate_record(record, label=label)
    if recorded_path != path.resolve():
        raise ValueError(f"{label} path does not match the supplied artifact")
    return artifact_record(path)


def _load_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid {label} JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} JSON root must be an object: {path}")
    return payload


def _resolve_recorded_path(value: Any, *, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a nonempty path")
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _validate_record(
    record: Mapping[str, Any],
    *,
    label: str,
    path_key: str = "path",
    require_size: bool = True,
) -> Path:
    path = _resolve_recorded_path(record.get(path_key), field=f"{label}.{path_key}")
    if not path.is_file():
        raise ValueError(f"{label} is missing: {path}")
    expected_hash = record.get("sha256")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise ValueError(f"{label}.sha256 is invalid")
    if file_sha256(path) != expected_hash:
        raise ValueError(f"{label} SHA256 mismatch")
    if require_size:
        expected_size = record.get("size_bytes")
        if not isinstance(expected_size, int) or expected_size < 0:
            raise ValueError(f"{label}.size_bytes is invalid")
        if int(path.stat().st_size) != expected_size:
            raise ValueError(f"{label} size mismatch")
    return path


def _seed(payload: Mapping[str, Any], *, label: str) -> int:
    resolved = payload.get("resolved_config")
    if not isinstance(resolved, dict) or "seed" not in resolved:
        raise ValueError(f"{label} is missing resolved_config.seed")
    return int(resolved["seed"])


def _indexed_artifact(index: Mapping[str, Any], path: Path) -> Mapping[str, Any]:
    figure = dict(dict(index.get("figures", {})).get("figure3", {}))
    for component in dict(figure.get("components", {})).values():
        if not isinstance(component, dict):
            continue
        for artifact in component.get("artifacts", []):
            if not isinstance(artifact, dict):
                continue
            recorded_path = _resolve_recorded_path(
                artifact.get("path"),
                field="authority index artifact path",
            )
            if recorded_path == path.resolve():
                return artifact
    raise ValueError(f"artifact is absent from the Figure 3 authority index: {path}")


def _validate_indexed_artifact(
    index: Mapping[str, Any],
    path: Path,
    *,
    label: str,
    expected_role: str,
) -> dict[str, Any]:
    indexed = _indexed_artifact(index, path)
    if indexed.get("authoritative") is not True:
        raise ValueError(f"{label} is not authoritative")
    if indexed.get("role") != expected_role:
        raise ValueError(f"{label} has the wrong authority-index role")
    actual = artifact_record(path)
    if indexed.get("sha256") != actual["sha256"]:
        raise ValueError(f"{label} authority-index SHA256 mismatch")
    if indexed.get("size_bytes") != actual["size_bytes"]:
        raise ValueError(f"{label} authority-index size mismatch")
    return actual


def _same_common_record(
    records: Sequence[Mapping[str, Any]],
    *,
    label: str,
    path_key: str = "path",
) -> dict[str, Any]:
    normalized = [
        {
            "path": str(
                _resolve_recorded_path(record.get(path_key), field=f"{label}.{path_key}")
            ),
            "sha256": record.get("sha256"),
            **(
                {"size_bytes": record.get("size_bytes")}
                if "size_bytes" in record
                else {}
            ),
        }
        for record in records
    ]
    if not normalized or any(item != normalized[0] for item in normalized[1:]):
        raise ValueError(f"{label} must be identical across every seed")
    return normalized[0]


def _runs_by_id(
    payload: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, dict[str, Any]]:
    raw_runs = payload.get("runs")
    if not isinstance(raw_runs, list) or not all(
        isinstance(run, dict) for run in raw_runs
    ):
        raise ValueError(f"{label}.runs must be a list of objects")
    runs = {str(run.get("method_id")): run for run in raw_runs}
    if len(runs) != len(raw_runs) or "None" in runs:
        raise ValueError(f"{label} contains duplicate or missing method IDs")
    return runs


def _validate_baheri_source_contract(manifest: Mapping[str, Any]) -> str:
    source = manifest.get("source_contract")
    if (
        not isinstance(source, dict)
        or source.get("schema") != BAHERI_SOURCE_CONTRACT_SCHEMA
    ):
        raise ValueError("Baheri replacement source contract is invalid")
    files = source.get("files")
    if not isinstance(files, list) or not files or not all(
        isinstance(item, dict) for item in files
    ):
        raise ValueError("Baheri replacement source contract files are invalid")
    roles = [str(item.get("role", "")) for item in files]
    if (
        not all(roles)
        or len(set(roles)) != len(roles)
        or set(roles) != BAHERI_REQUIRED_SOURCE_ROLES
    ):
        raise ValueError("Baheri replacement source contract roles are invalid")
    for item in files:
        _validate_record(item, label=f"Baheri replacement source {item.get('role')}")
    runtime_environment = source.get("runtime_environment")
    packages = (
        runtime_environment.get("packages")
        if isinstance(runtime_environment, dict)
        else None
    )
    if (
        not isinstance(runtime_environment, dict)
        or not isinstance(runtime_environment.get("python_implementation"), str)
        or not isinstance(runtime_environment.get("python_version"), str)
        or not isinstance(packages, dict)
        or set(packages) != {"numpy", "scipy", "POT", "PyYAML"}
        or not all(isinstance(value, str) and value for value in packages.values())
    ):
        raise ValueError("Baheri replacement runtime environment is invalid")
    canonical = {
        "schema": BAHERI_SOURCE_CONTRACT_SCHEMA,
        "files": files,
        "runtime_environment": runtime_environment,
    }
    source_hash = source.get("canonical_sha256")
    if source_hash != canonical_sha256(canonical):
        raise ValueError("Baheri replacement source contract canonical hash mismatch")
    post_run = source.get("post_run_verification")
    if (
        not isinstance(post_run, dict)
        or post_run.get("status") != "passed"
        or post_run.get("observed_canonical_sha256") != source_hash
    ):
        raise ValueError("Baheri replacement source contract is not post-run bound")
    return str(source_hash)


def _baheri_terminal_consistency(
    frozen_run: Mapping[str, Any],
    replacement_run: Mapping[str, Any],
) -> dict[str, Any]:
    frozen_extra = frozen_run.get("extra")
    replacement_extra = replacement_run.get("extra")
    if not isinstance(frozen_extra, dict) or not isinstance(replacement_extra, dict):
        raise ValueError("Baheri terminal runs are missing extra audit data")
    if int(frozen_extra.get("completed_rounds", -1)) != BAHERI_FROZEN_OUTER_ROUNDS:
        raise ValueError("frozen Baheri terminal is not the outer-500 result")
    replacement_completed_outer_rounds = int(
        replacement_extra.get("completed_rounds", -1)
    )
    base_completed_outer_rounds = int(frozen_extra.get("completed_rounds", -1))
    if (
        not 0 < replacement_completed_outer_rounds < BAHERI_FROZEN_OUTER_ROUNDS
        or base_completed_outer_rounds
        not in {BAHERI_FROZEN_OUTER_ROUNDS, replacement_completed_outer_rounds}
    ):
        raise ValueError("replacement Baheri terminal is not a valid early stop")
    frozen_raw = frozen_extra.get("offline_consensus_mean_weights")
    replacement_raw = replacement_extra.get("offline_consensus_mean_weights")
    if (
        not isinstance(frozen_raw, list)
        or not isinstance(replacement_raw, list)
        or not frozen_raw
        or len(frozen_raw) != len(replacement_raw)
    ):
        raise ValueError("Baheri terminal offline consensus weights are unaligned")
    frozen_weights = [float(value) for value in frozen_raw]
    replacement_weights = [float(value) for value in replacement_raw]
    if not all(math.isfinite(value) for value in frozen_weights + replacement_weights):
        raise ValueError("Baheri terminal offline consensus weights are nonfinite")
    deltas = [
        abs(replacement_value - frozen_value)
        for frozen_value, replacement_value in zip(
            frozen_weights,
            replacement_weights,
            strict=True,
        )
    ]
    l1_delta = float(sum(deltas))
    linf_delta = float(max(deltas))
    try:
        frozen_objective = float(frozen_run["final_wb_objective"])
        replacement_objective = float(replacement_run["final_wb_objective"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Baheri terminal objective is missing or invalid") from exc
    objective_delta = abs(replacement_objective - frozen_objective)
    if (
        not math.isfinite(frozen_objective)
        or not math.isfinite(replacement_objective)
        or l1_delta > BAHERI_MAX_WEIGHT_L1_DELTA
        or linf_delta > BAHERI_MAX_WEIGHT_LINF_DELTA
        or objective_delta > BAHERI_MAX_OBJECTIVE_ABS_DELTA
    ):
        raise ValueError(
            "Baheri shared-uniform early stop differs from the frozen "
            "outer-500 terminal"
        )
    return {
        "schema": BAHERI_TERMINAL_AUDIT_SCHEMA,
        "status": "passed",
        "base_completed_outer_rounds": base_completed_outer_rounds,
        "replacement_completed_outer_rounds": (
            replacement_completed_outer_rounds
        ),
        "offline_consensus_mean_weights": {
            "length": len(frozen_weights),
            "l1_delta": l1_delta,
            "linf_delta": linf_delta,
            "max_l1_delta": BAHERI_MAX_WEIGHT_L1_DELTA,
            "max_linf_delta": BAHERI_MAX_WEIGHT_LINF_DELTA,
        },
        "final_wb_objective": {
            "frozen": frozen_objective,
            "replacement": replacement_objective,
            "abs_delta": objective_delta,
            "max_abs_delta": BAHERI_MAX_OBJECTIVE_ABS_DELTA,
        },
    }


def _validate_baheri_replacement(
    *,
    curve_payload: Mapping[str, Any],
    root: Mapping[str, Any],
    seed: int,
) -> dict[str, Any] | None:
    replacement = root.get("baheri_projective_stop_replacement")
    if replacement is None:
        return None
    if (
        not isinstance(replacement, dict)
        or replacement.get("schema") != BAHERI_REPLACEMENT_SCHEMA
        or int(replacement.get("seed", -1)) != seed
        or replacement.get("claim_tier") != "controlled-baseline"
        or replacement.get("paper_exact") is not False
        or replacement.get("constraints_identical") is not False
        or replacement.get("initialization") != "shared_uniform"
        or replacement.get("initialization_is_paper_native") is not False
        or replacement.get("round_zero_is_actual_algorithm_state") is not True
        or replacement.get("outer_objective_trace")
        != "exact_emd_shared_log_mean_barycenter_after_each_completed_outer_iteration"
        or replacement.get("inner_gossip_objectives_recorded") is not False
        or replacement.get("trace_interpolation_or_monotone_filtering") is not False
        or replacement.get("post_stop_updates") is not False
        or not isinstance(replacement.get("constraint_difference"), str)
        or not replacement["constraint_difference"].strip()
        or replacement.get("replaced_method_id") != BAHERI_METHOD_ID
    ):
        raise ValueError(f"seed {seed} Baheri replacement disclosure is invalid")
    records: dict[str, tuple[Path, dict[str, Any]]] = {}
    for key in ("frozen_base_metrics", "replacement_manifest", "replacement_metrics"):
        record = replacement.get(key)
        if not isinstance(record, dict):
            raise ValueError(f"seed {seed} Baheri replacement is missing {key}")
        path = _validate_record(record, label=f"seed {seed} Baheri {key}")
        records[key] = (path, artifact_record(path))

    base_path = records["frozen_base_metrics"][0]
    metrics_path = records["replacement_metrics"][0]
    manifest_path = records["replacement_manifest"][0]
    base = _load_json(base_path, label="frozen six-method metrics")
    metrics = _load_json(metrics_path, label="Baheri replacement metrics")
    manifest = _load_json(manifest_path, label="Baheri replacement manifest")
    if (
        manifest.get("schema") != BAHERI_MANIFEST_SCHEMA
        or manifest.get("experiment") != BAHERI_MANIFEST_EXPERIMENT
        or manifest.get("dry_run") is not False
        or manifest.get("claim_tier") != "controlled-baseline"
        or manifest.get("paper_exact") is not False
    ):
        raise ValueError("Baheri replacement manifest identity is invalid")
    parameter_contract = manifest.get("parameter_contract")
    stopping_contract = manifest.get("stopping_contract")
    if (
        not isinstance(parameter_contract, dict)
        or not isinstance(
            parameter_contract.get("controlled_initialization"),
            str,
        )
        or "uniform" not in parameter_contract["controlled_initialization"]
        or not isinstance(parameter_contract.get("objective_trace"), str)
        or "completed outer" not in parameter_contract["objective_trace"]
        or not isinstance(parameter_contract.get("nonalignable"), str)
        or not parameter_contract["nonalignable"].strip()
        or not isinstance(stopping_contract, dict)
        or stopping_contract.get("stop_is_data_dependent") is not True
        or stopping_contract.get("post_stop_updates") is not False
    ):
        raise ValueError(
            "Baheri replacement initialization/trace/stop/constraint "
            "disclosure is invalid"
        )
    source_hash = _validate_baheri_source_contract(manifest)
    manifest_record = replacement["replacement_manifest"]
    if manifest_record.get("source_contract_sha256") != source_hash:
        raise ValueError("Baheri replacement manifest source hash is unbound")

    jobs = manifest.get("jobs")
    if not isinstance(jobs, list):
        raise ValueError("Baheri replacement manifest jobs must be a list")
    seed_jobs = [
        job
        for job in jobs
        if isinstance(job, dict) and int(job.get("seed", -1)) == seed
    ]
    if len(seed_jobs) != 1:
        raise ValueError(f"Baheri replacement manifest job is not unique for seed {seed}")
    job = seed_jobs[0]
    job_metrics = job.get("metrics")
    if not isinstance(job_metrics, dict):
        raise ValueError(f"Baheri replacement job lacks metrics for seed {seed}")
    job_path = _validate_record(
        job_metrics,
        label=f"seed {seed} Baheri manifest metrics",
    )
    if job_path != metrics_path:
        raise ValueError(f"Baheri replacement manifest metrics path differs for seed {seed}")
    validation = job.get("validation")
    if (
        job.get("source_contract_sha256") != source_hash
        or not isinstance(validation, dict)
        or validation.get("status") != "passed"
        or int(validation.get("seed", -1)) != seed
        or validation.get("method_id") != BAHERI_METHOD_ID
        or replacement.get("replacement_validation_sha256")
        != canonical_sha256(validation)
    ):
        raise ValueError(f"Baheri replacement job validation is unbound for seed {seed}")

    base_root = base.get("provenance_root")
    current_prior_root = {
        key: copy.deepcopy(value)
        for key, value in root.items()
        if key != "baheri_projective_stop_replacement"
    }
    if not isinstance(base_root, dict) or base_root != current_prior_root:
        raise ValueError(f"seed {seed} frozen base provenance chain drifted")
    base_config = base.get("resolved_config")
    metrics_config = metrics.get("resolved_config")
    curve_config = curve_payload.get("resolved_config")
    if not all(isinstance(item, dict) for item in (base_config, metrics_config, curve_config)):
        raise ValueError(f"seed {seed} replacement configs are invalid")
    assert isinstance(base_config, dict)
    assert isinstance(metrics_config, dict)
    assert isinstance(curve_config, dict)
    for field in (
        "measure_setting",
        "graph",
        "fixed_support",
        "evaluation",
        "seed",
        "seed_sweep",
    ):
        if base_config.get(field) != metrics_config.get(field):
            raise ValueError(
                f"seed {seed} replacement shared config drifted at {field}"
            )
    base_baselines = base_config.get("baselines")
    metrics_baselines = metrics_config.get("baselines")
    if not isinstance(base_baselines, dict) or not isinstance(metrics_baselines, dict):
        raise ValueError(f"seed {seed} replacement baseline configs are invalid")
    if BAHERI_METHOD_ID not in metrics_baselines:
        raise ValueError(f"seed {seed} replacement Baheri config is missing")

    base_runs = _runs_by_id(base, label=f"seed {seed} frozen base")
    metrics_runs = _runs_by_id(metrics, label=f"seed {seed} replacement")
    curve_runs = _runs_by_id(curve_payload, label=f"seed {seed} merged curve")
    if set(metrics_runs) != {BAHERI_METHOD_ID} or set(curve_runs) != set(base_runs):
        raise ValueError(f"seed {seed} replacement method set is invalid")
    preserved_hashes = replacement.get("preserved_run_payload_sha256")
    expected_preserved = set(base_runs) - {BAHERI_METHOD_ID}
    if not isinstance(preserved_hashes, dict) or set(preserved_hashes) != expected_preserved:
        raise ValueError(f"seed {seed} preserved run hash set is invalid")
    for method_id in expected_preserved:
        expected_hash = canonical_sha256(base_runs[method_id])
        if (
            preserved_hashes.get(method_id) != expected_hash
            or canonical_sha256(curve_runs[method_id]) != expected_hash
        ):
            raise ValueError(f"seed {seed} preserved run payload drifted: {method_id}")
    replacement_run_hash = canonical_sha256(metrics_runs[BAHERI_METHOD_ID])
    if (
        replacement.get("frozen_baheri_run_payload_sha256")
        != canonical_sha256(base_runs[BAHERI_METHOD_ID])
        or replacement.get("replacement_baheri_run_payload_sha256")
        != replacement_run_hash
        or canonical_sha256(curve_runs[BAHERI_METHOD_ID]) != replacement_run_hash
    ):
        raise ValueError(f"seed {seed} Baheri run replacement drifted")
    expected_terminal_consistency = _baheri_terminal_consistency(
        base_runs[BAHERI_METHOD_ID],
        metrics_runs[BAHERI_METHOD_ID],
    )
    if replacement.get("terminal_consistency") != expected_terminal_consistency:
        raise ValueError(f"seed {seed} Baheri terminal consistency audit drifted")

    expected_curve = copy.deepcopy(base)
    expected_runs = _runs_by_id(expected_curve, label=f"seed {seed} expected curve")
    expected_runs[BAHERI_METHOD_ID].clear()
    expected_runs[BAHERI_METHOD_ID].update(
        copy.deepcopy(metrics_runs[BAHERI_METHOD_ID])
    )
    expected_config = expected_curve["resolved_config"]
    expected_config["baselines"][BAHERI_METHOD_ID] = copy.deepcopy(
        metrics_baselines[BAHERI_METHOD_ID]
    )
    expected_curve["provenance_root"] = copy.deepcopy(dict(root))
    if expected_curve != dict(curve_payload):
        raise ValueError(
            f"seed {seed} merged payload changed outside Baheri run/config/provenance"
        )
    return {
        "seed": seed,
        "frozen_base_metrics": records["frozen_base_metrics"][1],
        "replacement_metrics": records["replacement_metrics"][1],
        "replacement_manifest": records["replacement_manifest"][1],
        "source_contract_sha256": source_hash,
        "terminal_consistency": expected_terminal_consistency,
        "preserved_run_payload_sha256": dict(preserved_hashes),
    }


def _validate_stable_outer_only_provenance(
    *,
    curve_metric_paths: Sequence[Path],
    curve_payloads: Sequence[Mapping[str, Any]],
    timing_metric_paths: Sequence[Path],
) -> dict[str, Any]:
    """Validate the stable deliverables without requiring deleted run histories.

    The stable metrics contain cryptographic payload bindings for all preserved
    methods and for the replaced Baheri run.  Once versioned experiment
    directories are intentionally removed, these bindings plus the live stable
    metrics, base metrics, timing metrics, and authority index form the
    reproducible rendering contract.
    """

    if len(curve_metric_paths) != len(curve_payloads):
        raise ValueError("curve metric paths and payloads must be aligned")
    if not curve_metric_paths or len(timing_metric_paths) != len(curve_metric_paths):
        raise ValueError("curve and timing provenance inputs must be nonempty and aligned")

    seeds: list[int] = []
    roots: list[Mapping[str, Any]] = []
    curve_records: list[dict[str, Any]] = []
    base_records: list[dict[str, Any]] = []
    timing_records: list[dict[str, Any]] = []
    archived_records: list[dict[str, Any]] = []
    replacement_records: list[dict[str, Any]] = []

    timing_by_seed: dict[int, Path] = {}
    for path in timing_metric_paths:
        payload = _load_json(path, label="timing metrics")
        seed = _seed(payload, label=f"timing metrics {path}")
        if seed in timing_by_seed:
            raise ValueError(f"duplicate timing provenance seed {seed}")
        timing_by_seed[seed] = path

    for path, payload in zip(curve_metric_paths, curve_payloads):
        seed = _seed(payload, label=f"curve metrics {path}")
        root = payload.get("provenance_root")
        if not isinstance(root, dict) or int(root.get("seed", -1)) != seed:
            raise ValueError(f"curve metrics seed {seed} is missing its provenance root")
        replacement = root.get("baheri_projective_stop_replacement")
        if (
            not isinstance(replacement, dict)
            or replacement.get("schema") != BAHERI_REPLACEMENT_SCHEMA
            or int(replacement.get("seed", -1)) != seed
            or replacement.get("outer_objective_trace")
            != "exact_emd_shared_log_mean_barycenter_after_each_completed_outer_iteration"
            or replacement.get("inner_gossip_objectives_recorded") is not False
            or replacement.get("trace_interpolation_or_monotone_filtering") is not False
            or replacement.get("post_stop_updates") is not False
        ):
            raise ValueError(f"seed {seed} stable Baheri replacement disclosure is invalid")

        runs = _runs_by_id(payload, label=f"seed {seed} stable curve")
        if set(runs) != {
            "ours_decentralized_free_support_itg",
            "uribe_2018_distributed_agd",
            "dvurechenskii_2018_apdsgd",
            "kroshnin_2019_accelerated_dual",
            BAHERI_METHOD_ID,
            "zhang_2023_a2dwb",
        }:
            raise ValueError(f"seed {seed} stable method set is invalid")
        preserved_hashes = replacement.get("preserved_run_payload_sha256")
        preserved_ids = set(runs) - {BAHERI_METHOD_ID}
        if not isinstance(preserved_hashes, dict) or set(preserved_hashes) != preserved_ids:
            raise ValueError(f"seed {seed} stable preserved run hash set is invalid")
        for method_id in preserved_ids:
            if canonical_sha256(runs[method_id]) != preserved_hashes[method_id]:
                raise ValueError(f"seed {seed} stable run payload drifted: {method_id}")
        if (
            canonical_sha256(runs[BAHERI_METHOD_ID])
            != replacement.get("replacement_baheri_run_payload_sha256")
        ):
            raise ValueError(f"seed {seed} stable Baheri run payload drifted")

        baheri_run = runs[BAHERI_METHOD_ID]
        trajectory = baheri_run.get("trajectory")
        extra = baheri_run.get("extra")
        if not isinstance(trajectory, dict) or not isinstance(extra, dict):
            raise ValueError(f"seed {seed} stable Baheri trajectory is invalid")
        rounds = trajectory.get("rounds")
        objectives = trajectory.get("objective_values")
        communication_rounds = trajectory.get("cumulative_communication_rounds")
        if (
            not isinstance(rounds, list)
            or not isinstance(objectives, list)
            or not isinstance(communication_rounds, list)
            or not rounds
            or len(rounds) != len(objectives)
            or len(rounds) != len(communication_rounds)
            or "communication_checkpoints" in extra
            or extra.get("communication_checkpoint_semantics") != "not_recorded"
            or extra.get("offline_consensus_aggregation")
            != "paper_shared_candidate_exp_normalize_mean_log_state_after_inner_consensus"
        ):
            raise ValueError(f"seed {seed} stable Baheri outer-only trace is invalid")
        if any(
            int(right) <= int(left)
            for left, right in zip(communication_rounds, communication_rounds[1:])
        ):
            raise ValueError(f"seed {seed} stable Baheri communication rounds are invalid")

        terminal = replacement.get("terminal_consistency")
        if (
            not isinstance(terminal, dict)
            or terminal.get("status") != "passed"
            or not math.isclose(
                float(dict(terminal.get("final_wb_objective", {})).get("replacement")),
                float(objectives[-1]),
                rel_tol=0.0,
                abs_tol=BAHERI_MAX_OBJECTIVE_ABS_DELTA,
            )
        ):
            raise ValueError(f"seed {seed} stable Baheri terminal audit is invalid")

        for key in ("formal_manifest", "added_metrics", "qualification"):
            record = root.get(key)
            if not isinstance(record, dict):
                raise ValueError(f"seed {seed} stable provenance is missing archived {key}")
            archived_records.append({"seed": seed, "role": key, **copy.deepcopy(record)})

        base_record = root.get("base_metrics")
        if not isinstance(base_record, dict):
            raise ValueError(f"seed {seed} stable provenance is missing base metrics")
        base_path = _validate_record(base_record, label=f"seed {seed} base metrics")
        base_records.append({"seed": seed, **artifact_record(base_path)})

        timing_path = timing_by_seed.get(seed)
        if timing_path is None:
            raise ValueError(f"seed {seed} stable timing metrics are missing")
        timing_records.append({"seed": seed, **artifact_record(timing_path)})
        curve_records.append({"seed": seed, **artifact_record(path)})
        replacement_records.append(
            {
                "seed": seed,
                "replacement_baheri_run_payload_sha256": replacement[
                    "replacement_baheri_run_payload_sha256"
                ],
                "preserved_run_payload_sha256": copy.deepcopy(preserved_hashes),
                "terminal_consistency": copy.deepcopy(terminal),
            }
        )
        seeds.append(seed)
        roots.append(root)

    if len(set(seeds)) != len(seeds) or set(timing_by_seed) != set(seeds):
        raise ValueError("stable curve and timing provenance seed sets differ")
    authority_record = _same_common_record(
        [dict(root["authority_index"]) for root in roots],
        label="authority index",
    )
    _validate_record(authority_record, label="authority index")
    return {
        "provenance_mode": STABLE_OUTER_ONLY_PROVENANCE_MODE,
        "authority_index": authority_record,
        "seeds": sorted(seeds),
        "num_seeds": len(seeds),
        "curve_metrics": sorted(curve_records, key=lambda item: int(item["seed"])),
        "timing_metrics": sorted(timing_records, key=lambda item: int(item["seed"])),
        "base_metrics": sorted(base_records, key=lambda item: int(item["seed"])),
        "archived_source_records": sorted(
            archived_records,
            key=lambda item: (int(item["seed"]), str(item["role"])),
        ),
        "baheri_projective_stop_replacements": sorted(
            replacement_records,
            key=lambda item: int(item["seed"]),
        ),
    }


def validate_merged_provenance(
    *,
    curve_metric_paths: Sequence[Path],
    curve_payloads: Sequence[Mapping[str, Any]],
    timing_metric_paths: Sequence[Path],
) -> dict[str, Any]:
    outer_only_replacements = [
        dict(payload.get("provenance_root", {})).get(
            "baheri_projective_stop_replacement"
        )
        for payload in curve_payloads
    ]
    legacy_formal_manifests = [
        _resolve_recorded_path(
            dict(payload.get("provenance_root", {}))
            .get("formal_manifest", {})
            .get("path"),
            field="formal_manifest.path",
        )
        for payload in curve_payloads
        if isinstance(dict(payload.get("provenance_root", {})).get("formal_manifest"), dict)
    ]
    if outer_only_replacements and all(
        isinstance(item, dict)
        and item.get("outer_objective_trace")
        == "exact_emd_shared_log_mean_barycenter_after_each_completed_outer_iteration"
        and item.get("inner_gossip_objectives_recorded") is False
        for item in outer_only_replacements
    ) and (
        len(legacy_formal_manifests) != len(curve_payloads)
        or any(not path.is_file() for path in legacy_formal_manifests)
    ):
        return _validate_stable_outer_only_provenance(
            curve_metric_paths=curve_metric_paths,
            curve_payloads=curve_payloads,
            timing_metric_paths=timing_metric_paths,
        )

    if len(curve_metric_paths) != len(curve_payloads):
        raise ValueError("curve metric paths and payloads must be aligned")
    if not curve_metric_paths or len(timing_metric_paths) != len(curve_metric_paths):
        raise ValueError("curve and timing provenance inputs must be nonempty and aligned")

    roots: list[Mapping[str, Any]] = []
    curve_records: list[dict[str, Any]] = []
    seeds: list[int] = []
    for path, payload in zip(curve_metric_paths, curve_payloads):
        seed = _seed(payload, label=f"curve metrics {path}")
        root = payload.get("provenance_root")
        if not isinstance(root, dict) or int(root.get("seed", -1)) != seed:
            raise ValueError(f"curve metrics seed {seed} is missing its provenance root")
        for key in (
            "authority_index",
            "formal_manifest",
            "base_metrics",
            "added_metrics",
        ):
            record = root.get(key)
            if not isinstance(record, dict):
                raise ValueError(f"curve metrics seed {seed} is missing provenance_root.{key}")
            _validate_record(record, label=f"seed {seed} {key}")
        qualification = root.get("qualification")
        if not isinstance(qualification, dict):
            raise ValueError(f"curve metrics seed {seed} is missing qualification provenance")
        _validate_record(
            qualification,
            label=f"seed {seed} qualification",
            path_key="artifact",
            require_size=False,
        )
        roots.append(root)
        seeds.append(seed)
        curve_records.append({"seed": seed, **artifact_record(path)})

    if len(set(seeds)) != len(seeds):
        raise ValueError("curve provenance contains duplicate seeds")
    authority_record = _same_common_record(
        [dict(root["authority_index"]) for root in roots],
        label="authority index",
    )
    manifest_record = _same_common_record(
        [dict(root["formal_manifest"]) for root in roots],
        label="formal manifest",
    )
    qualification_record = _same_common_record(
        [dict(root["qualification"]) for root in roots],
        label="qualification",
        path_key="artifact",
    )

    authority_path = _validate_record(authority_record, label="authority index")
    manifest_path = _validate_record(manifest_record, label="formal manifest")
    qualification_path = _validate_record(
        {
            "artifact": qualification_record["path"],
            "sha256": qualification_record["sha256"],
        },
        label="qualification",
        path_key="artifact",
        require_size=False,
    )
    authority = _load_json(authority_path, label="authority index")
    manifest = _load_json(manifest_path, label="formal manifest")
    figure3 = dict(dict(authority.get("figures", {})).get("figure3", {}))
    if figure3.get("overall_status") != "complete":
        raise ValueError("Figure 3 is not complete in the authority index")
    for component_name in ("objective_trajectories", "convergence_timing"):
        component = dict(dict(figure3.get("components", {})).get(component_name, {}))
        completed_seeds = component.get("completed_seeds")
        if (
            component.get("status") != "complete"
            or not isinstance(completed_seeds, list)
            or not set(seeds).issubset({int(item) for item in completed_seeds})
        ):
            raise ValueError(
                f"Figure 3 {component_name} is incomplete for the requested seeds"
            )
    if manifest.get("dry_run") is not False:
        raise ValueError("formal manifest must represent a completed non-dry run")
    manifest_qualification = manifest.get("qualification")
    if (
        not isinstance(manifest_qualification, dict)
        or manifest_qualification.get("artifact_sha256") != qualification_record["sha256"]
        or _resolve_recorded_path(
            manifest_qualification.get("artifact"),
            field="formal manifest qualification artifact",
        )
        != qualification_path
    ):
        raise ValueError("formal manifest qualification differs from merged provenance")

    timing_by_seed: dict[int, tuple[Path, Mapping[str, Any]]] = {}
    for path in timing_metric_paths:
        payload = _load_json(path, label="timing metrics")
        seed = _seed(payload, label=f"timing metrics {path}")
        if seed in timing_by_seed:
            raise ValueError(f"duplicate timing provenance seed {seed}")
        timing_by_seed[seed] = (path, payload)
    if set(timing_by_seed) != set(seeds):
        raise ValueError("curve and timing provenance seed sets differ")

    timing_records: list[dict[str, Any]] = []
    base_records: list[dict[str, Any]] = []
    added_records: list[dict[str, Any]] = []
    baheri_replacement_records: list[dict[str, Any]] = []
    for seed in sorted(seeds):
        curve_root = roots[seeds.index(seed)]
        base_path = _resolve_recorded_path(
            dict(curve_root["base_metrics"]).get("path"),
            field=f"seed {seed} base metrics path",
        )
        base_records.append(
            {
                "seed": seed,
                **_validate_indexed_artifact(
                    authority,
                    base_path,
                    label=f"seed {seed} base metrics",
                    expected_role=f"objective_trajectory_seed_{seed}",
                ),
            }
        )
        added_path = _resolve_recorded_path(
            dict(curve_root["added_metrics"]).get("path"),
            field=f"seed {seed} added metrics path",
        )
        jobs = manifest.get("jobs")
        if not isinstance(jobs, list):
            raise ValueError("formal manifest jobs must be a list")
        seed_jobs = [
            item
            for item in jobs
            if isinstance(item, dict) and int(item.get("seed", -1)) == seed
        ]
        if len(seed_jobs) != 1:
            raise ValueError(f"formal manifest must contain exactly one job for seed {seed}")
        job = seed_jobs[0]
        if (
            _resolve_recorded_path(
                job.get("metrics_path"),
                field=f"formal manifest metrics_path for seed {seed}",
            )
            != added_path
            or job.get("metrics_sha256") != file_sha256(added_path)
        ):
            raise ValueError(f"seed {seed} added metrics differ from the formal manifest")
        validation = job.get("validation")
        if not isinstance(validation, dict) or validation.get("status") != "passed":
            raise ValueError(f"formal validation did not pass for seed {seed}")
        if validation.get("qualification_sha256") != qualification_record["sha256"]:
            raise ValueError(f"formal qualification SHA256 mismatch for seed {seed}")
        added_records.append(
            {
                "seed": seed,
                **artifact_record(added_path),
            }
        )
        _validate_record(
            dict(curve_root["added_metrics"]),
            label=f"seed {seed} added metrics",
        )
        _validate_record(
            dict(curve_root["base_metrics"]),
            label=f"seed {seed} base metrics",
        )
        timing_path, _ = timing_by_seed[seed]
        timing_records.append(
            {
                "seed": seed,
                **_validate_indexed_artifact(
                    authority,
                    timing_path,
                    label=f"seed {seed} timing metrics",
                    expected_role=f"convergence_timing_seed_{seed}",
                ),
            }
        )
        replacement_record = _validate_baheri_replacement(
            curve_payload=curve_payloads[seeds.index(seed)],
            root=curve_root,
            seed=seed,
        )
        if replacement_record is not None:
            baheri_replacement_records.append(replacement_record)

    if baheri_replacement_records and len(baheri_replacement_records) != len(seeds):
        raise ValueError("Baheri replacement provenance must be present for every seed")
    result = {
        "authority_index": authority_record,
        "formal_manifest": manifest_record,
        "qualification": qualification_record,
        "seeds": sorted(seeds),
        "num_seeds": len(seeds),
        "curve_metrics": sorted(curve_records, key=lambda item: int(item["seed"])),
        "timing_metrics": timing_records,
        "base_metrics": base_records,
        "added_metrics": added_records,
    }
    if baheri_replacement_records:
        replacement_manifest_record = _same_common_record(
            [
                dict(record["replacement_manifest"])
                for record in baheri_replacement_records
            ],
            label="Baheri replacement manifest",
        )
        replacement_manifest_path = _validate_record(
            replacement_manifest_record,
            label="Baheri replacement manifest",
        )
        replacement_manifest = _load_json(
            replacement_manifest_path,
            label="Baheri replacement manifest",
        )
        jobs = replacement_manifest.get("jobs")
        job_seeds = (
            [int(job.get("seed", -1)) for job in jobs if isinstance(job, dict)]
            if isinstance(jobs, list)
            else []
        )
        if len(job_seeds) != len(jobs or []) or set(job_seeds) != set(seeds):
            raise ValueError("Baheri replacement manifest seed set differs")
        result["baheri_projective_stop_replacements"] = sorted(
            baheri_replacement_records,
            key=lambda item: int(item["seed"]),
        )
    return result


def validate_provenance_root(
    root: Mapping[str, Any],
    *,
    expected_num_seeds: int,
) -> dict[str, Any]:
    if int(root.get("num_seeds", -1)) != expected_num_seeds:
        raise ValueError("render provenance has the wrong seed count")
    seeds = root.get("seeds")
    if not isinstance(seeds, list) or len(seeds) != expected_num_seeds:
        raise ValueError("render provenance has an invalid seed set")
    collections = ["curve_metrics", "timing_metrics", "base_metrics"]
    if root.get("provenance_mode") != STABLE_OUTER_ONLY_PROVENANCE_MODE:
        collections.append("added_metrics")
    for collection in collections:
        records = root.get(collection)
        if not isinstance(records, list) or len(records) != expected_num_seeds:
            raise ValueError(f"render provenance {collection} is incomplete")
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(f"render provenance {collection} has an invalid record")
            _validate_record(record, label=f"render {collection}")
    curve_records = root["curve_metrics"]
    timing_records = root["timing_metrics"]
    curve_paths = [
        _resolve_recorded_path(record.get("path"), field="render curve metrics path")
        for record in curve_records
    ]
    timing_paths = [
        _resolve_recorded_path(record.get("path"), field="render timing metrics path")
        for record in timing_records
    ]
    curve_payloads = [
        _load_json(path, label="render curve metrics") for path in curve_paths
    ]
    rebuilt = validate_merged_provenance(
        curve_metric_paths=curve_paths,
        curve_payloads=curve_payloads,
        timing_metric_paths=timing_paths,
    )
    if dict(root) != rebuilt:
        raise ValueError("render provenance root does not match its current source chain")
    return rebuilt
