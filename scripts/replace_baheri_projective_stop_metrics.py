"""Replace only the Baheri run in the frozen six-method Figure 3 metrics.

The replacement is a controlled fixed-support baseline, not a paper-exact or
constraint-identical comparison.  All inputs are validated before any output is
written, and the resulting provenance binds both the frozen six-method metrics
and the projective-stop replacement chain.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = PROJECT_ROOT / "scripts" / "run_baheri_projective_stop_figure3.py"
BASE_ROOT = (
    PROJECT_ROOT
    / "tmp"
    / "figure3_added_baselines"
    / "merged_initial"
)
REPLACEMENT_ROOT = (
    PROJECT_ROOT
    / "tmp"
    / "figure3_added_baselines"
    / "baheri_run"
)
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "figure3_added_baselines"
    / "source_metrics"
)
METRICS_FILENAME = "baseline_comparison_metrics.json"
SEEDS = (3407, 3419, 3431, 3443, 3457)
METHOD_ID = "baheri_2025_log_gossip_sinkhorn"
EXPECTED_METHOD_IDS = (
    "ours_decentralized_free_support_itg",
    "uribe_2018_distributed_agd",
    "dvurechenskii_2018_apdsgd",
    "kroshnin_2019_accelerated_dual",
    METHOD_ID,
    "zhang_2023_a2dwb",
)
PRESERVED_METHOD_IDS = tuple(
    method_id for method_id in EXPECTED_METHOD_IDS if method_id != METHOD_ID
)
SHARED_CONFIG_FIELDS = (
    "measure_setting",
    "graph",
    "fixed_support",
    "evaluation",
    "seed",
    "seed_sweep",
)
MANIFEST_SCHEMA = "baheri_projective_stop_formal_manifest_v2"
MANIFEST_EXPERIMENT = (
    "figure3_baheri_shared_uniform_projective_stop_outer_only"
)
SOURCE_CONTRACT_SCHEMA = "baheri_projective_stop_source_contract_v3"
PROVENANCE_SCHEMA = "baheri_projective_stop_metrics_replacement_v2"
TERMINAL_AUDIT_SCHEMA = "baheri_projective_stop_terminal_consistency_v2"
REQUIRED_SOURCE_ROLES = frozenset(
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
FROZEN_COMPLETED_OUTER_ROUNDS = 500
MAX_TERMINAL_WEIGHT_L1_DELTA = 1.0e-8
MAX_TERMINAL_WEIGHT_LINF_DELTA = 1.0e-9
MAX_TERMINAL_OBJECTIVE_ABS_DELTA = 1.0e-10


class ReplacementContractError(ValueError):
    """Raised when the formal replacement cannot be proven safe."""


def _load_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReplacementContractError(f"cannot read valid {label} JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReplacementContractError(f"{label} JSON root must be an object: {path}")
    return payload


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


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def _artifact_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise ReplacementContractError(f"artifact is missing: {resolved}")
    return {
        "path": _display_path(resolved),
        "sha256": _sha256(resolved),
        "size_bytes": int(resolved.stat().st_size),
    }


def _resolve_path(value: Any, *, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ReplacementContractError(f"{field} must be a nonempty path")
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _validate_record(
    record: Mapping[str, Any],
    path: Path,
    *,
    label: str,
) -> None:
    if _resolve_path(record.get("path"), field=f"{label}.path") != path.resolve():
        raise ReplacementContractError(f"{label} path differs from the expected artifact")
    actual = _artifact_record(path)
    if (
        record.get("sha256") != actual["sha256"]
        or record.get("size_bytes") != actual["size_bytes"]
    ):
        raise ReplacementContractError(f"{label} hash or size mismatch")


def _runs_by_id(payload: Mapping[str, Any], *, label: str) -> dict[str, dict[str, Any]]:
    raw_runs = payload.get("runs")
    if not isinstance(raw_runs, list) or not all(isinstance(run, dict) for run in raw_runs):
        raise ReplacementContractError(f"{label}.runs must be a list of objects")
    runs = {str(run.get("method_id")): run for run in raw_runs}
    if len(runs) != len(raw_runs) or "None" in runs:
        raise ReplacementContractError(f"{label} contains duplicate or missing method IDs")
    return runs


def _resolved_config(payload: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    config = payload.get("resolved_config")
    if not isinstance(config, dict):
        raise ReplacementContractError(f"{label}.resolved_config must be an object")
    return config


def _load_replacement_runner() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_baheri_projective_stop_replacement_runner",
        RUNNER_PATH,
    )
    if spec is None or spec.loader is None:
        raise ReplacementContractError("cannot load the Baheri projective-stop validator")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _validate_source_contract(manifest: Mapping[str, Any]) -> str:
    source = manifest.get("source_contract")
    if not isinstance(source, dict) or source.get("schema") != SOURCE_CONTRACT_SCHEMA:
        raise ReplacementContractError("replacement manifest source contract is invalid")
    files = source.get("files")
    if not isinstance(files, list) or not files or not all(
        isinstance(item, dict) for item in files
    ):
        raise ReplacementContractError("replacement source contract files are invalid")
    roles = [str(item.get("role", "")) for item in files]
    if (
        not all(roles)
        or len(set(roles)) != len(roles)
        or set(roles) != REQUIRED_SOURCE_ROLES
    ):
        raise ReplacementContractError("replacement source contract roles are invalid")
    for item in files:
        source_path = _resolve_path(
            item.get("path"),
            field=f"replacement source file {item.get('role')}",
        )
        _validate_record(item, source_path, label=f"replacement source {item.get('role')}")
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
        raise ReplacementContractError(
            "replacement source contract runtime environment is invalid"
        )
    canonical = {
        "schema": SOURCE_CONTRACT_SCHEMA,
        "files": files,
        "runtime_environment": runtime_environment,
    }
    canonical_sha256 = source.get("canonical_sha256")
    if canonical_sha256 != _canonical_sha256(canonical):
        raise ReplacementContractError("replacement source contract canonical hash mismatch")
    post_run = source.get("post_run_verification")
    if (
        not isinstance(post_run, dict)
        or post_run.get("status") != "passed"
        or post_run.get("observed_canonical_sha256") != canonical_sha256
    ):
        raise ReplacementContractError("replacement source contract is not post-run bound")
    return str(canonical_sha256)


def _manifest_jobs(
    manifest: Mapping[str, Any],
    *,
    seeds: Sequence[int],
    source_contract_sha256: str,
) -> dict[int, Mapping[str, Any]]:
    if (
        manifest.get("schema") != MANIFEST_SCHEMA
        or manifest.get("experiment") != MANIFEST_EXPERIMENT
        or manifest.get("dry_run") is not False
        or manifest.get("claim_tier") != "controlled-baseline"
        or manifest.get("paper_exact") is not False
    ):
        raise ReplacementContractError("replacement manifest identity or claim tier is invalid")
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
        raise ReplacementContractError(
            "replacement manifest must disclose initialization, trace, stop, "
            "and non-identical constraints"
        )
    jobs = manifest.get("jobs")
    if not isinstance(jobs, list) or not all(isinstance(job, dict) for job in jobs):
        raise ReplacementContractError("replacement manifest jobs must be objects")
    jobs_by_seed = {int(job.get("seed", -1)): job for job in jobs}
    expected = {int(seed) for seed in seeds}
    if len(jobs_by_seed) != len(jobs) or set(jobs_by_seed) != expected:
        raise ReplacementContractError("replacement manifest seed set is not exact")
    for seed, job in jobs_by_seed.items():
        if job.get("source_contract_sha256") != source_contract_sha256:
            raise ReplacementContractError(
                f"replacement job source contract is unbound for seed {seed}"
            )
    return jobs_by_seed


def _validate_shared_contract(
    base: Mapping[str, Any],
    replacement: Mapping[str, Any],
    *,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    base_config = _resolved_config(base, label="frozen base")
    replacement_config = _resolved_config(replacement, label="replacement")
    for field in SHARED_CONFIG_FIELDS:
        if base_config.get(field) != replacement_config.get(field):
            raise ReplacementContractError(
                f"shared protocol mismatch at resolved_config.{field} for seed {seed}"
            )
    if int(base_config.get("seed", -1)) != seed:
        raise ReplacementContractError(f"frozen base seed mismatch for seed {seed}")
    return base_config, replacement_config


def _validate_job(
    *,
    job: Mapping[str, Any],
    replacement_path: Path,
    replacement_payload: Mapping[str, Any],
    seed: int,
    runner: Any,
) -> dict[str, Any]:
    record = job.get("metrics")
    if not isinstance(record, dict):
        raise ReplacementContractError(f"replacement job metrics record is missing for seed {seed}")
    _validate_record(record, replacement_path, label=f"replacement metrics seed {seed}")
    validation = job.get("validation")
    if not isinstance(validation, dict) or validation.get("status") != "passed":
        raise ReplacementContractError(f"replacement validation did not pass for seed {seed}")
    try:
        observed = runner.validate_metrics_payload(replacement_payload, expected_seed=seed)
    except Exception as exc:
        raise ReplacementContractError(
            f"replacement metrics validation failed for seed {seed}: {exc}"
        ) from exc
    if validation != observed:
        raise ReplacementContractError(
            f"replacement manifest validation is not bound to seed {seed} metrics"
        )
    return observed


def _terminal_consistency_audit(
    frozen_run: Mapping[str, Any],
    replacement_run: Mapping[str, Any],
) -> dict[str, Any]:
    frozen_extra = frozen_run.get("extra")
    replacement_extra = replacement_run.get("extra")
    if not isinstance(frozen_extra, dict) or not isinstance(replacement_extra, dict):
        raise ReplacementContractError("Baheri terminal runs must contain extra audit data")
    base_completed_outer_rounds = int(frozen_extra.get("completed_rounds", -1))
    replacement_completed_outer_rounds = int(
        replacement_extra.get("completed_rounds", -1)
    )
    if (
        not 0 < replacement_completed_outer_rounds < FROZEN_COMPLETED_OUTER_ROUNDS
        or base_completed_outer_rounds
        not in {
            FROZEN_COMPLETED_OUTER_ROUNDS,
            replacement_completed_outer_rounds,
        }
    ):
        raise ReplacementContractError(
            "base/replacement Baheri terminals do not form a valid outer-stop migration"
        )
    frozen_weights_raw = frozen_extra.get("offline_consensus_mean_weights")
    replacement_weights_raw = replacement_extra.get("offline_consensus_mean_weights")
    if (
        not isinstance(frozen_weights_raw, list)
        or not isinstance(replacement_weights_raw, list)
        or not frozen_weights_raw
        or len(frozen_weights_raw) != len(replacement_weights_raw)
    ):
        raise ReplacementContractError(
            "Baheri terminal offline consensus weights are missing or unaligned"
        )
    frozen_weights = [float(value) for value in frozen_weights_raw]
    replacement_weights = [float(value) for value in replacement_weights_raw]
    if not all(math.isfinite(value) for value in frozen_weights + replacement_weights):
        raise ReplacementContractError("Baheri terminal offline consensus weights are nonfinite")
    deltas = [
        abs(replacement_value - frozen_value)
        for frozen_value, replacement_value in zip(
            frozen_weights,
            replacement_weights,
            strict=True,
        )
    ]
    weight_l1_delta = float(sum(deltas))
    weight_linf_delta = float(max(deltas))
    try:
        frozen_objective = float(frozen_run["final_wb_objective"])
        replacement_objective = float(replacement_run["final_wb_objective"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplacementContractError("Baheri terminal objective is missing or invalid") from exc
    if not math.isfinite(frozen_objective) or not math.isfinite(replacement_objective):
        raise ReplacementContractError("Baheri terminal objective is nonfinite")
    objective_abs_delta = abs(replacement_objective - frozen_objective)
    if (
        weight_l1_delta > MAX_TERMINAL_WEIGHT_L1_DELTA
        or weight_linf_delta > MAX_TERMINAL_WEIGHT_LINF_DELTA
        or objective_abs_delta > MAX_TERMINAL_OBJECTIVE_ABS_DELTA
    ):
        raise ReplacementContractError(
            "Baheri outer-only shared-candidate terminal is inconsistent with "
            "the accepted prior terminal"
        )
    return {
        "schema": TERMINAL_AUDIT_SCHEMA,
        "status": "passed",
        "base_completed_outer_rounds": base_completed_outer_rounds,
        "replacement_completed_outer_rounds": (
            replacement_completed_outer_rounds
        ),
        "offline_consensus_mean_weights": {
            "length": len(frozen_weights),
            "l1_delta": weight_l1_delta,
            "linf_delta": weight_linf_delta,
            "max_l1_delta": MAX_TERMINAL_WEIGHT_L1_DELTA,
            "max_linf_delta": MAX_TERMINAL_WEIGHT_LINF_DELTA,
        },
        "final_wb_objective": {
            "frozen": frozen_objective,
            "replacement": replacement_objective,
            "abs_delta": objective_abs_delta,
            "max_abs_delta": MAX_TERMINAL_OBJECTIVE_ABS_DELTA,
        },
    }


def replace_seed_metrics(
    *,
    base_path: Path,
    replacement_path: Path,
    manifest_path: Path,
    job: Mapping[str, Any],
    source_contract_sha256: str,
    seed: int,
    runner: Any,
) -> dict[str, Any]:
    base = _load_json(base_path, label="frozen six-method metrics")
    replacement = _load_json(replacement_path, label="Baheri replacement metrics")
    base_config, replacement_config = _validate_shared_contract(
        base,
        replacement,
        seed=seed,
    )
    base_runs = _runs_by_id(base, label="frozen base")
    replacement_runs = _runs_by_id(replacement, label="replacement")
    if set(base_runs) != set(EXPECTED_METHOD_IDS):
        raise ReplacementContractError("frozen base must contain exactly the six Figure 3 methods")
    if set(replacement_runs) != {METHOD_ID}:
        raise ReplacementContractError("replacement metrics must contain only Baheri--Vahid")
    observed_validation = _validate_job(
        job=job,
        replacement_path=replacement_path,
        replacement_payload=replacement,
        seed=seed,
        runner=runner,
    )
    replacement_run = replacement_runs[METHOD_ID]
    extra = replacement_run.get("extra")
    if (
        not isinstance(extra, dict)
        or extra.get("claim_tier") != "controlled-baseline"
        or extra.get("initialization") != "shared_uniform"
        or not isinstance(extra.get("initialization_audit"), dict)
        or extra["initialization_audit"].get("round_zero_is_shared_uniform")
        is not True
        or not isinstance(extra.get("paper_constraint_alignment"), dict)
        or extra["paper_constraint_alignment"].get(
            "same_free_support_feasible_set_as_ours"
        )
        is not False
    ):
        raise ReplacementContractError(
            "Baheri replacement must disclose controlled-baseline, non-identical constraints"
        )
    base_baselines = base_config.get("baselines")
    replacement_baselines = replacement_config.get("baselines")
    if not isinstance(base_baselines, dict) or not isinstance(replacement_baselines, dict):
        raise ReplacementContractError("resolved baseline configurations must be objects")
    if METHOD_ID not in base_baselines or METHOD_ID not in replacement_baselines:
        raise ReplacementContractError("Baheri resolved baseline configuration is missing")
    terminal_consistency = _terminal_consistency_audit(
        base_runs[METHOD_ID],
        replacement_run,
    )

    preserved_hashes = {
        method_id: _canonical_sha256(base_runs[method_id])
        for method_id in PRESERVED_METHOD_IDS
    }
    merged = copy.deepcopy(base)
    merged_runs = _runs_by_id(merged, label="merged output")
    merged_runs[METHOD_ID].clear()
    merged_runs[METHOD_ID].update(copy.deepcopy(replacement_run))
    merged_config = _resolved_config(merged, label="merged output")
    merged_baselines = merged_config["baselines"]
    merged_baselines[METHOD_ID] = copy.deepcopy(replacement_baselines[METHOD_ID])
    for method_id, expected_hash in preserved_hashes.items():
        if _canonical_sha256(merged_runs[method_id]) != expected_hash:
            raise ReplacementContractError(f"preserved run payload drifted: {method_id}")

    prior_root = base.get("provenance_root")
    if not isinstance(prior_root, dict):
        raise ReplacementContractError("frozen six-method base is missing provenance_root")
    provenance_root = copy.deepcopy(prior_root)
    provenance_root["baheri_projective_stop_replacement"] = {
        "schema": PROVENANCE_SCHEMA,
        "seed": seed,
        "claim_tier": "controlled-baseline",
        "paper_exact": False,
        "constraints_identical": False,
        "initialization": "shared_uniform",
        "initialization_is_paper_native": False,
        "round_zero_is_actual_algorithm_state": True,
        "outer_objective_trace": (
            "exact_emd_shared_log_mean_barycenter_after_each_completed_outer_iteration"
        ),
        "inner_gossip_objectives_recorded": False,
        "trace_interpolation_or_monotone_filtering": False,
        "post_stop_updates": False,
        "constraint_difference": (
            "Baheri uses a fixed common support; the proposed method uses free support."
        ),
        "replaced_method_id": METHOD_ID,
        "frozen_base_metrics": _artifact_record(base_path),
        "replacement_manifest": {
            **_artifact_record(manifest_path),
            "source_contract_sha256": source_contract_sha256,
        },
        "replacement_metrics": _artifact_record(replacement_path),
        "replacement_validation_sha256": _canonical_sha256(observed_validation),
        "terminal_consistency": terminal_consistency,
        "preserved_run_payload_sha256": preserved_hashes,
        "frozen_baheri_run_payload_sha256": _canonical_sha256(base_runs[METHOD_ID]),
        "replacement_baheri_run_payload_sha256": _canonical_sha256(replacement_run),
    }
    merged["provenance_root"] = provenance_root
    return merged


def replace_all(
    *,
    base_root: Path,
    replacement_root: Path,
    manifest_path: Path,
    output_root: Path,
    seeds: Sequence[int] = SEEDS,
) -> list[Path]:
    normalized_seeds = tuple(int(seed) for seed in seeds)
    if not normalized_seeds or len(set(normalized_seeds)) != len(normalized_seeds):
        raise ReplacementContractError("replacement seeds must be nonempty and unique")
    manifest = _load_json(manifest_path, label="replacement manifest")
    source_contract_sha256 = _validate_source_contract(manifest)
    jobs = _manifest_jobs(
        manifest,
        seeds=normalized_seeds,
        source_contract_sha256=source_contract_sha256,
    )
    runner = _load_replacement_runner()
    prepared: list[tuple[Path, dict[str, Any]]] = []
    for seed in normalized_seeds:
        base_path = base_root / f"seed_{seed}" / METRICS_FILENAME
        replacement_path = (
            replacement_root / f"seed_{seed}" / "run" / METRICS_FILENAME
        )
        output_path = output_root / f"seed_{seed}" / METRICS_FILENAME
        prepared.append(
            (
                output_path,
                replace_seed_metrics(
                    base_path=base_path,
                    replacement_path=replacement_path,
                    manifest_path=manifest_path,
                    job=jobs[seed],
                    source_contract_sha256=source_contract_sha256,
                    seed=seed,
                    runner=runner,
                ),
            )
        )
    output_paths: list[Path] = []
    for output_path, payload in prepared:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(json.dumps(payload, indent=2, sort_keys=True))
        temporary_path.replace(output_path)
        output_paths.append(output_path)
    return output_paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", type=Path, default=BASE_ROOT)
    parser.add_argument("--replacement-root", type=Path, default=REPLACEMENT_ROOT)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    replacement_root = args.replacement_root.resolve()
    manifest_path = (
        args.manifest.resolve()
        if args.manifest is not None
        else replacement_root / "manifest.json"
    )
    paths = replace_all(
        base_root=args.base_root.resolve(),
        replacement_root=replacement_root,
        manifest_path=manifest_path,
        output_root=args.output_root.resolve(),
        seeds=args.seeds,
    )
    print(
        json.dumps(
            {
                "status": "passed",
                "claim_tier": "controlled-baseline",
                "constraints_identical": False,
                "outputs": [_display_path(path) for path in paths],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
