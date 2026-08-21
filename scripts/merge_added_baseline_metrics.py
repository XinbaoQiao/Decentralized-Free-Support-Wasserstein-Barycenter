from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADDED_RUNNER = PROJECT_ROOT / "scripts" / "run_added_baseline_figure3.py"
ORIGINAL_METHOD_IDS = (
    "ours_decentralized_free_support_itg",
    "uribe_2018_distributed_agd",
    "dvurechenskii_2018_apdsgd",
    "kroshnin_2019_accelerated_dual",
)
CONTROLLED_METHOD_IDS = (
    "baheri_2025_log_gossip_sinkhorn",
    "zhang_2023_a2dwb",
)
SOURCE_CONTRACT_SCHEMA = "figure3_added_baselines_source_contract_v1"
SOURCE_CONTRACT_ROLES = {
    "formal_config",
    "baseline_runner",
    "orchestrator",
    "baheri2025",
    "zhang2023",
}
FROZEN_TOP_LEVEL_FIELDS = (
    "budget",
    "centralized_reference",
    "common_initialization",
    "convergence_policy",
    "execution",
    "fixed_support",
    "graph",
    "measure_setting",
)
FROZEN_RESOLVED_CONFIG_FIELDS = (
    "budget",
    "evaluation",
    "execution",
    "fixed_support",
    "graph",
    "measure_setting",
    "seed",
    "seed_sweep",
)
PROTOCOL_AMENDMENT_SCHEMA = (
    "a2dwb_post_formal_protocol_amendment_provenance_v1"
)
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
EXPECTED_FAILED_FORMAL_SEEDS = [3431, 3457]


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"metrics root must be a mapping: {path}")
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


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _resolve_recorded_path(value: Any, *, field: str) -> Path:
    if value in (None, ""):
        raise ValueError(f"{field} is missing")
    path = Path(str(value))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _artifact_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise ValueError(f"artifact is missing: {resolved}")
    return {
        "path": str(path),
        "sha256": _sha256(resolved),
        "size_bytes": int(resolved.stat().st_size),
    }


def _validated_protocol_amendment(
    *,
    qualification: dict[str, Any],
    qualification_path: Path,
    qualification_sha256: str,
) -> dict[str, Any]:
    payload = _read_json(qualification_path)
    amendment = payload.get("post_formal_amendment")
    if (
        not isinstance(amendment, dict)
        or amendment != EXPECTED_PROTOCOL_AMENDMENT
    ):
        raise ValueError("formal qualification protocol amendment is invalid")
    if qualification.get("post_formal_amendment") != amendment:
        raise ValueError("formal manifest protocol amendment differs from qualification")

    runner = _load_added_runner()
    expected_protocol = runner.A2DWB_NUMERICAL_AUDIT_PROTOCOL
    expected_thresholds = {
        "max_expression_relative_error": (
            runner.A2DWB_MAX_EXPRESSION_RELATIVE_ERROR
        ),
        "max_softmax_input_reconstruction_error": (
            runner.A2DWB_MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
        ),
        "max_primal_weight_l1_reconstruction_error": (
            runner.A2DWB_MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
        ),
    }
    protocol = payload.get("numerical_audit_protocol")
    thresholds = payload.get("numerical_audit_thresholds")
    reference_precision = payload.get("reference_precision")
    if protocol != expected_protocol:
        raise ValueError("formal qualification numerical audit protocol is invalid")
    if thresholds != expected_thresholds:
        raise ValueError("formal qualification numerical audit thresholds are invalid")
    if (
        not isinstance(reference_precision, dict)
        or reference_precision.get("dtype") != "longdouble"
        or int(reference_precision.get("bits", -1)) <= 53
        or int(reference_precision.get("float64_bits", -1)) != 53
        or float(reference_precision.get("eps", float("nan"))) <= 0.0
    ):
        raise ValueError("formal qualification reference precision is invalid")
    for field, expected in (
        ("numerical_audit_protocol", protocol),
        ("numerical_audit_thresholds", thresholds),
        ("reference_precision", reference_precision),
    ):
        if qualification.get(field) != expected:
            raise ValueError(
                f"formal manifest {field} differs from qualification artifact"
            )

    failed = payload.get("failed_formal_manifest")
    if not isinstance(failed, dict):
        raise ValueError("formal qualification is missing failed-formal provenance")
    failed_path = _resolve_recorded_path(
        failed.get("artifact"),
        field="legacy failed formal manifest",
    )
    failed_sha256 = failed.get("artifact_sha256")
    source_contract_sha256 = failed.get("source_contract_sha256")
    legacy_qualification_sha256 = failed.get("legacy_qualification_sha256")
    if (
        not failed_path.is_file()
        or not _is_sha256(failed_sha256)
        or _sha256(failed_path) != failed_sha256
        or not _is_sha256(source_contract_sha256)
        or not _is_sha256(legacy_qualification_sha256)
        or failed.get("failed_seeds") != EXPECTED_FAILED_FORMAL_SEEDS
        or failed.get("legacy_failure_gate")
        != EXPECTED_PROTOCOL_AMENDMENT["legacy_gate"]
        or failed.get("legacy_metrics_reused_as_pass_evidence") is not False
    ):
        raise ValueError("formal qualification failed-formal provenance is invalid")
    failed_manifest = _read_json(failed_path)
    failed_source_contract = failed_manifest.get("source_contract")
    failed_qualification = failed_manifest.get("qualification")
    if (
        not isinstance(failed_source_contract, dict)
        or failed_source_contract.get("canonical_sha256")
        != source_contract_sha256
        or not isinstance(failed_qualification, dict)
        or failed_qualification.get("artifact_sha256")
        != legacy_qualification_sha256
    ):
        raise ValueError("legacy failed manifest does not match qualification provenance")
    manifest_failed_fields = {
        "failed_formal_manifest": str(failed_path),
        "failed_formal_manifest_sha256": failed_sha256,
        "failed_formal_source_contract_sha256": source_contract_sha256,
        "failed_formal_legacy_qualification_sha256": legacy_qualification_sha256,
    }
    for field, expected in manifest_failed_fields.items():
        recorded = qualification.get(field)
        if field == "failed_formal_manifest":
            recorded = str(
                _resolve_recorded_path(
                    recorded,
                    field="formal manifest legacy failed manifest",
                )
            )
        if recorded != expected:
            raise ValueError(
                f"formal manifest {field} differs from qualification artifact"
            )

    return {
        "schema": PROTOCOL_AMENDMENT_SCHEMA,
        **copy.deepcopy(amendment),
        "qualification": {
            "artifact": str(qualification_path),
            "sha256": qualification_sha256,
        },
        "numerical_audit_protocol": protocol,
        "numerical_audit_thresholds": copy.deepcopy(thresholds),
        "reference_precision": copy.deepcopy(reference_precision),
        "failed_formal_manifest": {
            "artifact": str(failed_path),
            "sha256": failed_sha256,
            "source_contract_sha256": source_contract_sha256,
            "legacy_qualification_sha256": legacy_qualification_sha256,
            "failed_seeds": list(EXPECTED_FAILED_FORMAL_SEEDS),
            "legacy_failure_gate": failed["legacy_failure_gate"],
            "legacy_metrics_reused_as_pass_evidence": False,
        },
    }


def _load_added_runner() -> Any:
    module_name = "_merge_added_baseline_runner"
    spec = importlib.util.spec_from_file_location(module_name, ADDED_RUNNER)
    if spec is None or spec.loader is None:
        raise ValueError("cannot import the added-baseline validation gate")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _validate_authoritative_base(
    *,
    authority_index_path: Path,
    base_metrics_path: Path,
    seed: int,
) -> dict[str, Any]:
    index = _read_json(authority_index_path)
    figure = dict(dict(index.get("figures", {})).get("figure3", {}))
    component = dict(dict(figure.get("components", {})).get("objective_trajectories", {}))
    if figure.get("overall_status") != "complete" or component.get("status") != "complete":
        raise ValueError("Figure 3 objective trajectories are not complete in authority index")
    completed_seeds = component.get("completed_seeds")
    if not isinstance(completed_seeds, list) or seed not in {
        int(item) for item in completed_seeds
    }:
        raise ValueError(f"seed {seed} is not complete in authority index")

    expected_role = f"objective_trajectory_seed_{seed}"
    candidates = [
        item
        for item in component.get("artifacts", [])
        if isinstance(item, dict) and item.get("role") == expected_role
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"authority index must contain exactly one artifact with role {expected_role}"
        )
    artifact = candidates[0]
    if artifact.get("authoritative") is not True:
        raise ValueError(f"base metrics are not authoritative for seed {seed}")
    indexed_path = _resolve_recorded_path(
        artifact.get("path"),
        field=f"authority artifact path for seed {seed}",
    )
    if indexed_path != base_metrics_path.resolve():
        raise ValueError(f"base metrics path differs from authority index for seed {seed}")
    expected_size = artifact.get("size_bytes")
    if not isinstance(expected_size, int) or expected_size < 0:
        raise ValueError(f"authority artifact size is invalid for seed {seed}")
    actual_size = int(base_metrics_path.stat().st_size)
    if actual_size != expected_size:
        raise ValueError(f"base metrics size mismatch for seed {seed}")
    expected_sha256 = artifact.get("sha256")
    if not _is_sha256(expected_sha256):
        raise ValueError(f"authority artifact SHA256 is invalid for seed {seed}")
    actual_sha256 = _sha256(base_metrics_path)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"base metrics SHA256 mismatch for seed {seed}")
    return {
        "path": str(base_metrics_path),
        "sha256": actual_sha256,
        "size_bytes": actual_size,
    }


def _validate_formal_added(
    *,
    formal_manifest_path: Path,
    added_metrics_path: Path,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, Any]]:
    manifest = _read_json(formal_manifest_path)
    if manifest.get("dry_run") is not False:
        raise ValueError("formal manifest must be a non-dry run")
    if manifest.get("experiment") != "figure3_added_controlled_baselines":
        raise ValueError("formal manifest has the wrong experiment identity")

    source_contract = manifest.get("source_contract")
    if not isinstance(source_contract, dict):
        raise ValueError("formal manifest is missing source_contract")
    if source_contract.get("schema") != SOURCE_CONTRACT_SCHEMA:
        raise ValueError("formal manifest source_contract schema is invalid")
    files = source_contract.get("files")
    if not isinstance(files, list) or len(files) != len(SOURCE_CONTRACT_ROLES):
        raise ValueError("formal manifest source_contract must contain exactly five files")
    if not all(isinstance(item, dict) for item in files):
        raise ValueError("formal manifest source_contract files must be mappings")
    roles = [str(item.get("role", "")) for item in files]
    if len(set(roles)) != len(roles) or set(roles) != SOURCE_CONTRACT_ROLES:
        raise ValueError("formal manifest source_contract roles are invalid")
    for item in files:
        role = str(item["role"])
        source_path = _resolve_recorded_path(
            item.get("path"),
            field=f"source_contract path for {role}",
        )
        if not source_path.is_file():
            raise ValueError(f"source_contract file is missing for {role}")
        expected_size = item.get("size_bytes")
        if not isinstance(expected_size, int) or expected_size <= 0:
            raise ValueError(f"source_contract size is invalid for {role}")
        if int(source_path.stat().st_size) != expected_size:
            raise ValueError(f"source_contract size mismatch for {role}")
        expected_sha256 = item.get("sha256")
        if not _is_sha256(expected_sha256):
            raise ValueError(f"source_contract SHA256 is invalid for {role}")
        if _sha256(source_path) != expected_sha256:
            raise ValueError(f"source_contract SHA256 mismatch for {role}")
    source_contract_sha256 = source_contract.get("canonical_sha256")
    if not _is_sha256(source_contract_sha256):
        raise ValueError("formal manifest source_contract canonical SHA256 is invalid")
    canonical_payload = {"schema": SOURCE_CONTRACT_SCHEMA, "files": files}
    if _canonical_sha256(canonical_payload) != source_contract_sha256:
        raise ValueError("formal manifest source_contract canonical SHA256 mismatch")
    post_run = source_contract.get("post_run_verification")
    if not isinstance(post_run, dict) or post_run.get("status") != "passed":
        raise ValueError("formal manifest source_contract post-run verification did not pass")
    if (
        post_run.get("expected_canonical_sha256") != source_contract_sha256
        or post_run.get("observed_canonical_sha256") != source_contract_sha256
    ):
        raise ValueError("formal manifest source_contract post-run verification is unbound")

    qualification = manifest.get("qualification")
    if not isinstance(qualification, dict):
        raise ValueError("formal manifest is missing qualification evidence")
    qualification_sha256 = qualification.get("artifact_sha256")
    if not _is_sha256(qualification_sha256):
        raise ValueError("formal manifest qualification SHA256 is invalid")
    qualification_path = _resolve_recorded_path(
        qualification.get("artifact"),
        field="formal manifest qualification artifact",
    )
    if not qualification_path.is_file():
        raise ValueError("formal manifest qualification artifact is missing")
    if _sha256(qualification_path) != qualification_sha256:
        raise ValueError("formal manifest qualification artifact SHA256 mismatch")
    protocol_amendment = _validated_protocol_amendment(
        qualification=qualification,
        qualification_path=qualification_path,
        qualification_sha256=str(qualification_sha256),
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
    manifest_metrics_path = _resolve_recorded_path(
        job.get("metrics_path"),
        field=f"formal metrics_path for seed {seed}",
    )
    if manifest_metrics_path != added_metrics_path.resolve():
        raise ValueError(f"added metrics path differs from formal manifest for seed {seed}")
    expected_metrics_sha256 = job.get("metrics_sha256")
    if not _is_sha256(expected_metrics_sha256):
        raise ValueError(f"formal metrics SHA256 is invalid for seed {seed}")
    actual_metrics_sha256 = _sha256(added_metrics_path)
    if actual_metrics_sha256 != expected_metrics_sha256:
        raise ValueError(f"added metrics SHA256 mismatch for seed {seed}")

    validation = job.get("validation")
    if not isinstance(validation, dict) or validation.get("status") != "passed":
        raise ValueError(f"formal validation did not pass for seed {seed}")
    method_ids = validation.get("method_ids")
    if (
        not isinstance(method_ids, list)
        or len(method_ids) != len(CONTROLLED_METHOD_IDS)
        or set(method_ids) != set(CONTROLLED_METHOD_IDS)
    ):
        raise ValueError(f"formal validation methods are not exact for seed {seed}")
    if validation.get("qualification_sha256") != qualification_sha256:
        raise ValueError(f"formal qualification SHA256 mismatch for seed {seed}")
    if job.get("source_contract_sha256") != source_contract_sha256:
        raise ValueError(f"formal job source_contract SHA256 mismatch for seed {seed}")
    if validation.get("source_contract_sha256") != source_contract_sha256:
        raise ValueError(
            f"formal validation source_contract SHA256 mismatch for seed {seed}"
        )

    runner = _load_added_runner()
    try:
        runner_validation = runner.validate_metrics(
            added_metrics_path,
            expected_seed=seed,
            expected_qualification_sha256=str(qualification_sha256),
        )
    except runner.ExperimentContractError as exc:
        raise ValueError(f"added metrics validation failed for seed {seed}: {exc}") from exc
    if runner_validation.get("status") != "passed":
        raise ValueError(f"added metrics validation did not pass for seed {seed}")
    return (
        {
            "path": str(added_metrics_path),
            "sha256": actual_metrics_sha256,
            "size_bytes": int(added_metrics_path.stat().st_size),
        },
        {
            "artifact": str(qualification_path),
            "sha256": str(qualification_sha256),
        },
        str(source_contract_sha256),
        protocol_amendment,
    )


def _runs_by_id(metrics: dict[str, Any], *, source: str) -> dict[str, dict[str, Any]]:
    runs = [item for item in metrics.get("runs", []) if isinstance(item, dict)]
    by_id = {str(item.get("method_id")): item for item in runs}
    if len(by_id) != len(runs):
        raise ValueError(f"{source} contains duplicate or missing method IDs")
    return by_id


def _require_equal_frozen_protocol(
    base: dict[str, Any],
    added: dict[str, Any],
) -> None:
    for field in FROZEN_TOP_LEVEL_FIELDS:
        if base.get(field) != added.get(field):
            raise ValueError(f"frozen protocol mismatch at top-level field {field}")
    base_config = dict(base.get("resolved_config", {}))
    added_config = dict(added.get("resolved_config", {}))
    for field in FROZEN_RESOLVED_CONFIG_FIELDS:
        if base_config.get(field) != added_config.get(field):
            raise ValueError(f"frozen protocol mismatch at resolved_config.{field}")


def merge_metrics(
    *,
    base_metrics_path: Path,
    added_metrics_path: Path,
    authority_index_path: Path,
    formal_manifest_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    base = _read_json(base_metrics_path)
    added = _read_json(added_metrics_path)
    base_config = dict(base.get("resolved_config", {}))
    added_config = dict(added.get("resolved_config", {}))
    try:
        seed = int(base_config["seed"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("base metrics resolved_config.seed is missing or invalid") from exc
    if added_config.get("seed") != seed:
        raise ValueError("added metrics seed differs from base metrics seed")
    base_provenance = _validate_authoritative_base(
        authority_index_path=authority_index_path,
        base_metrics_path=base_metrics_path,
        seed=seed,
    )
    (
        added_provenance,
        qualification_provenance,
        source_contract_sha256,
        protocol_amendment,
    ) = _validate_formal_added(
        formal_manifest_path=formal_manifest_path,
        added_metrics_path=added_metrics_path,
        seed=seed,
    )
    _require_equal_frozen_protocol(base, added)
    base_runs = _runs_by_id(base, source="base metrics")
    added_runs = _runs_by_id(added, source="added metrics")
    missing_original = [method_id for method_id in ORIGINAL_METHOD_IDS if method_id not in base_runs]
    if missing_original:
        raise ValueError(f"base metrics missing original methods: {', '.join(missing_original)}")
    if set(added_runs) != set(CONTROLLED_METHOD_IDS):
        raise ValueError(
            "added metrics must contain exactly the two controlled methods: "
            + ", ".join(CONTROLLED_METHOD_IDS)
        )
    for method_id in CONTROLLED_METHOD_IDS:
        extra = dict(added_runs[method_id].get("extra", {}))
        if extra.get("claim_tier") != "controlled-baseline":
            raise ValueError(f"{method_id} must declare claim_tier=controlled-baseline")
        trajectory = dict(added_runs[method_id].get("trajectory", {}))
        rounds = list(trajectory.get("rounds", []))
        if not rounds or int(rounds[0]) != 0:
            raise ValueError(f"{method_id} must record a native round-zero checkpoint")

    merged = copy.deepcopy(base)
    merged["runs"] = [
        *[copy.deepcopy(base_runs[method_id]) for method_id in ORIGINAL_METHOD_IDS],
        *[copy.deepcopy(added_runs[method_id]) for method_id in CONTROLLED_METHOD_IDS],
    ]
    merged_config = copy.deepcopy(dict(merged["resolved_config"]))
    base_baselines = copy.deepcopy(dict(merged_config.get("baselines", {})))
    added_baselines = dict(dict(added["resolved_config"]).get("baselines", {}))
    for method_id in CONTROLLED_METHOD_IDS:
        if method_id not in added_baselines:
            raise ValueError(f"added resolved config missing baseline block for {method_id}")
        base_baselines[method_id] = copy.deepcopy(added_baselines[method_id])
    merged_config["baselines"] = base_baselines
    merged_config["claim_tier"] = "controlled-baseline-augmented-figure"
    merged_config["requested_change"] = "add_baheri_v4_and_a2dwb_v1_controlled_objective_curves"
    merged_config["output_dir"] = str(output_path.parent)
    merged["resolved_config"] = merged_config
    merged["runtime"] = {
        "not_jointly_timed": True,
        "base_source_total_seconds": dict(base.get("runtime", {})).get("total_seconds"),
        "added_source_total_seconds": dict(added.get("runtime", {})).get("total_seconds"),
    }
    formal_manifest_provenance = _artifact_record(formal_manifest_path)
    formal_manifest_provenance["source_contract_sha256"] = source_contract_sha256
    merged["provenance_root"] = {
        "seed": seed,
        "authority_index": _artifact_record(authority_index_path),
        "formal_manifest": formal_manifest_provenance,
        "qualification": qualification_provenance,
        "base_metrics": base_provenance,
        "added_metrics": added_provenance,
        "protocol_amendment": protocol_amendment,
    }
    merged["artifacts"] = {"merged_metrics": str(output_path)}
    merged["controlled_adaptation_scope"] = {
        "claim_tier": "controlled-baseline",
        "paper_exact": False,
        "objective": "external exact-EMD evaluation of an offline network-mean readout",
        "round_semantics": {
            "baheri_2025_log_gossip_sinkhorn": (
                "one outer Sinkhorn cycle with tolerance/cap-controlled inner gossip"
            ),
            "zhang_2023_a2dwb": (
                "one seeded random-permutation sweep of all node activations"
            ),
        },
        "comparability_limit": (
            "method-specific macro-rounds do not equalize computation or communication; "
            "the two controlled methods are excluded from the runtime panel"
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(merged, indent=2, sort_keys=True), encoding="utf-8")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge original Figure 3 runs with the corrected controlled added baselines."
    )
    parser.add_argument("--base-metrics", type=Path, required=True)
    parser.add_argument("--added-metrics", type=Path, required=True)
    parser.add_argument("--authority-index", type=Path, required=True)
    parser.add_argument("--formal-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    merged = merge_metrics(
        base_metrics_path=args.base_metrics,
        added_metrics_path=args.added_metrics,
        authority_index_path=args.authority_index,
        formal_manifest_path=args.formal_manifest,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "seed": int(dict(merged["resolved_config"])["seed"]),
                "method_ids": [str(item["method_id"]) for item in merged["runs"]],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
