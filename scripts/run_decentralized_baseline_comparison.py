from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.baselines import (  # noqa: E402
    baheri2025,
    dvurechenskii2018,
    kroshnin2019,
    uribe2018,
    zhang2023,
)
from decentralized_wb.baselines.common import (  # noqa: E402
    BaselineRunResult,
    communication_from_payload,
    computation_payload,
    has_converged_by_objective,
    has_converged_by_update,
    histograms_on_support,
    simplex_normalize,
    trajectory_payload,
)
from decentralized_wb.continuous import ContinuousMeasure  # noqa: E402
from decentralized_wb.distributions import DiscreteMeasure  # noqa: E402
from decentralized_wb.experiment_artifacts import (  # noqa: E402
    apply_override,
    coarse_grid_support,
    domain_bounds,
    grid_support_metadata,
    jsonable,
    line_quality_payload,
    optional_grid_shape,
    random_support,
    regular_grid_support,
)
from decentralized_wb.graph import build_graph_topology  # noqa: E402
from decentralized_wb.metrics import (  # noqa: E402
    consensus_residual as support_consensus_residual,
    estimated_consensus_barycenter_objective,
)
from decentralized_wb.mixing import build_mixing_matrix, check_mixing_matrix  # noqa: E402
from decentralized_wb.ot_solver import get_ot_solver_audit, reset_ot_solver_audit  # noqa: E402
from decentralized_wb.runner import InterpolateThenGossipRunner  # noqa: E402
from decentralized_wb.synthetic_sharp_features import SharpFeatureDataset  # noqa: E402

EXPERIMENT_NAME = "decentralized_baseline_comparison"
METRICS_FILENAME = "baseline_comparison_metrics.json"
CSV_FILENAME = "baseline_comparison.csv"
LATEX_FILENAME = "baseline_comparison_table.tex"
STAGING_ROOT = "outputs/appendix_supplement_staging"
OURS_METHOD_ID = "ours_decentralized_free_support_itg"
SCENE_DESCRIPTION = "15 truncated Gaussian measures with an exponential communication network"
KROSHNIN_REFERENCE = "Kroshnin et al. (2019) truncated-Gaussian benchmark"
KROSHNIN_PAPER_URL = "https://proceedings.mlr.press/v97/kroshnin19a.html"
STALE_FIGURE_FILENAMES = ("baseline_comparison.png", "baseline_comparison.pdf")
THREAD_ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
LEGACY_EXPECTED_GATE_KEYS = frozenset(
    {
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
    }
)
EXPECTED_GATE_KEYS = frozenset(
    (LEGACY_EXPECTED_GATE_KEYS - {"cancellation_ratio_bounded"})
    | {"softmax_reconstruction_error_bounded"}
)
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
LEGACY_CANCELLATION_RATIO_LIMIT = 1.0e8
EXPECTED_FAILED_FORMAL_SEEDS = (3431, 3457)
EXPECTED_FORMAL_SEEDS = (3407, 3419, 3431, 3443, 3457)
FROZEN_QUALIFIED_GAMMA = 1.0e-2
LEGACY_FAILED_FORMAL_MANIFEST = (
    PROJECT_ROOT / "outputs" / "figure3_added_baselines" / "formal" / "manifest.json"
)
LEGACY_FAILED_FORMAL_MANIFEST_SHA256 = (
    "52ea77dc21a1e84a7080afc3737291f73e56e0d99da1e71e688482582f4f134c"
)
LEGACY_FAILED_SOURCE_CONTRACT_SHA256 = (
    "fbf1cd08c937f66bc3a7b3fa81a9b6af087c68a1882cf002b7c17de70d983c57"
)
LEGACY_QUALIFICATION_SHA256 = (
    "49f29111167322828d17da3c58ab89c6b665297ec6463626a64004da93b51955"
)
LEGACY_SOURCE_CONTRACT_SCHEMA = "figure3_added_baselines_source_contract_v1"
LEGACY_SOURCE_CONTRACT_FILES = (
    {
        "path": "src/decentralized_wb/baselines/baheri2025.py",
        "role": "baheri2025",
        "sha256": "35a04fc713364f795072c93fbcccd5247b949c9626fc9d26f8f8098b78fcf77b",
        "size_bytes": 21348,
    },
    {
        "path": "scripts/run_decentralized_baseline_comparison.py",
        "role": "baseline_runner",
        "sha256": "eb7a6a1458abf6359d3b117c6f7e11a6fd96d97fdb9c30b59835271fc81c9833",
        "size_bytes": 61334,
    },
    {
        "path": "configs/decentralized_baseline_added_algorithms_1024.yaml",
        "role": "formal_config",
        "sha256": "cbeaa498650721129a85b3b2bf7d57823e1a4066b21ff9a620c77c8d8a8f0d55",
        "size_bytes": 2661,
    },
    {
        "path": "scripts/run_added_baseline_figure3.py",
        "role": "orchestrator",
        "sha256": "cb8a94c2406a47ed9f5c89f5e1550de5e73b9a3f80d655ad3c4f24c7bf0fbf4e",
        "size_bytes": 29307,
    },
    {
        "path": "src/decentralized_wb/baselines/zhang2023.py",
        "role": "zhang2023",
        "sha256": "54202d711cdf54d65ca356f40456a1af2ba088836b0243f454bcdc2a9a98c97a",
        "size_bytes": 33567,
    },
)
LEGACY_JOB_METRICS = {
    3407: (
        "outputs/figure3_added_baselines/formal/seed_3407/run/"
        "baseline_comparison_metrics.json",
        "f7bdf960d5276d9883629e9532d779df66c5537ffaad5717c1da29630ec1c7fe",
    ),
    3419: (
        "outputs/figure3_added_baselines/formal/seed_3419/run/"
        "baseline_comparison_metrics.json",
        "5829a0b5ed9ae8c87af2c5cc4b4b64792bcc2bb66c3fc2d3322d7ee485e19d09",
    ),
    3431: (
        "outputs/figure3_added_baselines/formal/seed_3431/run/"
        "baseline_comparison_metrics.json",
        None,
    ),
    3443: (
        "outputs/figure3_added_baselines/formal/seed_3443/run/"
        "baseline_comparison_metrics.json",
        "dbe010b5147a4e7c176ab51e70b466d1c0123e62152d1ae941c3fd1f363ae19e",
    ),
    3457: (
        "outputs/figure3_added_baselines/formal/seed_3457/run/"
        "baseline_comparison_metrics.json",
        None,
    ),
}
EXPECTED_ACTIVATION_SCHEDULE = "random_permutation_sweep"
EXPECTED_THETA_INITIALIZATION = "inverse_num_nodes"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(jsonable(payload), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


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


def _artifact_path(value: Any, *, field: str) -> Path:
    if value in (None, ""):
        raise ValueError(f"A2DWB qualification {field} is missing")
    path = Path(str(value))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise ValueError(f"A2DWB qualification {field} is missing: {path}")
    return path


def _load_bound_artifact(
    *,
    path_value: Any,
    expected_sha256: Any,
    field: str,
) -> tuple[Path, dict[str, Any]]:
    path = _artifact_path(path_value, field=field)
    actual_sha256 = _file_sha256(path)
    if expected_sha256 != actual_sha256:
        raise ValueError(f"A2DWB qualification {field} SHA256 mismatch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"A2DWB qualification {field} must contain a JSON object")
    return path, payload


def _require_training_only_stage(
    payload: dict[str, Any],
    *,
    stage: str,
    sweeps: int,
    field: str,
) -> dict[str, Any]:
    if payload.get("stage") != stage:
        raise ValueError(f"A2DWB qualification {field} must be stage {stage}")
    if bool(payload.get("holdout_eval_measures_accessed", True)):
        raise ValueError(f"A2DWB qualification {field} accessed holdout evaluation measures")
    frozen = payload.get("frozen_inputs")
    if not isinstance(frozen, dict):
        raise ValueError(f"A2DWB qualification {field} frozen_inputs is missing")
    if payload.get("frozen_inputs_sha256") != _canonical_sha256(frozen):
        raise ValueError(f"A2DWB qualification {field} frozen_inputs SHA256 mismatch")
    if frozen.get("stage") != stage or int(frozen.get("sweeps", -1)) != sweeps:
        raise ValueError(f"A2DWB qualification {field} has the wrong frozen stage horizon")
    return frozen


def _require_eligible_candidate(
    candidate: Any,
    *,
    gamma: float,
    sweeps: int,
    field: str,
    expected_gate_keys: frozenset[str],
) -> dict[str, Any]:
    if not isinstance(candidate, dict) or not bool(candidate.get("eligible", False)):
        raise ValueError(f"A2DWB qualification {field} candidate is not eligible")
    gate_results = candidate.get("gate_results")
    if (
        not isinstance(gate_results, dict)
        or set(gate_results) != expected_gate_keys
        or not all(value is True for value in gate_results.values())
    ):
        raise ValueError(
            f"A2DWB qualification {field} candidate gate schema or result mismatch"
        )
    if (
        not np.isclose(
            float(candidate.get("gamma", float("nan"))),
            float(gamma),
            rtol=0.0,
            atol=0.0,
        )
        or int(candidate.get("completed_sweeps", -1)) != sweeps
    ):
        raise ValueError(
            f"A2DWB qualification {field} candidate does not match the {sweeps}-sweep gamma"
        )
    return candidate


def _require_legacy_candidate_collection(payload: dict[str, Any], *, field: str) -> None:
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(f"A2DWB qualification {field} candidates are missing")
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError(f"A2DWB qualification {field} candidate must be an object")
        gate_results = candidate.get("gate_results")
        if (
            not isinstance(gate_results, dict)
            or set(gate_results) != LEGACY_EXPECTED_GATE_KEYS
            or not all(isinstance(value, bool) for value in gate_results.values())
            or bool(candidate.get("eligible", False)) != bool(all(gate_results.values()))
        ):
            stage = field.split()[0]
            raise ValueError(
                f"A2DWB qualification {field} must use the legacy gate schema; "
                f"{stage} candidate gate schema or result mismatch"
            )


def _numerical_audit_thresholds() -> dict[str, float]:
    if getattr(zhang2023, "NUMERICAL_AUDIT_PROTOCOL", None) != NUMERICAL_AUDIT_PROTOCOL:
        raise ValueError("A2DWB numerical audit implementation protocol mismatch")
    return {
        "max_expression_relative_error": float(
            zhang2023.MAX_EXPRESSION_RELATIVE_ERROR
        ),
        "max_softmax_input_reconstruction_error": float(
            zhang2023.MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
        ),
        "max_primal_weight_l1_reconstruction_error": float(
            zhang2023.MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
        ),
    }


def _validate_reference_precision(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("A2DWB qualification reference precision is missing")
    if (
        value.get("dtype") != "longdouble"
        or int(value.get("bits", -1)) <= 53
        or int(value.get("float64_bits", -1)) != 53
        or not 0.0
        < float(value.get("eps", float("nan")))
        < np.finfo(np.float64).eps
    ):
        raise ValueError("A2DWB qualification reference precision is invalid")
    return value


def _validate_failed_formal_manifest(
    *,
    path_value: Any,
) -> tuple[Path, dict[str, Any]]:
    path = _artifact_path(path_value, field="failed formal manifest")
    if path.resolve() != LEGACY_FAILED_FORMAL_MANIFEST.resolve():
        raise ValueError("A2DWB failed formal manifest path is not the pinned legacy artifact")
    if _file_sha256(path) != LEGACY_FAILED_FORMAL_MANIFEST_SHA256:
        raise ValueError("A2DWB failed formal manifest does not match the pinned SHA256")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("experiment") != "figure3_added_controlled_baselines"
        or payload.get("claim_tier") != "controlled-baseline"
        or payload.get("dry_run") is not False
    ):
        raise ValueError("A2DWB failed formal manifest experiment schema mismatch")
    legacy_qualification = payload.get("qualification")
    if (
        not isinstance(legacy_qualification, dict)
        or legacy_qualification.get("artifact_sha256") != LEGACY_QUALIFICATION_SHA256
        or float(legacy_qualification.get("qualified_gamma", float("nan")))
        != FROZEN_QUALIFIED_GAMMA
        or legacy_qualification.get("holdout_eval_measures_accessed") is not False
    ):
        raise ValueError("A2DWB failed formal manifest qualification binding mismatch")
    source_contract = payload.get("source_contract")
    post = (
        source_contract.get("post_run_verification")
        if isinstance(source_contract, dict)
        else None
    )
    if (
        not isinstance(source_contract, dict)
        or source_contract.get("schema") != LEGACY_SOURCE_CONTRACT_SCHEMA
        or source_contract.get("files") != list(LEGACY_SOURCE_CONTRACT_FILES)
        or source_contract.get("canonical_sha256")
        != LEGACY_FAILED_SOURCE_CONTRACT_SHA256
        or _canonical_sha256(
            {
                "schema": source_contract.get("schema"),
                "files": source_contract.get("files"),
            }
        )
        != LEGACY_FAILED_SOURCE_CONTRACT_SHA256
        or not isinstance(post, dict)
        or post.get("status") != "passed"
        or post.get("expected_canonical_sha256")
        != LEGACY_FAILED_SOURCE_CONTRACT_SHA256
        or post.get("observed_canonical_sha256")
        != LEGACY_FAILED_SOURCE_CONTRACT_SHA256
    ):
        raise ValueError("A2DWB failed formal manifest source contract mismatch")
    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        raise ValueError("A2DWB failed formal manifest jobs are missing")
    seeds = tuple(int(job.get("seed", -1)) for job in jobs if isinstance(job, dict))
    if seeds != EXPECTED_FORMAL_SEEDS:
        raise ValueError("A2DWB failed formal manifest seed order mismatch")
    failed: list[dict[str, Any]] = []
    for job in jobs:
        if not isinstance(job, dict) or int(job.get("returncode", -1)) != 0:
            raise ValueError("A2DWB failed formal manifest contains an execution failure")
        validation = job.get("validation")
        if not isinstance(validation, dict):
            raise ValueError("A2DWB failed formal manifest job validation is missing")
        seed = int(job["seed"])
        expected_metrics_path, expected_metrics_sha256 = LEGACY_JOB_METRICS[seed]
        if (
            job.get("source_contract_sha256")
            != LEGACY_FAILED_SOURCE_CONTRACT_SHA256
            or validation.get("source_contract_sha256")
            != LEGACY_FAILED_SOURCE_CONTRACT_SHA256
            or job.get("metrics_path") != expected_metrics_path
            or job.get("metrics_sha256") != expected_metrics_sha256
        ):
            raise ValueError("A2DWB failed formal manifest job provenance mismatch")
        if validation.get("status") == "failed":
            failed.append(job)
        elif validation.get("status") != "passed":
            raise ValueError("A2DWB failed formal manifest validation status mismatch")
        elif validation.get("qualification_sha256") != LEGACY_QUALIFICATION_SHA256:
            raise ValueError(
                "A2DWB failed formal manifest passed-job qualification binding mismatch"
            )
    if tuple(int(job["seed"]) for job in failed) != EXPECTED_FAILED_FORMAL_SEEDS:
        raise ValueError(
            "A2DWB failed formal manifest must fail only the two legacy ratio seeds"
        )
    expected_error = (
        "A2DWB state_audit.max_cancellation_ratio must be at most "
        f"{LEGACY_CANCELLATION_RATIO_LIMIT}"
    )
    if any(dict(job["validation"]).get("error") != expected_error for job in failed):
        raise ValueError(
            "A2DWB failed formal manifest failure reason is not exactly the legacy ratio excess"
        )
    for job in failed:
        if dict(job["validation"]) != {
            "status": "failed",
            "error": expected_error,
            "source_contract_sha256": LEGACY_FAILED_SOURCE_CONTRACT_SHA256,
        }:
            raise ValueError(
                "A2DWB failed formal manifest failed-job schema is not exact"
            )
    return path, payload


def _validate_a2dwb_training_qualification(
    *,
    config: dict[str, Any],
    baseline_config: dict[str, Any],
    required: bool,
    artifact_value: Any,
) -> dict[str, Any] | None:
    if not required:
        if artifact_value not in (None, ""):
            raise ValueError(
                "A2DWB gamma_qualification_artifact requires "
                "require_training_qualification=true"
            )
        return None
    if artifact_value in (None, ""):
        raise ValueError("A2DWB formal execution requires gamma_qualification_artifact")
    artifact_path = _artifact_path(
        artifact_value,
        field="gamma qualification artifact",
    )
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("A2DWB gamma qualification artifact must contain a JSON object")
    frozen = _require_training_only_stage(
        payload,
        stage="qualification",
        sweeps=500,
        field="artifact",
    )
    qualified_gamma = payload.get("qualified_gamma")
    configured_gamma = float(baseline_config.get("gamma", baseline_config.get("step_size", float("nan"))))
    if qualified_gamma is None or not np.isclose(
        float(qualified_gamma),
        configured_gamma,
        rtol=0.0,
        atol=0.0,
    ):
        raise ValueError("A2DWB configured gamma does not match the qualified gamma artifact")
    if not np.isclose(
        float(qualified_gamma),
        FROZEN_QUALIFIED_GAMMA,
        rtol=0.0,
        atol=0.0,
    ):
        raise ValueError("A2DWB qualification must preserve the frozen gamma=0.01")
    gamma_candidates = frozen.get("gamma_candidates")
    if not isinstance(gamma_candidates, list) or len(gamma_candidates) != 1 or not np.isclose(
        float(gamma_candidates[0]),
        float(qualified_gamma),
        rtol=0.0,
        atol=0.0,
    ):
        raise ValueError("A2DWB qualification frozen gamma candidate mismatch")
    _require_eligible_candidate(
        payload.get("selected_candidate"),
        gamma=float(qualified_gamma),
        sweeps=500,
        field="selected",
        expected_gate_keys=EXPECTED_GATE_KEYS,
    )
    if payload.get("gate_schema") != "a2dwb_training_qualification_gate_v2":
        raise ValueError("A2DWB qualification gate schema is not protocol v2")
    if (
        payload.get("post_formal_evidence_accessed") is not True
        or frozen.get("post_formal_evidence_accessed") is not True
        or payload.get("holdout_used_for_hyperparameter_selection") is not False
        or frozen.get("holdout_used_for_hyperparameter_selection") is not False
    ):
        raise ValueError("A2DWB qualification post-formal selection disclosure mismatch")
    expected_thresholds = _numerical_audit_thresholds()
    if (
        payload.get("numerical_audit_protocol") != NUMERICAL_AUDIT_PROTOCOL
        or frozen.get("numerical_audit_protocol") != NUMERICAL_AUDIT_PROTOCOL
    ):
        raise ValueError("A2DWB qualification numerical audit protocol mismatch")
    if (
        payload.get("numerical_audit_thresholds") != expected_thresholds
        or frozen.get("numerical_audit_thresholds") != expected_thresholds
    ):
        raise ValueError("A2DWB qualification numerical audit thresholds mismatch")
    reference_precision = _validate_reference_precision(
        payload.get("reference_precision")
    )
    if frozen.get("reference_precision") != reference_precision:
        raise ValueError("A2DWB qualification frozen reference precision mismatch")
    if (
        payload.get("post_formal_amendment") != POST_FORMAL_AMENDMENT
        or frozen.get("post_formal_amendment") != POST_FORMAL_AMENDMENT
    ):
        raise ValueError("A2DWB qualification post-formal amendment mismatch")
    failed_manifest_path, _ = _validate_failed_formal_manifest(
        path_value=frozen.get("failed_formal_manifest"),
    )
    failed_manifest_evidence = payload.get("failed_formal_manifest")
    if (
        not isinstance(failed_manifest_evidence, dict)
        or failed_manifest_evidence.get("artifact")
        != str(LEGACY_FAILED_FORMAL_MANIFEST.resolve())
        or Path(str(frozen.get("failed_formal_manifest", ""))).resolve()
        != LEGACY_FAILED_FORMAL_MANIFEST.resolve()
        or failed_manifest_evidence.get("artifact_sha256")
        != LEGACY_FAILED_FORMAL_MANIFEST_SHA256
        or failed_manifest_evidence.get("source_contract_sha256")
        != LEGACY_FAILED_SOURCE_CONTRACT_SHA256
        or failed_manifest_evidence.get("legacy_qualification_sha256")
        != LEGACY_QUALIFICATION_SHA256
        or frozen.get("failed_formal_manifest_sha256")
        != LEGACY_FAILED_FORMAL_MANIFEST_SHA256
        or frozen.get("failed_formal_source_contract_sha256")
        != LEGACY_FAILED_SOURCE_CONTRACT_SHA256
        or frozen.get("failed_formal_legacy_qualification_sha256")
        != LEGACY_QUALIFICATION_SHA256
        or failed_manifest_evidence.get("failed_seeds")
        != list(EXPECTED_FAILED_FORMAL_SEEDS)
        or failed_manifest_evidence.get("legacy_failure_gate")
        != "cancellation_ratio_bounded"
        or failed_manifest_evidence.get("legacy_metrics_reused_as_pass_evidence")
        is not False
    ):
        raise ValueError("A2DWB qualification failed-formal provenance mismatch")
    selected_candidate = dict(payload["selected_candidate"])
    if (
        selected_candidate.get("numerical_audit_protocol")
        != NUMERICAL_AUDIT_PROTOCOL
        or selected_candidate.get("numerical_audit_limits") != expected_thresholds
        or selected_candidate.get("reference_precision") != reference_precision
    ):
        raise ValueError("A2DWB qualification selected audit provenance mismatch")
    for field, limit in expected_thresholds.items():
        if not np.isfinite(float(selected_candidate.get(field, float("nan")))):
            raise ValueError(f"A2DWB qualification selected {field} is not finite")
        if float(selected_candidate[field]) > float(limit):
            raise ValueError(f"A2DWB qualification selected {field} exceeds its limit")
    expected_calibration_seed = int(dict(config.get("seed_sweep", {})).get("seeds", [3407])[0])
    if int(frozen.get("config_seed", -1)) != expected_calibration_seed:
        raise ValueError("A2DWB qualification config seed does not match the frozen seed sweep")
    if int(frozen.get("algorithm_rng_seed", -1)) != int(frozen["config_seed"]) + 105:
        raise ValueError("A2DWB qualification algorithm RNG seed mismatch")
    if int(frozen.get("data_seed", -1)) != int(frozen["config_seed"]):
        raise ValueError("A2DWB qualification data seed mismatch")
    if int(frozen.get("train_sample_seed", -1)) != int(frozen["config_seed"]) + 1:
        raise ValueError("A2DWB qualification training sample seed mismatch")
    if int(frozen.get("graph_seed", -1)) != int(frozen["config_seed"]) + 20:
        raise ValueError("A2DWB qualification graph seed mismatch")
    if int(frozen.get("num_nodes", -1)) != int(config["measure_setting"]["num_measures"]):
        raise ValueError("A2DWB qualification node count mismatch")
    if not np.isclose(
        float(frozen.get("beta", float("nan"))),
        float(baseline_config.get("beta", baseline_config.get("regularization", float("nan")))),
        rtol=0.0,
        atol=0.0,
    ):
        raise ValueError("A2DWB qualification beta mismatch")
    if int(frozen.get("batch_size", -1)) != int(baseline_config.get("batch_size", -1)):
        raise ValueError("A2DWB qualification batch size mismatch")
    if (
        frozen.get("activation_schedule") != EXPECTED_ACTIVATION_SCHEDULE
        or baseline_config.get("activation_schedule") != EXPECTED_ACTIVATION_SCHEDULE
    ):
        raise ValueError("A2DWB qualification activation schedule mismatch")
    if (
        frozen.get("theta_initialization") != EXPECTED_THETA_INITIALIZATION
        or baseline_config.get("theta_initialization") != EXPECTED_THETA_INITIALIZATION
    ):
        raise ValueError("A2DWB qualification theta initialization mismatch")

    ranking_path, ranking = _load_bound_artifact(
        path_value=frozen.get("parent_artifact"),
        expected_sha256=frozen.get("parent_artifact_sha256"),
        field="ranking parent artifact",
    )
    ranking_frozen = _require_training_only_stage(
        ranking,
        stage="ranking",
        sweeps=50,
        field="ranking parent artifact",
    )
    _require_legacy_candidate_collection(
        ranking,
        field="ranking parent artifact",
    )
    if not np.isclose(
        float(ranking.get("provisional_selected_gamma", float("nan"))),
        float(qualified_gamma),
        rtol=0.0,
        atol=0.0,
    ):
        raise ValueError("A2DWB qualification gamma differs from the ranking provisional winner")
    _require_eligible_candidate(
        ranking.get("selected_candidate"),
        gamma=float(qualified_gamma),
        sweeps=50,
        field="ranking selected",
        expected_gate_keys=LEGACY_EXPECTED_GATE_KEYS,
    )
    ranking_eligible_gammas = ranking.get("eligible_gammas")
    if not isinstance(ranking_eligible_gammas, list) or not any(
        np.isclose(float(item), float(qualified_gamma), rtol=0.0, atol=0.0)
        for item in ranking_eligible_gammas
    ):
        raise ValueError("A2DWB ranking provisional winner is absent from eligible gammas")
    screening_path, screening = _load_bound_artifact(
        path_value=ranking_frozen.get("parent_artifact"),
        expected_sha256=ranking_frozen.get("parent_artifact_sha256"),
        field="screening parent artifact",
    )
    _require_training_only_stage(
        screening,
        stage="screening",
        sweeps=20,
        field="screening parent artifact",
    )
    _require_legacy_candidate_collection(
        screening,
        field="screening parent artifact",
    )
    screening_gammas = screening.get("eligible_gammas")
    if not isinstance(screening_gammas, list) or not any(
        np.isclose(float(item), float(qualified_gamma), rtol=0.0, atol=0.0)
        for item in screening_gammas
    ):
        raise ValueError("A2DWB qualification gamma is absent from screening survivors")
    screening_candidates = screening.get("candidates")
    if not isinstance(screening_candidates, list):
        raise ValueError("A2DWB qualification screening candidates are missing")
    matching_screening_candidates = [
        item
        for item in screening_candidates
        if isinstance(item, dict)
        and np.isclose(
            float(item.get("gamma", float("nan"))),
            float(qualified_gamma),
            rtol=0.0,
            atol=0.0,
        )
    ]
    if len(matching_screening_candidates) != 1:
        raise ValueError("A2DWB qualification gamma must identify one screening candidate")
    _require_eligible_candidate(
        matching_screening_candidates[0],
        gamma=float(qualified_gamma),
        sweeps=20,
        field="screening",
        expected_gate_keys=LEGACY_EXPECTED_GATE_KEYS,
    )

    critical_frozen_fields = (
        "config_seed",
        "data_seed",
        "train_sample_seed",
        "graph_seed",
        "num_nodes",
        "training_measures_sha256",
        "fixed_support_sha256",
        "adjacency_sha256",
        "beta",
        "batch_size",
        "activation_schedule",
        "theta_initialization",
    )
    screening_frozen = dict(screening["frozen_inputs"])
    for field in critical_frozen_fields:
        if ranking_frozen.get(field) != frozen.get(field):
            raise ValueError(f"A2DWB ranking frozen {field} differs from qualification")
        if screening_frozen.get(field) != frozen.get(field):
            raise ValueError(f"A2DWB screening frozen {field} differs from qualification")

    resolved = _resolve_config(config)
    if str(frozen.get("graph_topology", "")) != str(resolved["graph"]["topology"]):
        raise ValueError("A2DWB qualification graph topology mismatch")
    resolved["seed"] = int(frozen["config_seed"])
    resolved["measure_setting"]["data_seed"] = int(frozen["data_seed"])
    resolved["measure_setting"]["train_sample_seed"] = int(frozen["train_sample_seed"])
    resolved["graph"]["seed"] = int(frozen["graph_seed"])
    dataset = _build_kroshnin_dataset(resolved)
    support = regular_grid_support(
        dataset.metadata["domain"],
        tuple(resolved["fixed_support"]["grid_shape"]),
    )
    adjacency = build_graph_topology(
        int(dataset.metadata["num_agents"]),
        str(resolved["graph"]["topology"]),
        grid_shape=optional_grid_shape(
            resolved["graph"].get("grid_shape"),
            name="graph.grid_shape",
        ),
        edge_prob=resolved["graph"].get("edge_prob"),
        geometric_radius=resolved["graph"].get("geometric_radius"),
        seed=int(resolved["graph"]["seed"]),
    )
    if list(frozen.get("support_shape", [])) != list(support.shape):
        raise ValueError("A2DWB qualification fixed support shape mismatch")
    if list(frozen.get("train_measure_sizes", [])) != [
        int(item.size) for item in dataset.train_measures
    ]:
        raise ValueError("A2DWB qualification training measure sizes mismatch")
    expected_hashes = {
        "training_measures_sha256": _measure_collection_sha256(dataset.train_measures),
        "fixed_support_sha256": _array_sha256(support),
        "adjacency_sha256": _array_sha256(adjacency),
    }
    for name, expected in expected_hashes.items():
        if frozen.get(name) != expected:
            raise ValueError(f"A2DWB qualification frozen {name} mismatch")
    implementation_hashes = frozen.get("implementation_sources_sha256")
    current_implementation_hash = _file_sha256(
        PROJECT_ROOT / "src" / "decentralized_wb" / "baselines" / "zhang2023.py"
    )
    if (
        not isinstance(implementation_hashes, dict)
        or implementation_hashes.get("a2dwb_implementation") != current_implementation_hash
        or implementation_hashes.get("calibration_script")
        != _file_sha256(PROJECT_ROOT / "scripts" / "calibrate_zhang2023_a2dwb.py")
    ):
        raise ValueError("A2DWB qualification implementation SHA256 mismatch")
    return {
        "artifact": str(artifact_path),
        "artifact_sha256": _file_sha256(artifact_path),
        "ranking_artifact": str(ranking_path),
        "ranking_artifact_sha256": _file_sha256(ranking_path),
        "screening_artifact": str(screening_path),
        "screening_artifact_sha256": _file_sha256(screening_path),
        "failed_formal_manifest": str(failed_manifest_path),
        "failed_formal_manifest_sha256": LEGACY_FAILED_FORMAL_MANIFEST_SHA256,
        "failed_formal_source_contract_sha256": (
            LEGACY_FAILED_SOURCE_CONTRACT_SHA256
        ),
        "failed_formal_legacy_qualification_sha256": LEGACY_QUALIFICATION_SHA256,
        "qualified_gamma": float(qualified_gamma),
        "numerical_audit_protocol": NUMERICAL_AUDIT_PROTOCOL,
        "numerical_audit_thresholds": expected_thresholds,
        "reference_precision": reference_precision,
        "post_formal_amendment": dict(POST_FORMAL_AMENDMENT),
        "calibration_config_seed": int(frozen["config_seed"]),
        "calibration_algorithm_rng_seed": int(frozen["algorithm_rng_seed"]),
        "holdout_eval_measures_accessed": False,
    }


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("config must be a YAML mapping")
    return payload


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(jsonable(payload), sort_keys=False), encoding="utf-8")


def _resolve_output_dir(value: Any) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _resolve_measure_setting(config: dict[str, Any], *, seed: int) -> dict[str, Any]:
    setting = dict(config.get("measure_setting", {}))
    setting.setdefault("mode", "kroshnin_2019_truncated_gaussians")
    setting.setdefault("source", SCENE_DESCRIPTION)
    setting.setdefault("reference", KROSHNIN_REFERENCE)
    setting.setdefault("paper_url", KROSHNIN_PAPER_URL)
    setting.setdefault("num_measures", 15)
    setting.setdefault("dimension", 2)
    setting.setdefault("domain", {"low": [0.0, 0.0], "high": [1.0, 1.0]})
    setting.setdefault("local_support_size_train", 5)
    setting.setdefault("local_support_size_eval", 7)
    setting.setdefault("data_seed", int(seed))
    setting.setdefault("train_sample_seed", int(seed) + 1)
    setting.setdefault("eval_sample_seed", int(seed) + 2)
    setting.setdefault("center_radius_fraction", 0.30)
    setting.setdefault("center_jitter_fraction", 0.04)
    setting.setdefault("std_major_fraction", 0.10)
    setting.setdefault("std_minor_fraction", 0.045)

    mode = str(setting["mode"]).lower().strip()
    if mode != "kroshnin_2019_truncated_gaussians":
        raise ValueError("measure_setting.mode must be kroshnin_2019_truncated_gaussians")
    if not str(setting["source"]).strip():
        raise ValueError("measure_setting.source must be non-empty")
    if int(setting["num_measures"]) <= 0:
        raise ValueError("measure_setting.num_measures must be positive")
    if int(setting["dimension"]) != 2:
        raise ValueError("baseline comparison local runner supports the 2D setting")

    _, _, domain = domain_bounds(setting["domain"], dimension=2)
    setting["domain"] = domain
    setting["num_measures"] = int(setting["num_measures"])
    setting["dimension"] = int(setting["dimension"])
    setting["local_support_size_train"] = int(setting["local_support_size_train"])
    setting["local_support_size_eval"] = int(setting["local_support_size_eval"])
    if setting["local_support_size_train"] <= 0 or setting["local_support_size_eval"] <= 0:
        raise ValueError("measure_setting local support sizes must be positive")
    setting["data_seed"] = int(setting["data_seed"])
    setting["train_sample_seed"] = int(setting["train_sample_seed"])
    setting["eval_sample_seed"] = int(setting["eval_sample_seed"])
    setting["center_radius_fraction"] = float(setting["center_radius_fraction"])
    setting["center_jitter_fraction"] = float(setting["center_jitter_fraction"])
    setting["std_major_fraction"] = float(setting["std_major_fraction"])
    setting["std_minor_fraction"] = float(setting["std_minor_fraction"])
    return setting


def _resolve_config(raw_config: dict[str, Any]) -> dict[str, Any]:
    config = dict(raw_config)
    seed = int(config.get("seed", 3407))
    config["seed"] = seed
    config.setdefault("output_dir", f"{STAGING_ROOT}/baseline_comparison")
    config["measure_setting"] = _resolve_measure_setting(config, seed=seed)

    fixed_support = dict(config.get("fixed_support", {}))
    fixed_support.setdefault("grid_shape", [4, 4])
    fixed_support["grid_shape"] = list(optional_grid_shape(fixed_support["grid_shape"], name="fixed_support.grid_shape") or (4, 4))
    config["fixed_support"] = fixed_support

    graph = dict(config.get("graph", {}))
    graph.setdefault("topology", "exponential")
    graph.setdefault("grid_shape", None)
    graph.setdefault("edge_prob", None)
    graph.setdefault("geometric_radius", None)
    graph.setdefault("seed", seed + 20)
    graph.setdefault("mixing_method", "metropolis")
    config["graph"] = graph

    budget = dict(config.get("budget", {}))
    budget.setdefault("rounds", 10)
    budget.setdefault("gossip_steps", 1)
    convergence = dict(budget.get("convergence", {}))
    convergence.setdefault("enabled", False)
    convergence.setdefault("metric", "successive_update_residual")
    convergence.setdefault("tolerance", 1e-6)
    convergence.setdefault("patience", 2)
    convergence.setdefault("min_rounds", 1)
    if int(budget["rounds"]) < 0:
        raise ValueError("budget.rounds must be nonnegative")
    if int(budget["gossip_steps"]) < 0:
        raise ValueError("budget.gossip_steps must be nonnegative")
    if int(convergence["patience"]) <= 0:
        raise ValueError("budget.convergence.patience must be positive")
    if int(convergence["min_rounds"]) < 0:
        raise ValueError("budget.convergence.min_rounds must be nonnegative")
    convergence_metric = str(convergence["metric"]).lower().strip()
    if convergence_metric not in {"successive_update_residual", "objective_change"}:
        raise ValueError("budget.convergence.metric must be successive_update_residual or objective_change")
    budget["rounds"] = int(budget["rounds"])
    budget["gossip_steps"] = int(budget["gossip_steps"])
    budget["convergence"] = {
        "enabled": bool(convergence["enabled"]),
        "metric": convergence_metric,
        "tolerance": float(convergence["tolerance"]),
        "patience": int(convergence["patience"]),
        "min_rounds": int(convergence["min_rounds"]),
    }
    config["budget"] = budget

    baselines = dict(config.get("baselines", {}))
    baselines.setdefault(
        OURS_METHOD_ID,
        {
            "enabled": True,
            "num_atoms": 4,
            "eta": 0.8,
            "solver": "emd",
            "algorithm_variant": "interpolate_then_gossip",
            "initialization": {"method": "coarse_grid", "jitter": 0.0},
        },
    )
    baselines.setdefault("uribe_2018_distributed_agd", {"enabled": True, "step_size": 0.08, "smoothing": 0.2})
    baselines.setdefault(
        "dvurechenskii_2018_apdsgd",
        {"enabled": True, "gamma": 0.2, "batch_size": 16, "node_batch_size": 8},
    )
    baselines.setdefault("kroshnin_2019_accelerated_dual", {"enabled": True, "step_size": 0.08, "regularization": 0.2})
    baselines.setdefault(
        "baheri_2025_log_gossip_sinkhorn",
        {"enabled": True, "epsilon": 0.08, "event_threshold": 0.0, "quantization_bits": None},
    )
    baselines.setdefault(
        zhang2023.METHOD_ID,
        {
            "enabled": False,
            "regularization": 0.1,
            "step_size": 0.01,
            "batch_size": 32,
            "activation_schedule": "random_permutation_sweep",
            "theta_initialization": "inverse_num_nodes",
        },
    )
    config["baselines"] = baselines

    evaluation = dict(config.get("evaluation", {}))
    evaluation.setdefault("objective_solver", "emd")
    evaluation.setdefault("sinkhorn_reg", 0.05)
    if str(evaluation["objective_solver"]).lower().strip() not in {"emd", "sinkhorn"}:
        raise ValueError("evaluation.objective_solver must be emd or sinkhorn")
    evaluation["objective_solver"] = str(evaluation["objective_solver"]).lower().strip()
    evaluation["sinkhorn_reg"] = float(evaluation["sinkhorn_reg"])
    config["evaluation"] = evaluation

    execution = dict(config.get("execution", {}))
    execution.setdefault("num_workers", 1)
    execution.setdefault("ot_num_threads", 1)
    execution.setdefault("method_schedule", "sequential")
    execution.setdefault("ordered_agent_reduction", True)
    execution.setdefault("compute_gossip_equivalence", True)
    execution["num_workers"] = int(execution["num_workers"])
    execution["ot_num_threads"] = int(execution["ot_num_threads"])
    execution["method_schedule"] = str(execution["method_schedule"]).lower().strip()
    execution["ordered_agent_reduction"] = bool(execution["ordered_agent_reduction"])
    execution["compute_gossip_equivalence"] = bool(execution["compute_gossip_equivalence"])
    if execution["num_workers"] <= 0:
        raise ValueError("execution.num_workers must be positive")
    if execution["ot_num_threads"] <= 0:
        raise ValueError("execution.ot_num_threads must be positive")
    if execution["method_schedule"] != "sequential":
        raise ValueError("execution.method_schedule must be sequential for comparable method timing")
    if not execution["ordered_agent_reduction"]:
        raise ValueError("execution.ordered_agent_reduction must be true")
    config["execution"] = execution
    return config


def _kroshnin_gaussian_parameters(setting: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    low, high, _ = domain_bounds(setting["domain"], dimension=2)
    span = high - low
    center = 0.5 * (low + high)
    radius = float(setting["center_radius_fraction"]) * float(np.min(span))
    jitter_scale = float(setting["center_jitter_fraction"]) * span
    major_std = float(setting["std_major_fraction"]) * float(np.min(span))
    minor_std = float(setting["std_minor_fraction"]) * float(np.min(span))
    rng = np.random.default_rng(int(setting["data_seed"]))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    params: list[tuple[np.ndarray, np.ndarray]] = []
    for index in range(int(setting["num_measures"])):
        theta = phase + 2.0 * np.pi * float(index) / float(setting["num_measures"])
        direction = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
        mean = center + radius * direction + rng.normal(0.0, jitter_scale, size=2)
        margin = 2.0 * major_std
        mean = np.clip(mean, low + margin, high - margin)
        angle = float(rng.uniform(0.0, np.pi))
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
            dtype=np.float64,
        )
        stretch = float(rng.uniform(0.85, 1.25))
        covariance = rotation @ np.diag([(major_std * stretch) ** 2, (minor_std / stretch) ** 2]) @ rotation.T
        params.append((mean, covariance))
    return params


def _sample_truncated_gaussian_measure(
    *,
    rng: np.random.Generator,
    mean: np.ndarray,
    covariance: np.ndarray,
    domain: dict[str, Any],
    support_size: int,
) -> DiscreteMeasure:
    low, high, _ = domain_bounds(domain, dimension=2)
    accepted: list[np.ndarray] = []
    required = int(support_size)
    batch_size = max(256, 8 * required)
    for _ in range(100):
        draws = rng.multivariate_normal(mean, covariance, size=batch_size)
        inside = np.all((draws >= low[None, :]) & (draws <= high[None, :]), axis=1)
        if np.any(inside):
            accepted.append(draws[inside])
        if sum(chunk.shape[0] for chunk in accepted) >= required:
            break
    if not accepted:
        support = rng.uniform(low, high, size=(required, 2))
    else:
        support = np.concatenate(accepted, axis=0)[:required]
        if support.shape[0] < required:
            extra = rng.multivariate_normal(mean, covariance, size=required - support.shape[0])
            support = np.vstack([support, np.clip(extra, low[None, :], high[None, :])])
    weights = np.full(required, 1.0 / float(required), dtype=np.float64)
    return DiscreteMeasure(support=support.astype(np.float64, copy=False), weights=weights)


def _build_kroshnin_dataset(config: dict[str, Any]) -> SharpFeatureDataset:
    setting = config["measure_setting"]
    params = _kroshnin_gaussian_parameters(setting)
    train_rng = np.random.default_rng(int(setting["train_sample_seed"]))
    eval_rng = np.random.default_rng(int(setting["eval_sample_seed"]))
    train_measures = [
        _sample_truncated_gaussian_measure(
            rng=train_rng,
            mean=mean,
            covariance=covariance,
            domain=setting["domain"],
            support_size=int(setting["local_support_size_train"]),
        )
        for mean, covariance in params
    ]
    eval_measures = [
        _sample_truncated_gaussian_measure(
            rng=eval_rng,
            mean=mean,
            covariance=covariance,
            domain=setting["domain"],
            support_size=int(setting["local_support_size_eval"]),
        )
        for mean, covariance in params
    ]
    metadata = {
        "experiment_name": EXPERIMENT_NAME,
        "kind": "baseline_comparison",
        "mode": str(setting["mode"]),
        "dimension": int(setting["dimension"]),
        "num_agents": int(setting["num_measures"]),
        "domain": setting["domain"],
        "data_seed": int(setting["data_seed"]),
        "train_sample_seed": int(setting["train_sample_seed"]),
        "eval_sample_seed": int(setting["eval_sample_seed"]),
        "local_support_size_train": int(setting["local_support_size_train"]),
        "local_support_size_eval": int(setting["local_support_size_eval"]),
        "parameters": {
            "source": str(setting["source"]),
            "reference": str(setting["reference"]),
            "paper_url": str(setting["paper_url"]),
            "construction": (
                "clean-room empirical samples from "
                f"{int(setting['num_measures'])} two-dimensional truncated Gaussian measures"
            ),
            "center_radius_fraction": float(setting["center_radius_fraction"]),
            "center_jitter_fraction": float(setting["center_jitter_fraction"]),
            "std_major_fraction": float(setting["std_major_fraction"]),
            "std_minor_fraction": float(setting["std_minor_fraction"]),
        },
        "provenance": {
            "paper_setting": "15 discrete and truncated Gaussian distributions",
            "scale_variant_num_measures": int(setting["num_measures"]),
            "copied_external_code": False,
            "reference": KROSHNIN_REFERENCE,
        },
    }
    return SharpFeatureDataset(train_measures=train_measures, eval_measures=eval_measures, metadata=metadata)


def _initial_itg_support(
    fixed_support: np.ndarray,
    *,
    num_atoms: int,
    initialization: dict[str, Any],
    seed: int,
) -> np.ndarray:
    support = np.asarray(fixed_support, dtype=np.float64)
    domain = {
        "low": np.min(support, axis=0).astype(float).tolist(),
        "high": np.max(support, axis=0).astype(float).tolist(),
    }
    init = dict(initialization)
    init.setdefault("method", "coarse_grid")
    init.setdefault("seed", int(seed))
    init.setdefault("jitter", 0.0)
    method = str(init["method"]).lower().strip()
    if method in {"fixed_support_grid", "shared_fixed_support"}:
        if int(num_atoms) != int(support.shape[0]):
            raise ValueError(
                "fixed_support_grid initialization requires num_atoms to match the fixed support size"
            )
        initial = np.array(support, dtype=np.float64, copy=True)
    elif method == "coarse_grid":
        initial = coarse_grid_support(int(num_atoms), domain)
    elif method == "random":
        initial = random_support(int(num_atoms), domain, seed=int(init["seed"]))
    else:
        raise ValueError(
            "ours_decentralized_free_support_itg.initialization.method must be "
            "fixed_support_grid, coarse_grid, or random"
        )
    jitter = float(init.get("jitter", 0.0))
    if jitter > 0.0:
        low, high, _ = domain_bounds(domain, dimension=2)
        rng = np.random.default_rng(int(init["seed"]))
        initial = np.clip(initial + rng.normal(0.0, jitter, size=initial.shape), low[None, :], high[None, :])
    return initial


def _run_ours_itg(
    *,
    measures: list[DiscreteMeasure],
    fixed_support: np.ndarray,
    mixing_matrix: np.ndarray,
    rounds: int,
    gossip_steps: int = 1,
    num_atoms: int = 4,
    eta: float = 0.8,
    solver: str = "emd",
    algorithm_variant: str = "interpolate_then_gossip",
    initialization: dict[str, Any] | None = None,
    evaluation_measures: list[DiscreteMeasure] | None = None,
    evaluation_solver: str = "emd",
    sinkhorn_reg: float = 0.05,
    seed: int = 0,
    convergence_tolerance: float | None = None,
    convergence_metric: str = "successive_update_residual",
    convergence_patience: int = 1,
    min_rounds: int = 1,
    num_workers: int = 1,
    compute_gossip_equivalence: bool = True,
    **_unused: Any,
) -> BaselineRunResult:
    reset_ot_solver_audit()
    start = time.perf_counter()
    initial_support = _initial_itg_support(
        fixed_support,
        num_atoms=int(num_atoms),
        initialization={} if initialization is None else initialization,
        seed=int(seed),
    )
    runner_measures: list[DiscreteMeasure | ContinuousMeasure] = list(measures)
    allow_emd_fallback = str(solver).lower().strip() != "sinkhorn"
    runner = InterpolateThenGossipRunner(
        measures=runner_measures,
        initial_support=initial_support,
        mixing_matrix=mixing_matrix,
        gossip_steps=int(gossip_steps),
        rounds=int(rounds),
        eta=float(eta),
        solver=str(solver),
        sinkhorn_reg=float(sinkhorn_reg),
        algorithm_variant=str(algorithm_variant),
        num_workers=int(num_workers),
        compute_gossip_equivalence=bool(compute_gossip_equivalence),
        allow_emd_fallback=allow_emd_fallback,
    )
    objective_measures = measures if evaluation_measures is None else evaluation_measures
    weights = simplex_normalize(runner.state.weights)
    round_numbers: list[int] = []
    objective_values: list[float] = []
    consensus_values: list[float] = []
    update_values: list[float] = []
    cumulative_runtime_seconds: list[float] = []
    metric = str(convergence_metric).lower().strip()
    converged_by_policy = False
    stopping_reason = "max_rounds"
    for _ in range(int(rounds)):
        item = runner.step()
        support = np.asarray(item.next_supports, dtype=np.float64).mean(axis=0)
        round_numbers.append(int(item.round_idx) + 1)
        objective_values.append(
            estimated_consensus_barycenter_objective(
                support,
                weights,
                objective_measures,
                solver=evaluation_solver,
                sinkhorn_reg=float(sinkhorn_reg),
                num_workers=int(num_workers),
                audit_scope="exact_emd_evaluation",
            )
        )
        consensus_values.append(float(item.metrics["consensus_residual"]))
        update_values.append(float(item.metrics["successive_update_residual"]))
        if metric == "objective_change":
            converged = has_converged_by_objective(
                objective_values,
                tolerance=convergence_tolerance,
                patience=int(convergence_patience),
                min_rounds=int(min_rounds),
            )
        else:
            converged = has_converged_by_update(
                update_values,
                tolerance=convergence_tolerance,
                patience=int(convergence_patience),
                min_rounds=int(min_rounds),
            )
        cumulative_runtime_seconds.append(float(time.perf_counter() - start))
        if converged:
            converged_by_policy = True
            stopping_reason = f"{metric}_tolerance"
            break
    weights = simplex_normalize(runner.state.weights)
    consensus_support = np.asarray(runner.state.supports, dtype=np.float64).mean(axis=0)
    completed_rounds = len(round_numbers)

    trajectory = trajectory_payload(
        rounds=round_numbers,
        objective_values=objective_values,
        consensus_values=consensus_values,
        update_values=update_values,
        objective_source="free_support_wb_objective",
    )
    trajectory["cumulative_runtime_seconds"] = cumulative_runtime_seconds

    return BaselineRunResult(
        method_id=OURS_METHOD_ID,
        paper="This work, decentralized free-support Interpolate-then-Gossip",
        support=consensus_support,
        weights=weights,
        trajectory=trajectory,
        communication=communication_from_payload(
            mixing_matrix,
            rounds=completed_rounds,
            gossip_steps=int(gossip_steps),
            payload_dim=int(initial_support.size),
        ),
        computation=computation_payload(
            measures=measures,
            support_size=int(initial_support.shape[0]),
            rounds=completed_rounds,
            objective_eval_count=len(objective_values),
        ),
        runtime={"total_seconds": float(time.perf_counter() - start)},
        extra={
            "algorithm_family": "decentralized_free_support_interpolate_then_gossip",
            "algorithm_variant": str(algorithm_variant),
            "eta": float(eta),
            "solver": str(solver),
            "allow_emd_fallback": allow_emd_fallback,
            "initial_support_count": int(initial_support.shape[0]),
            "final_support_consensus_residual": support_consensus_residual(runner.state.supports),
            "requested_rounds": int(rounds),
            "completed_rounds": int(completed_rounds),
            "converged": bool(converged_by_policy),
            "stopping_reason": stopping_reason,
            "convergence_metric": str(convergence_metric),
            "convergence_tolerance": None if convergence_tolerance is None else float(convergence_tolerance),
            "convergence_patience": int(convergence_patience),
            "min_rounds": int(min_rounds),
            "ot_solver_audit": get_ot_solver_audit(),
        },
    )


def _baseline_specs() -> list[tuple[str, Callable[..., BaselineRunResult]]]:
    return [
        (OURS_METHOD_ID, _run_ours_itg),
        (uribe2018.METHOD_ID, uribe2018.run),
        (dvurechenskii2018.METHOD_ID, dvurechenskii2018.run),
        (kroshnin2019.METHOD_ID, kroshnin2019.run),
        (baheri2025.METHOD_ID, baheri2025.run),
        (zhang2023.METHOD_ID, zhang2023.run),
    ]


def _run_payload(
    result: BaselineRunResult,
    *,
    dataset: Any,
    config: dict[str, Any],
) -> dict[str, Any]:
    num_workers = int(config["execution"]["num_workers"])
    final_wb_objective = estimated_consensus_barycenter_objective(
        result.support,
        result.weights,
        dataset.eval_measures,
        solver="emd",
        sinkhorn_reg=float(config["evaluation"]["sinkhorn_reg"]),
        num_workers=num_workers,
        audit_scope="exact_emd_evaluation",
    )
    eval_objective = estimated_consensus_barycenter_objective(
        result.support,
        result.weights,
        dataset.eval_measures,
        solver=str(config["evaluation"]["objective_solver"]),
        sinkhorn_reg=float(config["evaluation"]["sinkhorn_reg"]),
        num_workers=num_workers,
        audit_scope="exact_emd_evaluation",
    )
    trajectory = dict(result.trajectory)
    objective_source = str(trajectory.get("objective_source", ""))
    if objective_source in {"fixed_support_eval_emd", "free_support_eval_emd"}:
        trajectory["objective_source"] = objective_source.replace("eval_emd", "wb_objective")
    return {
        "method_id": result.method_id,
        "paper": result.paper,
        "support_count": int(result.support.shape[0]),
        "payload_dim": int(result.communication.get("payload_dim", int(result.support.shape[0]))),
        "weights_simplex_error": float(abs(float(np.sum(result.weights)) - 1.0)),
        "final_wb_objective": float(final_wb_objective),
        "objective": {
            "source": str(config["evaluation"]["objective_solver"]),
            "eval_wb_objective": float(final_wb_objective),
            "eval_objective": float(eval_objective),
        },
        "trajectory": trajectory,
        "communication": result.communication,
        "computation": result.computation,
        "runtime": result.runtime,
        "extra": result.extra,
        "quality": line_quality_payload(support=result.support, weights=result.weights, dataset=dataset),
    }


def _write_csv(path: Path, runs: list[dict[str, Any]]) -> None:
    fields = [
        "method_id",
        "paper",
        "final_wb_objective",
        "final_consensus_residual",
        "communication_scalars",
        "communication_bytes",
        "runtime_seconds",
        "support_count",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in runs:
            consensus = item["trajectory"]["consensus_residual"]
            writer.writerow(
                {
                    "method_id": item["method_id"],
                    "paper": item["paper"],
                    "final_wb_objective": item["final_wb_objective"],
                    "final_consensus_residual": consensus[-1] if consensus else 0.0,
                    "communication_scalars": int(item["communication"]["communication_scalars"]),
                    "communication_bytes": int(item["communication"]["communication_bytes"]),
                    "runtime_seconds": float(item["runtime"]["total_seconds"]),
                    "support_count": int(item["support_count"]),
                }
            )


def _latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def _method_label(method_id: str) -> str:
    labels = {
        OURS_METHOD_ID: "Ours (ITG)",
        uribe2018.METHOD_ID: "Uribe 2018",
        dvurechenskii2018.METHOD_ID: "Dvurechenskii 2018",
        kroshnin2019.METHOD_ID: "Kroshnin 2019",
        baheri2025.METHOD_ID: "Baheri 2025",
        zhang2023.METHOD_ID: "A2DWB 2023",
    }
    return labels.get(str(method_id), str(method_id))


def _method_latex_label(method_id: str) -> str:
    labels = {
        OURS_METHOD_ID: r"\cref{alg:interpolation_then_gossip}",
        uribe2018.METHOD_ID: r"\cite{8619160}",
        dvurechenskii2018.METHOD_ID: r"\cite{NEURIPS2018_161882dd}",
        kroshnin2019.METHOD_ID: r"\cite{pmlr-v97-kroshnin19a}",
        baheri2025.METHOD_ID: r"\cite{baheri2025geometry}",
        zhang2023.METHOD_ID: r"\cite{zhang2023asynchronous}",
    }
    return labels.get(str(method_id), _latex_escape(str(method_id)))


def _format_float(value: float) -> str:
    numeric = float(value)
    if numeric == 0.0:
        return "0"
    if abs(numeric) < 1e-3 or abs(numeric) >= 1e4:
        return f"{numeric:.3e}"
    return f"{numeric:.4f}"


def _format_compact_number(value: float) -> str:
    numeric = float(value)
    sign = "-" if numeric < 0.0 else ""
    magnitude = abs(numeric)
    if magnitude >= 1e9:
        return f"{sign}{magnitude / 1e9:.3g}G"
    if magnitude >= 1e6:
        return f"{sign}{magnitude / 1e6:.3g}M"
    if magnitude >= 1e3:
        return f"{sign}{magnitude / 1e3:.3g}K"
    if magnitude == int(magnitude):
        return f"{sign}{int(magnitude)}"
    return f"{numeric:.3g}"


def _format_seconds(value: float) -> str:
    seconds = float(value)
    if seconds < 1e-3:
        return f"{seconds * 1e6:.3g} $\\mu$s"
    if seconds < 1.0:
        return f"{seconds * 1e3:.3g} ms"
    if seconds < 60.0:
        return f"{seconds:.3g} s"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.3g} min"
    return f"{seconds / 3600.0:.3g} h"


def _format_percent(value: float) -> str:
    numeric = float(value)
    if abs(numeric) < 0.01:
        return f"{numeric:.2e}\\%"
    if abs(numeric) < 10.0:
        return f"{numeric:.2f}\\%"
    return f"{numeric:.1f}\\%"


def _computation_cost(item: dict[str, Any]) -> int:
    computation = item["computation"]
    return int(computation["training_cost_entries"]) + int(computation["objective_cost_entries"])


def _max_positive(values: list[float]) -> float:
    finite = [float(item) for item in values if np.isfinite(float(item))]
    return max(finite) if finite else 0.0


def _worst_index(values: list[float]) -> int:
    if not values:
        return -1
    return int(max(range(len(values)), key=lambda index: float(values[index])))


def _cost_percent(value: float, worst: float) -> float:
    if float(worst) <= 0.0:
        return 0.0
    return 100.0 * float(value) / float(worst)


def _objective_improvement_percent(value: float, worst: float) -> float:
    if float(worst) <= 0.0:
        return 0.0
    return max(0.0, 100.0 * (float(worst) - float(value)) / float(worst))


def _cost_cell(value_text: str, value: float, worst: float, unit: str, *, reference: bool) -> str:
    if reference:
        return f"\\costcell{{{value_text}}}{{100}}{{reference}}"
    percent = _cost_percent(value, worst)
    return f"\\costcell{{{value_text}}}{{{percent:.4g}}}{{{_format_percent(percent)} {unit}}}"


def _objective_cell(value_text: str, value: float, worst: float, *, reference: bool) -> str:
    if reference:
        return f"\\objrefcell{{{value_text}}}"
    improvement = _objective_improvement_percent(value, worst)
    return f"\\objcell{{{value_text}}}{{{improvement:.4g}}}{{{_format_percent(improvement)} lower}}"


def _write_latex_table(path: Path, runs: list[dict[str, Any]], setting: dict[str, Any]) -> None:
    rounds_values = [float(item["computation"]["rounds"]) for item in runs]
    compute_values = [float(_computation_cost(item)) for item in runs]
    communication_values = [float(item["communication"]["communication_scalars"]) for item in runs]
    time_values = [float(item["runtime"]["total_seconds"]) for item in runs]
    objective_values = [float(item["final_wb_objective"]) for item in runs]
    worst_indices = {
        "rounds": _worst_index(rounds_values),
        "compute": _worst_index(compute_values),
        "communication": _worst_index(communication_values),
        "time": _worst_index(time_values),
        "objective": _worst_index(objective_values),
    }
    worst_values = {
        "rounds": _max_positive(rounds_values),
        "compute": _max_positive(compute_values),
        "communication": _max_positive(communication_values),
        "time": _max_positive(time_values),
        "objective": _max_positive(objective_values),
    }
    lines = [
        "% Generated by scripts/run_decentralized_baseline_comparison.py",
        "% Requires \\usepackage{booktabs,adjustbox,makecell,tikz,cleveref}.",
        "\\providecommand{\\costbar}[1]{%",
        "\\begin{tikzpicture}[baseline=-0.55ex]",
        "    \\pgfmathsetmacro{\\barwidth}{min(max(#1,0),100)*0.0125}",
        "    \\pgfmathsetmacro{\\visiblewidth}{ifthenelse(#1>0, max(\\barwidth,0.045), 0)}",
        "    \\fill[gray!18] (0,0) rectangle (1.25,0.12);",
        "    \\fill[black!65] (0,0) rectangle ({\\visiblewidth},0.12);",
        "\\end{tikzpicture}%",
        "}",
        "\\providecommand{\\costcell}[3]{%",
        "\\makecell[c]{#1\\\\[-0.08em]\\costbar{#2}\\\\[-0.22em]{\\scriptsize #3}}%",
        "}",
        "\\providecommand{\\objbar}[1]{%",
        "\\costbar{#1}%",
        "}",
        "\\providecommand{\\objcell}[3]{%",
        "\\makecell[c]{#1\\\\[-0.08em]\\objbar{#2}\\\\[-0.22em]{\\scriptsize #3}}%",
        "}",
        "\\providecommand{\\objrefcell}[1]{%",
        "\\makecell[c]{#1\\\\[-0.15em]{\\scriptsize reference}}%",
        "}",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4.2pt}",
        "\\renewcommand{\\arraystretch}{1.24}",
        "",
        (
            f"\\caption{{\\textbf{{Baseline comparison for {int(setting['num_measures'])} truncated Gaussian measures on $[0,1]^2$ "
            "over an exponential communication network.} Lower values are better. "
            "Rounds report completed training rounds; each bar is normalized within its column, "
            "and the worst method is marked as the reference."
            "}"
        ),
        "\\label{tab:decentralized-baseline-comparison}",
        "\\vspace{-0.5em}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\startrowcolors",
        "\\begin{tabular}{@{}l c c c c c c@{}}",
        "\\toprule",
        "\\textbf{Method} &",
        "\\textbf{Support size} &",
        "\\textbf{Rounds $\\downarrow$} &",
        "\\textbf{Compute $\\downarrow$} &",
        "\\textbf{Comm. $\\downarrow$} &",
        "\\textbf{Wall-clock Time $\\downarrow$} &",
        "\\textbf{WB Obj. $\\downarrow$} \\\\",
        "\\midrule",
    ]
    for index, item in enumerate(runs):
        rounds = float(item["computation"]["rounds"])
        compute = float(_computation_cost(item))
        communication = float(item["communication"]["communication_scalars"])
        runtime = float(item["runtime"]["total_seconds"])
        objective = float(item["final_wb_objective"])
        lines.append(
            " & ".join(
                [
                    _method_latex_label(str(item["method_id"])),
                    str(int(item["support_count"])),
                    _cost_cell(
                        str(int(rounds)),
                        rounds,
                        worst_values["rounds"],
                        "rounds",
                        reference=index == worst_indices["rounds"],
                    ),
                    _cost_cell(
                        _format_compact_number(compute),
                        compute,
                        worst_values["compute"],
                        "compute",
                        reference=index == worst_indices["compute"],
                    ),
                    _cost_cell(
                        _format_compact_number(communication),
                        communication,
                        worst_values["communication"],
                        "comm.",
                        reference=index == worst_indices["communication"],
                    ),
                    _cost_cell(
                        _format_seconds(runtime),
                        runtime,
                        worst_values["time"],
                        "time",
                        reference=index == worst_indices["time"],
                    ),
                    _objective_cell(
                        _format_float(objective),
                        objective,
                        worst_values["objective"],
                        reference=index == worst_indices["objective"],
                    ),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\stoprowcolors",
            "\\end{adjustbox}",
            "\\vspace{-1em}",
            "\\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _remove_stale_figures(output_dir: Path) -> None:
    for filename in STALE_FIGURE_FILENAMES:
        path = output_dir / filename
        if path.exists():
            path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run decentralized Wasserstein barycenter baseline comparison.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "decentralized_baseline_comparison_quick.yaml")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--override", action="append", default=[], help="Override config value with dotted key=value.")
    args = parser.parse_args()

    total_start = time.perf_counter()
    raw_config = _load_config(args.config)
    for override in args.override:
        apply_override(raw_config, override)
    if args.output_dir is not None:
        raw_config["output_dir"] = str(args.output_dir)
    config = _resolve_config(raw_config)
    output_dir = _resolve_output_dir(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    _remove_stale_figures(output_dir)
    resolved_config_path = output_dir / "resolved_config.yaml"
    _write_yaml(resolved_config_path, config)

    dataset = _build_kroshnin_dataset(config)
    domain = dataset.metadata["domain"]
    support = regular_grid_support(domain, tuple(config["fixed_support"]["grid_shape"]))
    adjacency = build_graph_topology(
        int(dataset.metadata["num_agents"]),
        str(config["graph"]["topology"]),
        grid_shape=optional_grid_shape(config["graph"].get("grid_shape"), name="graph.grid_shape"),
        edge_prob=config["graph"].get("edge_prob"),
        geometric_radius=config["graph"].get("geometric_radius"),
        seed=int(config["graph"]["seed"]),
    )
    mixing = build_mixing_matrix(adjacency, method=str(config["graph"]["mixing_method"]))

    run_payloads: list[dict[str, Any]] = []
    convergence_cfg = dict(config["budget"]["convergence"])
    for index, (method_id, runner) in enumerate(_baseline_specs()):
        baseline_cfg = dict(config["baselines"].get(method_id, {}))
        if not bool(baseline_cfg.pop("enabled", True)):
            continue
        qualification_evidence: dict[str, Any] | None = None
        if method_id == zhang2023.METHOD_ID:
            qualification_required = bool(
                baseline_cfg.pop("require_training_qualification", False)
            )
            qualification_artifact = baseline_cfg.pop("gamma_qualification_artifact", None)
            qualification_evidence = _validate_a2dwb_training_qualification(
                config=config,
                baseline_config=baseline_cfg,
                required=qualification_required,
                artifact_value=qualification_artifact,
            )
        if bool(convergence_cfg["enabled"]):
            baseline_cfg.setdefault("convergence_tolerance", float(convergence_cfg["tolerance"]))
            baseline_cfg.setdefault("convergence_metric", str(convergence_cfg["metric"]))
            baseline_cfg.setdefault("convergence_patience", int(convergence_cfg["patience"]))
            baseline_cfg.setdefault("min_rounds", int(convergence_cfg["min_rounds"]))
        rounds = int(baseline_cfg.pop("rounds", config["budget"]["rounds"]))
        gossip_steps = int(baseline_cfg.pop("gossip_steps", config["budget"]["gossip_steps"]))
        result = runner(
            measures=dataset.train_measures,
            fixed_support=support,
            mixing_matrix=mixing,
            adjacency_matrix=adjacency,
            rounds=rounds,
            gossip_steps=gossip_steps,
            evaluation_measures=dataset.eval_measures,
            evaluation_solver=str(config["evaluation"]["objective_solver"]),
            sinkhorn_reg=float(config["evaluation"]["sinkhorn_reg"]),
            seed=int(config["seed"]) + 100 + index,
            num_workers=int(config["execution"]["num_workers"]),
            compute_gossip_equivalence=bool(config["execution"]["compute_gossip_equivalence"]),
            **baseline_cfg,
        )
        if qualification_evidence is not None:
            result.extra["training_only_gamma_qualification"] = qualification_evidence
        run_payloads.append(_run_payload(result, dataset=dataset, config=config))

    histograms = histograms_on_support(support, dataset.train_measures)
    centralized_weights = simplex_normalize(histograms.mean(axis=0))
    uniform_initial_weights = simplex_normalize(np.ones(support.shape[0], dtype=np.float64))
    common_initial_wb_objective = float(
        estimated_consensus_barycenter_objective(
            support,
            uniform_initial_weights,
            dataset.eval_measures,
            solver="emd",
            sinkhorn_reg=float(config["evaluation"]["sinkhorn_reg"]),
            num_workers=int(config["execution"]["num_workers"]),
            audit_scope="exact_emd_evaluation",
        )
    )
    centralized_wb_objective = float(
        estimated_consensus_barycenter_objective(
            support,
            centralized_weights,
            dataset.eval_measures,
            solver="emd",
            num_workers=int(config["execution"]["num_workers"]),
            audit_scope="exact_emd_evaluation",
        )
    )
    common_initialization = {
        "method": "shared_fixed_support_uniform_initialization",
        "support_count": int(support.shape[0]),
        "grid_shape": list(config["fixed_support"]["grid_shape"]),
        "initial_wb_objective": common_initial_wb_objective,
        "objective_solver": "emd",
        "note": "Round-zero reference when decentralized methods use the same fixed-support grid and uniform weights.",
    }
    centralized_reference = {
        "method": "fixed_support_histogram_mean_reference",
        "support_count": int(support.shape[0]),
        "final_wb_objective": centralized_wb_objective,
    }
    if run_payloads:
        best = min(float(item["final_wb_objective"]) for item in run_payloads)
        for item in run_payloads:
            item["objective"]["gap_to_best_baseline"] = float(float(item["final_wb_objective"]) - best)

    csv_path = output_dir / CSV_FILENAME
    _write_csv(csv_path, run_payloads)
    latex_path = output_dir / LATEX_FILENAME
    _write_latex_table(latex_path, run_payloads, config["measure_setting"])
    metrics: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "reference": {
            "source": KROSHNIN_REFERENCE,
            "paper_url": KROSHNIN_PAPER_URL,
            "paper_setting": "15 discrete and truncated Gaussian distributions",
            "scale_variant_num_measures": int(config["measure_setting"]["num_measures"]),
            "copied_external_code": False,
        },
        "output_policy": {
            "staging_root": STAGING_ROOT,
            "final_assets_overwritten": False,
            "generated_outputs_are_drafts": True,
        },
        "measure_setting": {
            "source": str(config["measure_setting"]["source"]),
            "reference": str(config["measure_setting"]["reference"]),
            "mode": str(config["measure_setting"]["mode"]),
            "num_measures": int(config["measure_setting"]["num_measures"]),
            "dimension": int(config["measure_setting"]["dimension"]),
            "local_support_size_train": int(config["measure_setting"]["local_support_size_train"]),
            "local_support_size_eval": int(config["measure_setting"]["local_support_size_eval"]),
            "metadata": dataset.metadata,
        },
        "fixed_support": grid_support_metadata(domain, tuple(config["fixed_support"]["grid_shape"])),
        "graph": {
            "topology": str(config["graph"]["topology"]),
            "num_undirected_edges": int(np.count_nonzero(adjacency) // 2),
            "mixing": check_mixing_matrix(mixing, adjacency=adjacency),
        },
        "budget": dict(config["budget"]),
        "convergence_policy": dict(config["budget"]["convergence"]),
        "execution": dict(config["execution"]),
        "thread_environment": {key: os.environ.get(key) for key in THREAD_ENV_KEYS},
        "common_initialization": common_initialization,
        "centralized_reference": centralized_reference,
        "runs": run_payloads,
        "artifacts": {
            "csv": str(csv_path),
            "latex_table": str(latex_path),
        },
        "runtime": {
            "total_seconds": float(time.perf_counter() - total_start),
        },
        "resolved_config": config,
    }
    metrics_path = output_dir / METRICS_FILENAME
    metrics_path.write_text(json.dumps(jsonable(metrics), indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "metrics": str(metrics_path),
                "csv": str(csv_path),
                "latex_table": str(latex_path),
                "resolved_config": str(resolved_config_path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
