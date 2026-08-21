"""Compose the frozen 10-vs-1024 sharp-feature Sinkhorn paper figure.

The authority single-scale PDFs remain the base of both rows.  Only the
middle, decentralized free-support plot body is overlaid from each Sinkhorn
variant PDF.  Titles, round labels, agent labels, the centralized panel, and
the decentralized fixed-support panel therefore remain authority content.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUTHORITY_10 = (
    PROJECT_ROOT
    / "outputs"
    / "sharp_features_fixed_vs_free_formal_10"
    / "sharp_features_fixed_vs_free.pdf"
)
DEFAULT_AUTHORITY_1024 = (
    PROJECT_ROOT
    / "outputs"
    / "sharp_features_fixed_vs_free_formal_1024"
    / "sharp_features_fixed_vs_free.pdf"
)
DEFAULT_VARIANT_ROOT = PROJECT_ROOT / "outputs" / "sinkhorn_paper_variant" / "sharp"
DEFAULT_VARIANT_10 = DEFAULT_VARIANT_ROOT / "10" / "sharp_features_fixed_vs_free.pdf"
DEFAULT_VARIANT_1024 = DEFAULT_VARIANT_ROOT / "1024" / "sharp_features_fixed_vs_free.pdf"
DEFAULT_TARGET_AUTHORITY = (
    PROJECT_ROOT
    / "outputs"
    / "sharp_features_agent_count_comparison_formal"
    / "sharp_features_fixed_vs_free_10_vs_1024.pdf"
)
DEFAULT_OUTPUT_DIR = DEFAULT_VARIANT_ROOT
DEFAULT_SINKHORN_REG = 0.05
AUTHORITY_EVALUATION_SINKHORN_REG = 0.05
OUTPUT_STEM = "sharp_features_fixed_vs_free_10_vs_1024"
AUTHORITY_INDEX = PROJECT_ROOT / "outputs" / "paper_agents_1024" / "RESULTS_INDEX.json"
RENDERER_SOURCE = (
    PROJECT_ROOT / "scripts" / "render_sharp_features_fixed_vs_free_from_metrics.py"
)
COMPOSITOR_SOURCE = Path(__file__).resolve()
EXPECTED_RENDERER_SOURCE_SHA256 = (
    "f5b79f43a4cbe8a24c932a9ceb58f4343a738304c6c6cd5d31b7eecec831983a"
)
EXPECTED_COMPOSITOR_SOURCE_SHA256 = "f6f5aace47833f1ea93eb819101e20d35751f2c498af37274b4da36380a117f7"

EXPECTED_SINGLE_PAGE_SIZE = (528.763, 226.703)
EXPECTED_COMBINED_PAGE_SIZE = (595.663, 380.631)
PAGE_SIZE_TOLERANCE_PT = 0.01
EXPECTED_AUTHORITY_SHA256 = {
    "authority_10": "889d56289b2443c6b3e2839b0f258b8e6f5a9e3fcffb6011b8fa430c018a5f90",
    "authority_1024": "884d0c4d288821837e4237f5e923c9c099365fc7db0e794a09068b8ebe93b660",
    "target_authority": "fe55ab0e64bb9241a04202e2b5d101b49b614939d8d146436beb8637a0e9d67c",
}

# PDF points (bp) in the single-scale source coordinate system.  This is the
# middle plot body only: it excludes the shared/group titles and round label.
FREE_PANEL_TRIM_BP = (176.0, 22.0, 176.0, 59.0)
TOP_ROW_TRIM_BP = (0.0, 28.0, 0.0, 0.0)
BOTTOM_ROW_TRIM_BP = (0.0, 0.0, 0.0, 52.0)
TOP_OVERLAY_YSHIFT_BP = FREE_PANEL_TRIM_BP[1] - TOP_ROW_TRIM_BP[1]


class CompositionContractError(RuntimeError):
    """Raised when an input or generated PDF violates the frozen layout."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CompositionContractError(f"invalid JSON: {_display_path(path)}") from exc
    if not isinstance(value, dict):
        raise CompositionContractError(f"JSON root must be an object: {_display_path(path)}")
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise CompositionContractError(f"invalid YAML: {_display_path(path)}") from exc
    if not isinstance(value, dict):
        raise CompositionContractError(f"YAML root must be an object: {_display_path(path)}")
    return value


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalized_compositor_sha256(path: Path) -> str:
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CompositionContractError("cannot read compositor source") from exc
    pattern = (
        r'(?m)^(EXPECTED_COMPOSITOR_SOURCE_SHA256 = )"[0-9a-f]{64}"$'
    )
    normalized, replacements = re.subn(
        pattern,
        r'\1"<normalized-compositor-sha256>"',
        source,
    )
    if replacements != 1:
        raise CompositionContractError(
            "compositor source does not contain exactly one SHA binding"
        )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _validate_source_code_bindings() -> dict[str, Any]:
    renderer_sha = _sha256_file(RENDERER_SOURCE)
    if renderer_sha != EXPECTED_RENDERER_SOURCE_SHA256:
        raise CompositionContractError("sharp renderer source SHA256 drifted")
    compositor_sha = _normalized_compositor_sha256(COMPOSITOR_SOURCE)
    if compositor_sha != EXPECTED_COMPOSITOR_SOURCE_SHA256:
        raise CompositionContractError("sharp compositor source SHA256 drifted")
    return {
        "renderer": {
            "path": _display_path(RENDERER_SOURCE),
            "sha256": renderer_sha,
        },
        "compositor": {
            "path": _display_path(COMPOSITOR_SOURCE),
            "normalized_sha256": compositor_sha,
        },
    }


def _walk_index_records(value: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if isinstance(value, dict):
        if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
            records.append(value)
        for nested in value.values():
            records.extend(_walk_index_records(nested))
    elif isinstance(value, list):
        for nested in value:
            records.extend(_walk_index_records(nested))
    return records


def _indexed_sha256(index: Mapping[str, Any], path: Path) -> str:
    relative = _display_path(path)
    matches = [
        str(record["sha256"])
        for record in _walk_index_records(index)
        if record.get("path") == relative
    ]
    if len(matches) != 1:
        raise CompositionContractError(
            f"authority index must bind exactly one hash for {relative}"
        )
    return matches[0]


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        if not value:
            return {prefix: {}}
        flattened: dict[str, Any] = {}
        for key, nested in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten(nested, path))
        return flattened
    if isinstance(value, list):
        if not value:
            return {prefix: []}
        flattened = {}
        for index, nested in enumerate(value):
            flattened.update(_flatten(nested, f"{prefix}[{index}]"))
        return flattened
    return {prefix: value}


def _validate_solver_only_diff(
    authority_config: Mapping[str, Any],
    variant_config: Mapping[str, Any],
    *,
    scale: int,
    variant_root: Path = DEFAULT_VARIANT_ROOT,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> dict[str, Any]:
    authority_flat = _flatten(dict(authority_config))
    variant_flat = _flatten(dict(variant_config))
    missing = object()
    changed = {
        path: {
            "authority": authority_flat.get(path, missing),
            "variant": variant_flat.get(path, missing),
        }
        for path in set(authority_flat) | set(variant_flat)
        if authority_flat.get(path, missing) != variant_flat.get(path, missing)
    }
    expected = {
        "free.solver": {"authority": "emd", "variant": "sinkhorn"},
        "output_dir": {
            "authority": f"outputs/sharp_features_fixed_vs_free_formal_{scale}",
            "variant": _display_path(variant_root / str(scale)),
        },
    }
    authority_reg = float(dict(authority_config["free"])["sinkhorn_reg"])
    if float(sinkhorn_reg) != authority_reg:
        expected["free.sinkhorn_reg"] = {
            "authority": authority_reg,
            "variant": float(sinkhorn_reg),
        }
    if changed != expected:
        raise CompositionContractError(
            f"scale {scale} config diff is not exactly free.solver plus output_dir"
        )
    return expected


def _require_nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CompositionContractError(f"{label} must be a non-negative integer")
    return value


def _solver_counts(
    value: Any,
    expected: dict[str, int],
    *,
    label: str,
) -> None:
    counts = dict(value) if isinstance(value, Mapping) else {}
    if counts != expected:
        raise CompositionContractError(
            f"{label} must equal {expected}, found {counts}"
        )


def _validate_zero_failures(scope: Mapping[str, Any], label: str) -> None:
    for field in (
        "nonconverged_count",
        "sinkhorn_not_converged",
        "fallback_count",
        "emd_fallbacks",
    ):
        if _require_nonnegative_int(scope.get(field), f"{label}.{field}") != 0:
            raise CompositionContractError(f"{label}.{field} must be zero")


def _validate_sinkhorn_audit(
    audit: Mapping[str, Any],
    *,
    scale: int,
    rounds: int,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> dict[str, int]:
    expected_per_scope = scale * rounds
    expected_total = 2 * expected_per_scope
    scopes_value = audit.get("scopes")
    scopes = dict(scopes_value) if isinstance(scopes_value, Mapping) else {}
    expected_scope_names = {
        "update_local_ot",
        "round_diagnostic",
        "exact_emd_evaluation",
        "unspecified",
    }
    if set(scopes) != expected_scope_names:
        raise CompositionContractError("solver audit purpose scopes are not exact")
    for name in ("update_local_ot", "round_diagnostic"):
        value = scopes[name]
        if not isinstance(value, Mapping):
            raise CompositionContractError(f"{name} audit is not an object")
        scope = dict(value)
        expected_counts = {"emd": 0, "sinkhorn": expected_per_scope}
        _solver_counts(scope.get("solver_requested"), expected_counts, label=f"{name}.requested")
        _solver_counts(scope.get("effective_solver"), expected_counts, label=f"{name}.effective")
        for field in ("sinkhorn_calls", "sinkhorn_converged", "converged_count"):
            if _require_nonnegative_int(scope.get(field), f"{name}.{field}") != expected_per_scope:
                raise CompositionContractError(f"{name}.{field} count mismatch")
        _validate_zero_failures(scope, name)
    for name in ("exact_emd_evaluation", "unspecified"):
        value = scopes[name]
        if not isinstance(value, Mapping):
            raise CompositionContractError(f"{name} audit is not an object")
        scope = dict(value)
        zero_counts = {"emd": 0, "sinkhorn": 0}
        _solver_counts(scope.get("solver_requested"), zero_counts, label=f"{name}.requested")
        _solver_counts(scope.get("effective_solver"), zero_counts, label=f"{name}.effective")
        for field in ("sinkhorn_calls", "sinkhorn_converged", "converged_count"):
            if _require_nonnegative_int(scope.get(field), f"{name}.{field}") != 0:
                raise CompositionContractError(f"{name}.{field} must be zero")
        _validate_zero_failures(scope, name)

    expected_total_counts = {"emd": 0, "sinkhorn": expected_total}
    _solver_counts(audit.get("solver_requested"), expected_total_counts, label="aggregate.requested")
    _solver_counts(audit.get("effective_solver"), expected_total_counts, label="aggregate.effective")
    for field in ("sinkhorn_calls", "sinkhorn_converged", "converged_count"):
        if _require_nonnegative_int(audit.get(field), f"aggregate.{field}") != expected_total:
            raise CompositionContractError(f"aggregate.{field} count mismatch")
    _validate_zero_failures(audit, "aggregate")

    numeric_value = audit.get("numeric_contract")
    numeric = dict(numeric_value) if isinstance(numeric_value, Mapping) else {}
    if (
        numeric.get("method") != "sinkhorn_epsilon_scaling"
        or numeric.get("effective_fallback_policy") != "disabled"
    ):
        raise CompositionContractError(
            "numeric contract is not strict sinkhorn_epsilon_scaling"
        )
    adapter_value = audit.get("specialized_adapter")
    adapter = dict(adapter_value) if isinstance(adapter_value, Mapping) else {}
    if (
        adapter.get("method") != "sinkhorn_epsilon_scaling"
        or adapter.get("incoming_method") != "sinkhorn"
        or adapter.get("fallback_enabled") is not False
        or float(adapter.get("reg", -1.0)) != float(sinkhorn_reg)
        or _require_nonnegative_int(adapter.get("calls"), "adapter.calls")
        != expected_total
        or _require_nonnegative_int(
            adapter.get("terminal_nonconverged_calls"),
            "adapter.terminal_nonconverged_calls",
        )
        != 0
    ):
        raise CompositionContractError(
            "specialized adapter is not strict sinkhorn_epsilon_scaling"
        )
    return {
        "expected_per_scope": expected_per_scope,
        "expected_total": expected_total,
    }


def _pdf_info(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CompositionContractError(f"missing PDF: {_display_path(path)}")
    completed = subprocess.run(
        ["pdfinfo", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    pages_match = re.search(r"^Pages:\s+(\d+)\s*$", completed.stdout, re.MULTILINE)
    size_match = re.search(
        r"^Page size:\s+([0-9.]+)\s+x\s+([0-9.]+)\s+pts",
        completed.stdout,
        re.MULTILINE,
    )
    if pages_match is None or size_match is None:
        raise CompositionContractError(f"could not parse pdfinfo for {_display_path(path)}")
    return {
        "pages": int(pages_match.group(1)),
        "page_size_pt": [float(size_match.group(1)), float(size_match.group(2))],
        "sha256": _sha256_file(path),
        "size_bytes": int(path.stat().st_size),
    }


def _require_page(
    path: Path,
    *,
    expected_size: tuple[float, float],
) -> dict[str, Any]:
    info = _pdf_info(path)
    if info["pages"] != 1:
        raise CompositionContractError(
            f"{_display_path(path)} must have exactly one page, got {info['pages']}"
        )
    observed = tuple(info["page_size_pt"])
    if any(
        abs(float(actual) - float(expected)) > PAGE_SIZE_TOLERANCE_PT
        for actual, expected in zip(observed, expected_size, strict=True)
    ):
        raise CompositionContractError(
            f"{_display_path(path)} page size must be {expected_size}, got {observed}"
        )
    return info


def _require_bound_file(
    record: Mapping[str, Any],
    path: Path,
    *,
    label: str,
) -> dict[str, Any]:
    if path.resolve() != (PROJECT_ROOT / str(record.get("path", ""))).resolve():
        raise CompositionContractError(f"{label} path binding mismatch")
    if not path.is_file():
        raise CompositionContractError(f"missing {label}: {_display_path(path)}")
    actual_hash = _sha256_file(path)
    if actual_hash != record.get("sha256"):
        raise CompositionContractError(f"{label} SHA256 mismatch")
    if "size_bytes" in record and int(record["size_bytes"]) != path.stat().st_size:
        raise CompositionContractError(f"{label} size mismatch")
    return {
        "path": _display_path(path),
        "sha256": actual_hash,
        "size_bytes": int(path.stat().st_size),
    }


def _validate_exact_emd2_evaluator(metrics: Mapping[str, Any], *, scale: int) -> None:
    methods_value = metrics.get("methods")
    methods = dict(methods_value) if isinstance(methods_value, Mapping) else {}
    free_value = methods.get("free")
    free = dict(free_value) if isinstance(free_value, Mapping) else {}
    objective_value = free.get("objective")
    objective = dict(objective_value) if isinstance(objective_value, Mapping) else {}
    evaluator_value = objective.get("evaluator")
    evaluator = (
        dict(evaluator_value) if isinstance(evaluator_value, Mapping) else {}
    )
    if (
        evaluator.get("objective_solver") != "emd2"
        or evaluator.get("exact_discrete_measures") is not True
        or evaluator.get("compute_sinkhorn_objective") is not False
        or float(evaluator.get("sinkhorn_reg", -1.0))
        != AUTHORITY_EVALUATION_SINKHORN_REG
        or evaluator.get("rendering_used") is not False
        or _require_nonnegative_int(
            objective.get("train_emd_call_count"), "train_emd_call_count"
        )
        != scale
        or _require_nonnegative_int(
            objective.get("eval_emd_call_count"), "eval_emd_call_count"
        )
        != scale
    ):
        raise CompositionContractError(
            f"scale {scale} objective evaluator is not exact EMD2"
        )


def _validate_regularization_metadata(
    *,
    manifest: Mapping[str, Any],
    provenance: Mapping[str, Any],
    sinkhorn_reg: float,
    scale: int,
) -> dict[str, Any]:
    evaluation_contract = {
        "objective_solver": "emd2",
        "exact_discrete_measures": True,
        "compute_sinkhorn_objective": False,
        "sinkhorn_reg": AUTHORITY_EVALUATION_SINKHORN_REG,
        "sinkhorn_reg_status": "dormant",
    }
    legacy_evaluation_contract = {
        "objective_solver": "emd2",
        "exact_discrete_measures": True,
        "sinkhorn_reg": AUTHORITY_EVALUATION_SINKHORN_REG,
    }
    manifest_evaluation = manifest.get("evaluation_contract")
    provenance_evaluation = provenance.get("evaluation_contract")
    legacy_tau005 = float(sinkhorn_reg) == DEFAULT_SINKHORN_REG
    if (
        manifest_evaluation != evaluation_contract
        and not (
            legacy_tau005
            and manifest_evaluation == legacy_evaluation_contract
        )
    ) or (
        provenance_evaluation != evaluation_contract
        and not (
            legacy_tau005
            and provenance_evaluation == legacy_evaluation_contract
        )
    ):
        raise CompositionContractError(
            f"scale {scale} EMD2 evaluation contract mismatch"
        )
    manifest_solver_reg = manifest.get("variant_solver_sinkhorn_reg")
    provenance_solver_reg = provenance.get("variant_solver_sinkhorn_reg")
    if (
        manifest_solver_reg != float(sinkhorn_reg)
        and not (legacy_tau005 and manifest_solver_reg is None)
    ) or (
        provenance_solver_reg != float(sinkhorn_reg)
        and not (legacy_tau005 and provenance_solver_reg is None)
    ):
        raise CompositionContractError(
            f"scale {scale} variant solver regularization mismatch"
        )
    return evaluation_contract


def _validate_variant_artifact(
    *,
    scale: int,
    variant_pdf: Path,
    index: Mapping[str, Any],
    variant_root: Path = DEFAULT_VARIANT_ROOT,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> dict[str, Any]:
    expected_pdf = variant_root / str(scale) / "sharp_features_fixed_vs_free.pdf"
    if variant_pdf.resolve() != expected_pdf.resolve():
        raise CompositionContractError(
            f"scale {scale} variant PDF must use the formal output path"
        )
    manifest_path = variant_pdf.parent / "sharp_sinkhorn_free_manifest.json"
    manifest = _read_json(manifest_path)
    if (
        manifest.get("schema_version") != 1
        or manifest.get("status") != "complete"
        or manifest.get("scale") != scale
        or manifest.get("claim_tier") != "reproduction-variant"
    ):
        raise CompositionContractError(
            f"scale {scale} variant manifest is not complete formal evidence"
        )
    outputs_value = manifest.get("outputs")
    outputs = dict(outputs_value) if isinstance(outputs_value, Mapping) else {}
    variant_pdf_info = _require_bound_file(
        {
            "path": outputs.get("pdf"),
            "sha256": outputs.get("pdf_sha256"),
        },
        variant_pdf,
        label=f"scale {scale} variant PDF",
    )
    metrics_path = variant_pdf.parent / "sharp_features_fixed_vs_free_metrics.json"
    metrics_info = _require_bound_file(
        {
            "path": outputs.get("metrics"),
            "sha256": outputs.get("metrics_sha256"),
        },
        metrics_path,
        label=f"scale {scale} variant metrics",
    )
    metrics = _read_json(metrics_path)

    authority_metrics_path = (
        PROJECT_ROOT
        / "outputs"
        / f"sharp_features_fixed_vs_free_formal_{scale}"
        / "sharp_features_fixed_vs_free_metrics.json"
    )
    authority_metrics_sha = _indexed_sha256(index, authority_metrics_path)
    if _sha256_file(authority_metrics_path) != authority_metrics_sha:
        raise CompositionContractError(
            f"scale {scale} authority metrics drifted from RESULTS_INDEX"
        )
    bindings_value = manifest.get("authority_bindings")
    bindings = dict(bindings_value) if isinstance(bindings_value, Mapping) else {}
    provenance_value = metrics.get("variant_provenance")
    provenance = (
        dict(provenance_value) if isinstance(provenance_value, Mapping) else {}
    )
    if provenance.get("authority_bindings") != bindings:
        raise CompositionContractError(
            f"scale {scale} manifest and metrics authority bindings differ"
        )
    authority_metrics_record = bindings.get("metrics")
    if not isinstance(authority_metrics_record, Mapping):
        raise CompositionContractError(
            f"scale {scale} authority metrics binding is missing"
        )
    _require_bound_file(
        authority_metrics_record,
        authority_metrics_path,
        label=f"scale {scale} authority metrics",
    )
    if authority_metrics_record.get("sha256") != authority_metrics_sha:
        raise CompositionContractError(
            f"scale {scale} authority binding disagrees with RESULTS_INDEX"
        )

    config_path = (
        PROJECT_ROOT / "configs" / f"sharp_features_fixed_vs_free_formal_{scale}.yaml"
    )
    config_record = bindings.get("formal_config")
    if not isinstance(config_record, Mapping):
        raise CompositionContractError(
            f"scale {scale} formal config binding is missing"
        )
    _require_bound_file(
        config_record,
        config_path,
        label=f"scale {scale} formal config",
    )
    authority_config = _read_yaml(config_path)
    variant_config_value = metrics.get("resolved_config")
    if not isinstance(variant_config_value, Mapping):
        raise CompositionContractError(
            f"scale {scale} variant metrics lack resolved_config"
        )
    variant_config = dict(variant_config_value)
    expected_diff = _validate_solver_only_diff(
        authority_config,
        variant_config,
        scale=scale,
        variant_root=variant_root,
        sinkhorn_reg=sinkhorn_reg,
    )
    if (
        manifest.get("scientific_config_diff") != expected_diff
        or provenance.get("scientific_config_diff") != expected_diff
    ):
        raise CompositionContractError(
            f"scale {scale} recorded scientific config diff is not exact"
        )
    line_value = variant_config.get("line")
    line = dict(line_value) if isinstance(line_value, Mapping) else {}
    free_value = variant_config.get("free")
    free_config = dict(free_value) if isinstance(free_value, Mapping) else {}
    if line.get("num_agents") != scale:
        raise CompositionContractError(f"scale {scale} metrics agent count mismatch")
    rounds = _require_nonnegative_int(free_config.get("rounds"), "free.rounds")
    if rounds <= 0:
        raise CompositionContractError("free.rounds must be positive")
    _validate_exact_emd2_evaluator(metrics, scale=scale)

    methods = dict(metrics.get("methods", {}))
    free_method = dict(methods.get("free", {}))
    audit_value = free_method.get("solver_audit")
    provenance_audit = provenance.get("sinkhorn_audit")
    if not isinstance(audit_value, Mapping) or audit_value != provenance_audit:
        raise CompositionContractError(
            f"scale {scale} metrics solver audit provenance mismatch"
        )
    expected_audit = _validate_sinkhorn_audit(
        audit_value,
        scale=scale,
        rounds=rounds,
        sinkhorn_reg=sinkhorn_reg,
    )
    expected_status = {
        **expected_audit,
        "status": "all_sinkhorn_calls_converged_without_fallback",
    }
    if manifest.get("sinkhorn_audit_status") != expected_status:
        raise CompositionContractError(
            f"scale {scale} manifest solver audit status mismatch"
        )
    _validate_regularization_metadata(
        manifest=manifest,
        provenance=provenance,
        sinkhorn_reg=sinkhorn_reg,
        scale=scale,
    )
    return {
        "manifest": {
            "path": _display_path(manifest_path),
            "sha256": _sha256_file(manifest_path),
            "size_bytes": int(manifest_path.stat().st_size),
        },
        "metrics": metrics_info,
        "pdf": variant_pdf_info,
        "authority_metrics_sha256": authority_metrics_sha,
        "scientific_config_diff": expected_diff,
        "sinkhorn_audit": expected_audit,
        "objective_evaluator": "exact_discrete_emd2",
    }


def _validate_sources(
    *,
    authority_10: Path,
    authority_1024: Path,
    variant_10: Path,
    variant_1024: Path,
    target_authority: Path,
    allow_same_source_fixture: bool,
    variant_root: Path = DEFAULT_VARIANT_ROOT,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    source_code = _validate_source_code_bindings()
    index = _read_json(AUTHORITY_INDEX)
    sources = {
        "authority_10": authority_10.resolve(),
        "authority_1024": authority_1024.resolve(),
        "variant_10": variant_10.resolve(),
        "variant_1024": variant_1024.resolve(),
    }
    source_info = {
        name: {
            "path": _display_path(path),
            **_require_page(path, expected_size=EXPECTED_SINGLE_PAGE_SIZE),
        }
        for name, path in sources.items()
    }
    for name in ("authority_10", "authority_1024"):
        path = sources[name]
        indexed_hash = _indexed_sha256(index, path)
        if (
            source_info[name]["sha256"] != indexed_hash
            or indexed_hash != EXPECTED_AUTHORITY_SHA256[name]
        ):
            raise CompositionContractError(
                f"{name} does not match frozen RESULTS_INDEX authority"
            )
    target_path = target_authority.resolve()
    target_info = _require_page(
        target_path,
        expected_size=EXPECTED_COMBINED_PAGE_SIZE,
    )
    target_indexed_hash = _indexed_sha256(index, target_path)
    if (
        target_info["sha256"] != target_indexed_hash
        or target_indexed_hash != EXPECTED_AUTHORITY_SHA256["target_authority"]
    ):
        raise CompositionContractError(
            "target authority does not match frozen RESULTS_INDEX authority"
        )
    if allow_same_source_fixture:
        variant_evidence = {
            "fixture_bypass": True,
            "scope": "programmatic_same_source_layout_test_only",
        }
    else:
        variant_evidence = {
            "10": _validate_variant_artifact(
                scale=10,
                variant_pdf=sources["variant_10"],
                index=index,
                variant_root=variant_root,
                sinkhorn_reg=sinkhorn_reg,
            ),
            "1024": _validate_variant_artifact(
                scale=1024,
                variant_pdf=sources["variant_1024"],
                index=index,
                variant_root=variant_root,
                sinkhorn_reg=sinkhorn_reg,
            ),
        }
    return (
        source_info,
        {
            "path": _display_path(target_path),
            **target_info,
        },
        {
            "source_code": source_code,
            "variant_evidence": variant_evidence,
            "authority_index": {
                "path": _display_path(AUTHORITY_INDEX),
                "sha256": _sha256_file(AUTHORITY_INDEX),
            },
        },
    )


def _tex_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def render_tex(
    *,
    authority_10: Path,
    authority_1024: Path,
    variant_10: Path,
    variant_1024: Path,
) -> str:
    left, bottom, right, top = FREE_PANEL_TRIM_BP
    return rf"""\documentclass[border=3pt]{{standalone}}
\usepackage{{graphicx}}
\usepackage{{tikz}}
\usetikzlibrary{{calc}}
\begin{{document}}
\begin{{tikzpicture}}
  % Frozen authority rows: centralized, fixed-support, titles, and round labels.
  \node[anchor=south west,inner sep=0pt] (bottom) at (1.55cm,0)
    {{\includegraphics[trim=0 0 0 52bp,clip]{{{_tex_path(authority_1024)}}}}};
  \node[anchor=south west,inner sep=0pt] (top) at ([yshift=0.03cm]bottom.north west)
    {{\includegraphics[trim=0 28bp 0 0,clip]{{{_tex_path(authority_10)}}}}};

  % Solver-only replacement: middle decentralized free-support plot body.
  \node[anchor=south west,inner sep=0pt] at
    ([xshift={left}bp,yshift={bottom}bp]bottom.south west)
    {{\includegraphics[trim={left}bp {bottom}bp {right}bp {top}bp,clip]{{{_tex_path(variant_1024)}}}}};
  \node[anchor=south west,inner sep=0pt] at
    ([xshift={left}bp,yshift={TOP_OVERLAY_YSHIFT_BP}bp]top.south west)
    {{\includegraphics[trim={left}bp {bottom}bp {right}bp {top}bp,clip]{{{_tex_path(variant_10)}}}}};

  % Frozen static row labels from the authority composition.
  \node[anchor=east,align=center,font=\bfseries\Large,text=black!75]
    at ([xshift=-0.18cm,yshift=-0.30cm]top.west) {{10\\Agents}};
  \node[anchor=east,align=center,font=\bfseries\Large,text=black!75]
    at ([xshift=-0.18cm]bottom.west) {{1024\\Agents}};
\end{{tikzpicture}}
\end{{document}}
"""


def _compile(tex_source: str, *, work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    tex_path = work_dir / f"{OUTPUT_STEM}.tex"
    tex_path.write_text(tex_source, encoding="utf-8")
    completed = subprocess.run(
        [
            "latexmk",
            "-pdf",
            "-interaction=nonstopmode",
            "-halt-on-error",
            tex_path.name,
        ],
        cwd=work_dir,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        log_tail = "\n".join((completed.stdout + completed.stderr).splitlines()[-80:])
        raise CompositionContractError(f"LaTeX composition failed:\n{log_tail}")
    pdf_path = work_dir / f"{OUTPUT_STEM}.pdf"
    if not pdf_path.is_file():
        raise CompositionContractError("LaTeX completed without producing the comparison PDF")
    return pdf_path


def compose(
    *,
    authority_10: Path,
    authority_1024: Path,
    variant_10: Path,
    variant_1024: Path,
    target_authority: Path,
    output_dir: Path,
    variant_root: Path = DEFAULT_VARIANT_ROOT,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
    _allow_same_source_fixture: bool = False,
) -> dict[str, Any]:
    sources = {
        "authority_10": authority_10.resolve(),
        "authority_1024": authority_1024.resolve(),
        "variant_10": variant_10.resolve(),
        "variant_1024": variant_1024.resolve(),
    }
    source_info, target_info, formal_evidence = _validate_sources(
        **sources,
        target_authority=target_authority,
        allow_same_source_fixture=_allow_same_source_fixture,
        variant_root=variant_root,
        sinkhorn_reg=sinkhorn_reg,
    )
    tex_source = render_tex(**sources)
    work_parent = PROJECT_ROOT / "tmp" / "pdfs"
    work_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="sharp_sinkhorn_compositor_",
        dir=work_parent,
    ) as temporary_name:
        compiled_pdf = _compile(tex_source, work_dir=Path(temporary_name))
        generated_info = _require_page(
            compiled_pdf,
            expected_size=tuple(target_info["page_size_pt"]),
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        output_pdf = output_dir / f"{OUTPUT_STEM}.pdf"
        output_tex = output_dir / f"{OUTPUT_STEM}.tex"
        shutil.copyfile(compiled_pdf, output_pdf)
        output_tex.write_text(tex_source, encoding="utf-8")

    subprocess.run(
        [
            "pdftoppm",
            "-png",
            "-r",
            "240",
            "-singlefile",
            str(output_pdf),
            str(output_dir / OUTPUT_STEM),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    output_png = output_dir / f"{OUTPUT_STEM}.png"
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "complete",
        "claim_tier": "reproduction-variant",
        "variant_solver_sinkhorn_reg": float(sinkhorn_reg),
        "evaluation_contract": {
            "objective_solver": "emd2",
            "compute_sinkhorn_objective": False,
            "sinkhorn_reg": AUTHORITY_EVALUATION_SINKHORN_REG,
            "sinkhorn_reg_status": "dormant",
        },
        "composition_contract": {
            "authority_base": "both complete single-scale authority PDFs",
            "variant_overlay": "decentralized free-support plot body only",
            "free_panel_trim_bp": list(FREE_PANEL_TRIM_BP),
            "top_row_trim_bp": list(TOP_ROW_TRIM_BP),
            "bottom_row_trim_bp": list(BOTTOM_ROW_TRIM_BP),
            "top_overlay_yshift_bp": TOP_OVERLAY_YSHIFT_BP,
            "static_labels": "authority composition constants, unchanged",
            "centralized_and_fixed_support": "authority PDF content, never overlaid",
        },
        "sources": source_info,
        "formal_evidence": formal_evidence,
        "target_authority": {
            "path": _display_path(target_authority),
            **target_info,
        },
        "outputs": {
            "pdf": {
                "path": _display_path(output_pdf),
                **_pdf_info(output_pdf),
            },
            "png": {
                "path": _display_path(output_png),
                "sha256": _sha256_file(output_png),
                "size_bytes": int(output_png.stat().st_size),
            },
            "tex": {
                "path": _display_path(output_tex),
                "sha256": _sha256_file(output_tex),
                "size_bytes": int(output_tex.stat().st_size),
            },
        },
        "validation": {
            "all_inputs_single_page": True,
            "single_scale_page_sizes_match": True,
            "output_mediabox_matches_zip_authority": (
                generated_info["page_size_pt"] == target_info["page_size_pt"]
            ),
            "rendered_png_created": True,
        },
    }
    manifest_path = output_dir / f"{OUTPUT_STEM}_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compose the frozen sharp-feature paper figure, replacing only each "
            "decentralized free-support plot body with its Sinkhorn variant."
        )
    )
    parser.add_argument("--authority-10", type=Path, default=DEFAULT_AUTHORITY_10)
    parser.add_argument("--authority-1024", type=Path, default=DEFAULT_AUTHORITY_1024)
    parser.add_argument("--variant-10", type=Path, default=DEFAULT_VARIANT_10)
    parser.add_argument("--variant-1024", type=Path, default=DEFAULT_VARIANT_1024)
    parser.add_argument(
        "--variant-root",
        type=Path,
        help=(
            "Root containing 10/ and 1024/ strict variant artifacts. "
            "When set, it determines both variant PDF paths."
        ),
    )
    parser.add_argument(
        "--sinkhorn-reg",
        type=float,
        default=DEFAULT_SINKHORN_REG,
        help="Regularization recorded by both strict variant manifests.",
    )
    parser.add_argument("--target-authority", type=Path, default=DEFAULT_TARGET_AUTHORITY)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory; defaults to --variant-root (or the historical .05 root).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate all source PDFs and print the frozen composition contract.",
    )
    args = parser.parse_args()

    variant_root = (
        args.variant_root.resolve()
        if args.variant_root is not None
        else DEFAULT_VARIANT_ROOT.resolve()
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else variant_root
    )
    paths = {
        "authority_10": args.authority_10.resolve(),
        "authority_1024": args.authority_1024.resolve(),
        "variant_10": (
            variant_root / "10" / "sharp_features_fixed_vs_free.pdf"
            if args.variant_root is not None
            else args.variant_10.resolve()
        ),
        "variant_1024": (
            variant_root / "1024" / "sharp_features_fixed_vs_free.pdf"
            if args.variant_root is not None
            else args.variant_1024.resolve()
        ),
    }
    if args.validate_only:
        source_payload, target_payload, formal_evidence = _validate_sources(
            **paths,
            target_authority=args.target_authority.resolve(),
            allow_same_source_fixture=False,
            variant_root=variant_root,
            sinkhorn_reg=args.sinkhorn_reg,
        )
        payload = {
            "status": "ready",
            "formal_execution_started": False,
            "sources": source_payload,
            "target_authority": target_payload,
            "formal_evidence": formal_evidence,
            "free_panel_trim_bp": list(FREE_PANEL_TRIM_BP),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    manifest = compose(
        **paths,
        target_authority=args.target_authority.resolve(),
        output_dir=output_dir,
        variant_root=variant_root,
        sinkhorn_reg=args.sinkhorn_reg,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (CompositionContractError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
