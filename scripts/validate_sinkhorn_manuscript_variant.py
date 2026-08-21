from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping
import zipfile

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ZIP_SHA256 = "9355521a66b18b505fc9d7614348ef75f18b9e4a02055b9acc6e9400ceef2567"
RESULTS_INDEX_SHA256 = "a404fe6e592c4ddcd6b8e6ab5d627690407093b3df50918ac99c2364e1d2be9d"
EXPECTED_REPLACEMENTS = {
    "Figures/decentralized_baseline_wb_objective_curves.pdf":
        "outputs/sinkhorn_paper_variant/figure3/decentralized_baseline_wb_objective_curves.pdf",
    "Figures/fixed_vs_free_round_snapshots.pdf":
        "outputs/sinkhorn_paper_variant/mnist/fixed_vs_free_round_snapshots_solver_only.pdf",
    "Figures/sharp_features_fixed_vs_free_10_vs_1024.pdf":
        "outputs/sinkhorn_paper_variant/sharp/sharp_features_fixed_vs_free_10_vs_1024.pdf",
}
CONSUMED_INDEX_PATHS = (
    "configs/decentralized_baseline_objective_curves_1024.yaml",
    *(
        f"outputs/paper_agents_1024/figure3/{prefix}seed_{seed}/run/baseline_comparison_metrics.json"
        for prefix in ("", "convergence_timing/")
        for seed in (3407, 3419, 3431, 3443, 3457)
    ),
    "configs/mnist_fixed_vs_free_formal_1024.yaml",
    "outputs/mnist_fixed_vs_free_formal_1024/metrics.json",
    "outputs/mnist_fixed_vs_free_formal_1024/round_data/manifest.json",
    "outputs/mnist_fixed_vs_free_formal_1024/fixed_vs_free_round_snapshots.pdf",
    "configs/sharp_features_fixed_vs_free_formal_1024.yaml",
    "outputs/sharp_features_fixed_vs_free_formal_1024/sharp_features_fixed_vs_free_metrics.json",
    "outputs/sharp_features_fixed_vs_free_formal_1024/sharp_features_fixed_vs_free.pdf",
    "outputs/sharp_features_fixed_vs_free_formal_10/sharp_features_fixed_vs_free_metrics.json",
    "outputs/sharp_features_fixed_vs_free_formal_10/sharp_features_fixed_vs_free.pdf",
)
EXCLUDED_NON_CONSUMED_INDEX_PATHS = (
    "outputs/paper_agents_1024/figure3/multiseed/baseline_objective_multiseed_metrics.json",
)


class EvidenceValidationError(RuntimeError):
    """Raised when present evidence violates the frozen experiment contract."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceValidationError(f"invalid JSON evidence {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise EvidenceValidationError(f"JSON evidence must be an object: {path}")
    return value


def _resolve(root: Path, value: str) -> Path:
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise EvidenceValidationError(f"evidence path escapes project root: {value}") from exc
    return candidate


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceValidationError(message)


def _require_record(
    root: Path,
    record: Mapping[str, Any],
    label: str,
    *,
    record_root: Path | None = None,
) -> Path:
    path_value = record.get("path")
    expected_hash = record.get("sha256")
    _require(isinstance(path_value, str), f"{label}: missing path")
    _require(isinstance(expected_hash, str), f"{label}: missing sha256")
    assert isinstance(path_value, str)
    assert isinstance(expected_hash, str)
    path = _resolve(record_root or root, path_value)
    _require(path.is_file(), f"{label}: missing file {path_value}")
    _require(_sha256(path) == expected_hash, f"{label}: SHA256 mismatch for {path_value}")
    if "size_bytes" in record:
        _require(path.stat().st_size == record["size_bytes"], f"{label}: size mismatch")
    return path


def _artifact_records(value: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(value, dict):
        if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
            yield value
        for child in value.values():
            yield from _artifact_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from _artifact_records(child)


def _require_embedded_artifacts(
    root: Path,
    value: Any,
    label: str,
    *,
    record_root: Path | None = None,
) -> int:
    count = 0
    for index, record in enumerate(_artifact_records(value)):
        _require_record(root, record, f"{label}[{index}]", record_root=record_root)
        count += 1
    return count


def _index_records_by_path(value: Any) -> dict[str, list[Mapping[str, Any]]]:
    records: dict[str, list[Mapping[str, Any]]] = {}
    for record in _artifact_records(value):
        path = record["path"]
        assert isinstance(path, str)
        records.setdefault(path, []).append(record)
    return records


def _validate_consumed_index(root: Path, index: Mapping[str, Any]) -> dict[str, Any]:
    records = _index_records_by_path(index)
    for path in CONSUMED_INDEX_PATHS:
        matches = records.get(path, [])
        _require(len(matches) == 1, f"consumed authority record must occur exactly once: {path}")
        _require(matches[0].get("authoritative") is True, f"consumed record is not authoritative: {path}")
        _require_record(root, matches[0], f"consumed authority {path}")
    warnings: list[dict[str, str]] = []
    for path in EXCLUDED_NON_CONSUMED_INDEX_PATHS:
        matches = records.get(path, [])
        if len(matches) == 1:
            actual_path = _resolve(root, path)
            actual_hash = _sha256(actual_path) if actual_path.is_file() else "missing"
            if actual_hash != matches[0].get("sha256"):
                warnings.append(
                    {
                        "classification": "excluded_non_consumed_index_drift",
                        "path": path,
                        "indexed_sha256": str(matches[0].get("sha256")),
                        "actual_sha256": actual_hash,
                    }
                )
    return {"consumed_records": len(CONSUMED_INDEX_PATHS), "informational_warnings": warnings}


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        flattened: dict[str, Any] = {}
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten(child, child_prefix))
        return flattened
    return {prefix: value}


def validate_config_diff(
    authority: Mapping[str, Any],
    variant: Mapping[str, Any],
    *,
    solver_path: str,
) -> dict[str, tuple[Any, Any]]:
    left = _flatten(authority)
    right = _flatten(variant)
    changed = {
        key: (left.get(key), right.get(key))
        for key in left.keys() | right.keys()
        if left.get(key) != right.get(key)
    }
    _require(set(changed) == {solver_path, "output_dir"}, f"unexpected config changes: {changed}")
    _require(changed[solver_path] == ("emd", "sinkhorn"), "solver change is not emd -> sinkhorn")
    return changed


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"YAML config must be an object: {path}")
    return value


def validate_sinkhorn_audit(
    audit: Mapping[str, Any],
    *,
    update_calls: int,
    diagnostic_calls: int,
    exact_emd_calls: int,
    method: str,
) -> None:
    total = update_calls + diagnostic_calls
    _require(audit.get("sinkhorn_calls") == total, "wrong aggregate Sinkhorn call count")
    _require(audit.get("sinkhorn_converged", audit.get("converged_count")) == total, "not all Sinkhorn calls converged")
    _require(audit.get("sinkhorn_not_converged", audit.get("nonconverged_count")) == 0, "non-converged Sinkhorn calls present")
    _require(audit.get("emd_fallbacks") == 0 and audit.get("fallback_count", 0) == 0, "EMD fallback occurred")
    _require(audit.get("solver_requested") == {"emd": exact_emd_calls, "sinkhorn": total}, "wrong requested-solver counts")
    _require(audit.get("effective_solver") == {"emd": exact_emd_calls, "sinkhorn": total}, "wrong effective-solver counts")
    scopes = audit.get("scopes")
    _require(isinstance(scopes, dict), "solver audit scopes are missing")
    assert isinstance(scopes, dict)
    for scope_name, expected_sinkhorn in (
        ("update_local_ot", update_calls),
        ("round_diagnostic", diagnostic_calls),
    ):
        scope = scopes.get(scope_name, {})
        _require(scope.get("sinkhorn_calls") == expected_sinkhorn, f"wrong {scope_name} call count")
        _require(scope.get("sinkhorn_converged", scope.get("converged_count")) == expected_sinkhorn, f"{scope_name} did not fully converge")
        _require(scope.get("sinkhorn_not_converged", scope.get("nonconverged_count")) == 0, f"{scope_name} has non-convergence")
        _require(scope.get("emd_fallbacks") == 0, f"{scope_name} used EMD fallback")
    exact = scopes.get("exact_emd_evaluation", {})
    _require(exact.get("solver_requested") == {"emd": exact_emd_calls, "sinkhorn": 0}, "exact EMD evaluation count mismatch")
    _require(exact.get("effective_solver") == {"emd": exact_emd_calls, "sinkhorn": 0}, "exact evaluation did not use EMD")
    unspecified = scopes.get("unspecified", {})
    _require(unspecified.get("solver_requested") == {"emd": 0, "sinkhorn": 0}, "unscoped solver calls present")
    contract = audit.get("numeric_contract", {})
    _require(contract.get("method") == method, "unexpected Sinkhorn implementation")
    _require(contract.get("dtype") == "float64", "Sinkhorn dtype is not float64")
    _require(contract.get("cost_metric") == "sqeuclidean" and contract.get("cost_scaling") == "none", "cost semantics changed")
    _require(contract.get("numItermax") == 1000 and contract.get("stopThr") == 1e-9, "Sinkhorn stopping parameters changed")
    _require(contract.get("marginal_tol") == 1e-6, "marginal tolerance changed")


def validate_replacement_manifest(payload: Mapping[str, Any]) -> None:
    _require(payload.get("schema_version") == 1, "replacement manifest schema mismatch")
    rows = payload.get("replacements")
    _require(isinstance(rows, list), "replacement manifest has no replacements list")
    assert isinstance(rows, list)
    actual: dict[str, str] = {}
    for row in rows:
        _require(isinstance(row, dict) and set(row) == {"member", "source"}, "invalid replacement record")
        member, source = row["member"], row["source"]
        _require(isinstance(member, str) and isinstance(source, str), "replacement values must be strings")
        _require(member.lower().endswith(".pdf") and member.startswith("Figures/"), "only figure PDFs may be replaced")
        _require(member not in actual, f"duplicate replacement member: {member}")
        actual[member] = source
    _require(actual == EXPECTED_REPLACEMENTS, f"replacement set must be exactly the three approved figures: {actual}")


def _replacement_progress(payload: Mapping[str, Any]) -> tuple[bool, int]:
    _require(payload.get("schema_version") == 1, "replacement manifest schema mismatch")
    rows = payload.get("replacements")
    _require(isinstance(rows, list), "replacement manifest has no replacements list")
    assert isinstance(rows, list)
    actual: dict[str, str] = {}
    for row in rows:
        _require(isinstance(row, dict) and set(row) == {"member", "source"}, "invalid replacement record")
        member, source = row["member"], row["source"]
        _require(
            isinstance(member, str) and isinstance(source, str),
            "replacement values must be strings",
        )
        _require(member not in actual, f"duplicate replacement member: {member}")
        _require(
            EXPECTED_REPLACEMENTS.get(member) == source,
            f"unapproved replacement record: {member} -> {source}",
        )
        actual[member] = source
    return actual == EXPECTED_REPLACEMENTS, len(actual)


def validate_builder_integrity(payload: Mapping[str, Any], source_hashes: Mapping[str, str]) -> None:
    _require(payload.get("status") == "complete", "builder did not complete")
    _require(payload.get("claim_tier") == "reproduction-variant", "wrong builder claim tier")
    source = payload.get("source_archive", {})
    _require(source.get("sha256") == SOURCE_ZIP_SHA256, "builder used the wrong source ZIP")
    _require(source.get("member_hashes") == source_hashes, "builder source member hashes differ from frozen ZIP")
    replacements = payload.get("replacements")
    _require(isinstance(replacements, list), "builder replacements missing")
    assert isinstance(replacements, list)
    _require({row.get("member") for row in replacements if isinstance(row, dict)} == set(EXPECTED_REPLACEMENTS), "builder changed the wrong members")
    policy = payload.get("policy", {})
    _require(policy.get("source_text_frozen") is True, "builder did not freeze manuscript source text")
    _require(policy.get("non_replaced_member_hashes_required_unchanged") is True, "builder did not require unchanged non-replaced members")
    _require(payload.get("build", {}).get("executed") is True, "final PDF build was not executed")
    artifacts = payload.get("artifacts", {})
    _require(set(artifacts) == {"baseline_pdf", "variant_pdf"}, "final PDF artifacts are incomplete")
    integrity = payload.get("integrity", {})
    for tree_name in ("baseline", "variant"):
        tree = integrity.get(tree_name, {})
        _require(tree.get("verified") is True, f"{tree_name} integrity was not verified")
        hashes = tree.get("member_hashes")
        _require(isinstance(hashes, dict), f"{tree_name} member hashes missing")
        if tree_name == "baseline":
            _require(hashes == source_hashes, "baseline build changed frozen source members")
            _require(tree.get("changed_members") == [], "baseline build reports changes")
        else:
            changed = set(tree.get("changed_members", []))
            _require(changed == set(EXPECTED_REPLACEMENTS), "variant changed members must be exactly three approved figures")
            _require(tree.get("non_replaced_members_unchanged") == len(source_hashes) - 3, "wrong unchanged-member count")
            for member, expected_hash in source_hashes.items():
                if member not in EXPECTED_REPLACEMENTS:
                    _require(hashes.get(member) == expected_hash, f"non-replaced member changed: {member}")
            for member in source_hashes:
                if member.lower().endswith((".tex", ".bib", ".sty")):
                    _require(hashes.get(member) == source_hashes[member], f"manuscript source changed: {member}")


def _source_member_hashes(path: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    with zipfile.ZipFile(path) as archive:
        _require(archive.testzip() is None, "source ZIP CRC validation failed")
        for info in archive.infolist():
            if not info.is_dir():
                _require(info.filename not in hashes, f"duplicate ZIP member: {info.filename}")
                hashes[info.filename] = hashlib.sha256(archive.read(info)).hexdigest()
    _require("main.tex" in hashes, "source ZIP lacks main.tex")
    return hashes


def _gate(name: str, path: Path, validator: Any) -> dict[str, Any]:
    if not path.is_file():
        return {"name": name, "status": "missing", "path": path.as_posix()}
    detail = validator(path)
    return {"name": name, "status": "passed", "path": path.as_posix(), "detail": detail}


def _validate_mnist(root: Path, path: Path) -> dict[str, Any]:
    provenance = _load_json(path)
    _require(provenance.get("status") == "complete", "MNIST variant incomplete")
    gate = provenance.get("config_diff_gate", {})
    _require(gate.get("status") == "passed" and gate.get("allow_emd_fallback") is False, "MNIST config gate failed")
    _require(gate.get("evaluation_contract", {}).get("objective_solver") == "emd", "MNIST evaluation is not exact EMD")
    authority_cfg = root / "configs/mnist_fixed_vs_free_formal_1024.yaml"
    variant_cfg = path.parent / "resolved_config.yaml"
    validate_config_diff(_load_yaml(authority_cfg), _load_yaml(variant_cfg), solver_path="free_support.solver")
    audit = _load_json(path.parent / "solver_audit.json")
    validate_sinkhorn_audit(audit, update_calls=102400, diagnostic_calls=103424, exact_emd_calls=1024, method="sinkhorn")
    render = _load_json(path.parent / "fixed_vs_free_round_snapshots_render_manifest.json")
    evidence = render.get("evidence_validation", {})
    _require(evidence.get("status") == "passed" and evidence.get("baseline_preservation") == "passed", "MNIST render evidence failed")
    _require(evidence.get("exact_emd_evaluation_calls") == 1024, "MNIST render exact EMD count mismatch")
    _require_embedded_artifacts(
        root,
        provenance,
        "MNIST provenance artifacts",
        record_root=path.parent,
    )
    compositor = _load_json(path.parent / "fixed_vs_free_round_snapshots_solver_only_manifest.json")
    _require(compositor.get("validation", {}).get("outside_allowed_rectangles_pixels") == 0, "MNIST compositor changed frozen regions")
    _require(compositor.get("variant", {}).get("render_manifest", {}).get("validated") is True, "MNIST compositor used unvalidated render")
    _require_embedded_artifacts(root, compositor, "MNIST compositor artifacts")
    return {"sinkhorn_calls": 205824, "exact_emd_calls": 1024}


def _validate_figure3(root: Path, path: Path) -> dict[str, Any]:
    manifest = _load_json(path)
    _require(manifest.get("status") == "complete" and manifest.get("claim_tier") == "reproduction-variant", "Figure 3 variant incomplete")
    jobs = manifest.get("jobs")
    _require(isinstance(jobs, list) and len(jobs) == 10, "Figure 3 must contain exactly ten seed/phase jobs")
    assert isinstance(jobs, list)
    pairs: set[tuple[int, str]] = set()
    for job in jobs:
        _require(job.get("status") == "validated", "Figure 3 contains an unvalidated job")
        validation = job.get("validation", {})
        rounds = validation.get("completed_rounds")
        _require(isinstance(rounds, int), "Figure 3 completed rounds missing")
        expected = rounds * 1024
        validate_sinkhorn_audit(validation.get("audit", {}), update_calls=expected, diagnostic_calls=expected, exact_emd_calls=expected, method="sinkhorn")
        pairs.add((job.get("seed"), job.get("phase")))
        _require_record(root, {"path": validation.get("metrics"), "sha256": validation.get("metrics_sha256")}, "Figure 3 job metrics")
        _require_record(root, {"path": validation.get("source_metrics"), "sha256": validation.get("source_metrics_sha256")}, "Figure 3 source metrics")
    expected_pairs = {(seed, phase) for seed in (3407, 3419, 3431, 3443, 3457) for phase in ("full", "timing")}
    _require(pairs == expected_pairs, "Figure 3 seed/phase matrix changed")
    paper = _load_json(root / "outputs/sinkhorn_paper_variant/figure3/sinkhorn_paper_figure3_manifest.json")
    _require(paper.get("status") == "complete" and paper.get("claim_tier") == "reproduction-variant", "Figure 3 paper compositor incomplete")
    diff = paper.get("inputs", {}).get("scientific_diff", {})
    _require(diff == {"base": "emd", "evaluation_objective_solver": "emd", "path": "baselines.ours_decentralized_free_support_itg.solver", "sinkhorn_reg": 0.05, "variant": "sinkhorn"}, "Figure 3 scientific diff changed")
    _require_embedded_artifacts(root, paper, "Figure 3 paper artifacts")
    return {"jobs": 10, "seed_phase_pairs": 10}


def _validate_sharp(root: Path, path: Path, scale: int) -> dict[str, Any]:
    manifest = _load_json(path)
    _require(manifest.get("status") == "complete" and manifest.get("scale") == scale, f"sharp-{scale} incomplete")
    _require(manifest.get("scientific_config_diff") == {
        "free.solver": {"authority": "emd", "variant": "sinkhorn"},
        "output_dir": {"authority": f"outputs/sharp_features_fixed_vs_free_formal_{scale}", "variant": f"outputs/sinkhorn_paper_variant/sharp/{scale}"},
    }, f"sharp-{scale} scientific config diff changed")
    evaluation = manifest.get("evaluation_contract", {})
    _require(evaluation.get("objective_solver") == "emd2" and evaluation.get("exact_discrete_measures") is True, f"sharp-{scale} objective is not exact EMD2")
    _require_embedded_artifacts(root, manifest.get("authority_bindings"), f"sharp-{scale} authority")
    outputs = manifest.get("outputs", {})
    for key in ("metrics", "pdf", "png", "resolved_config", "latex_overlay"):
        _require_record(root, {"path": outputs.get(key), "sha256": outputs.get(f"{key}_sha256")}, f"sharp-{scale} {key}")
    authority_cfg = root / f"configs/sharp_features_fixed_vs_free_formal_{scale}.yaml"
    variant_cfg = _resolve(root, outputs["resolved_config"])
    validate_config_diff(_load_yaml(authority_cfg), _load_yaml(variant_cfg), solver_path="free.solver")
    metrics = _load_json(_resolve(root, outputs["metrics"]))
    authority_metrics_path = _require_record(
        root, manifest["authority_bindings"]["metrics"], f"sharp-{scale} authority metrics"
    )
    authority_metrics = _load_json(authority_metrics_path)
    bindings = manifest.get("authority_bindings", {})
    for method_name in ("fixed", "centralized"):
        def payload_for(source: Mapping[str, Any]) -> dict[str, Any]:
            return {
                "method": source.get("methods", {}).get(method_name),
                "artifacts": {
                    key: value
                    for key, value in source.get("artifacts", {}).items()
                    if key.startswith(f"{method_name}_")
                },
                "figure_artifacts": {
                    key: value
                    for key, value in source.get("figure_artifacts", {}).items()
                    if key.startswith(f"{method_name}_")
                },
            }

        expected_payload_hash = bindings.get(f"{method_name}_payload_sha256")
        _require(
            _canonical_sha256(payload_for(authority_metrics)) == expected_payload_hash,
            f"sharp-{scale} {method_name} authority binding mismatch",
        )
        _require(
            _canonical_sha256(payload_for(metrics)) == expected_payload_hash,
            f"sharp-{scale} {method_name} baseline payload changed",
        )
    audit = metrics.get("methods", {}).get("free", {}).get("solver_audit", {})
    expected_scope = scale * 20
    validate_sinkhorn_audit(audit, update_calls=expected_scope, diagnostic_calls=expected_scope, exact_emd_calls=0, method="sinkhorn_epsilon_scaling")
    objective = metrics.get("methods", {}).get("free", {}).get("objective", {})
    evaluator = objective.get("evaluator", {})
    _require(evaluator.get("objective_solver") == "emd2" and evaluator.get("exact_discrete_measures") is True, f"sharp-{scale} metrics evaluator changed")
    _require(objective.get("train_emd_call_count") == scale and objective.get("eval_emd_call_count") == scale, f"sharp-{scale} exact EMD2 call counts changed")
    return {"scale": scale, "sinkhorn_calls": 2 * expected_scope, "exact_emd2_calls": 2 * scale}


def _validate_sharp_compositor(root: Path, path: Path) -> dict[str, Any]:
    manifest = _load_json(path)
    _require(manifest.get("status") == "complete", "sharp strict compositor incomplete")
    serialized = json.dumps(manifest, sort_keys=True).lower()
    _require("decentralized" in serialized and "free" in serialized, "sharp compositor lacks free-support scope contract")
    _require("never" in serialized or "unchanged" in serialized or "preserv" in serialized, "sharp compositor lacks frozen-baseline preservation contract")
    _require_embedded_artifacts(root, manifest, "sharp compositor artifacts")
    return {"strict_compositor": True}


def _validate_builder(root: Path, path: Path, source_hashes: Mapping[str, str]) -> dict[str, Any]:
    payload = _load_json(path)
    validate_builder_integrity(payload, source_hashes)
    artifact_count = _require_embedded_artifacts(root, payload, "final builder artifacts")
    return {"changed_members": 3, "hashed_artifacts": artifact_count}


def validate(
    root: Path = PROJECT_ROOT,
    *,
    index_path: str = "outputs/paper_agents_1024/RESULTS_INDEX.json",
    source_zip: str = "Decentralized_Free_Support_Wasserstein_Barycenter.zip",
    replacement_manifest: str = "configs/sinkhorn_manuscript_replacements.json",
    builder_manifest: str = "output/pdf/sinkhorn_solver_variant/manifest.json",
) -> dict[str, Any]:
    root = root.resolve()
    gates: list[dict[str, Any]] = []
    source_path = _resolve(root, source_zip)
    _require(source_path.is_file(), "frozen manuscript source ZIP is missing")
    _require(_sha256(source_path) == SOURCE_ZIP_SHA256, "frozen manuscript source ZIP SHA256 mismatch")
    source_hashes = _source_member_hashes(source_path)
    gates.append({"name": "frozen_source_zip", "status": "passed", "members": len(source_hashes)})

    index_file = _resolve(root, index_path)
    _require(index_file.is_file() and _sha256(index_file) == RESULTS_INDEX_SHA256, "RESULTS_INDEX authority SHA256 mismatch")
    index = _load_json(index_file)
    for figure in ("figure3", "figure4", "figure6"):
        _require(index.get("figures", {}).get(figure, {}).get("overall_status") == "complete", f"authority {figure} is not complete")
    authority_detail = _validate_consumed_index(root, index)
    gates.append({"name": "results_index_authority", "status": "passed", **authority_detail})

    gates.append(_gate("mnist_variant_and_strict_compositor", root / "outputs/sinkhorn_paper_variant/mnist/provenance.json", lambda p: _validate_mnist(root, p)))
    gates.append(_gate("figure3_variant_and_strict_compositor", root / "outputs/sinkhorn_solver_variant/figure3/manifest.json", lambda p: _validate_figure3(root, p)))
    for scale in (10, 1024):
        gates.append(_gate(f"sharp_{scale}_variant", root / f"outputs/sinkhorn_paper_variant/sharp/{scale}/sharp_sinkhorn_free_manifest.json", lambda p, scale=scale: _validate_sharp(root, p, scale)))
    sharp_compositor_path = root / "outputs/sinkhorn_paper_variant/sharp/sharp_features_fixed_vs_free_10_vs_1024_manifest.json"
    gates.append(_gate("sharp_strict_compositor", sharp_compositor_path, lambda p: _validate_sharp_compositor(root, p)))

    compositor_ready = all(gate["status"] == "passed" for gate in gates if gate["name"] in {
        "mnist_variant_and_strict_compositor", "figure3_variant_and_strict_compositor", "sharp_10_variant", "sharp_1024_variant", "sharp_strict_compositor"
    })
    replacement_path = _resolve(root, replacement_manifest)
    if compositor_ready:
        if not replacement_path.is_file():
            gates.append({"name": "exact_three_figure_replacements", "status": "missing", "path": replacement_path.as_posix()})
        else:
            replacement_complete, replacement_count = _replacement_progress(_load_json(replacement_path))
            if replacement_complete:
                validate_replacement_manifest(_load_json(replacement_path))
                gates.append({"name": "exact_three_figure_replacements", "status": "passed", "path": replacement_path.as_posix(), "detail": {"replacement_count": 3}})
            else:
                gates.append({"name": "exact_three_figure_replacements", "status": "missing", "path": replacement_path.as_posix(), "reason": "replacement manifest is not yet final", "detail": {"replacement_count": replacement_count}})
    else:
        gates.append({"name": "exact_three_figure_replacements", "status": "missing", "path": replacement_path.as_posix(), "reason": "upstream figure evidence is incomplete; replacement manifest is not yet final"})

    replacements_ready = gates[-1]["status"] == "passed"
    builder_path = _resolve(root, builder_manifest)
    if replacements_ready:
        gates.append(_gate("final_pdf_source_integrity", builder_path, lambda p: _validate_builder(root, p, source_hashes)))
    else:
        gates.append({"name": "final_pdf_source_integrity", "status": "missing", "path": builder_path.as_posix(), "reason": "exact replacement set is not yet validated"})

    missing = [gate["name"] for gate in gates if gate["status"] == "missing"]
    return {
        "status": "complete" if not missing else "incomplete",
        "claim_tier": "reproduction-variant",
        "source_text_frozen": True,
        "approved_changed_members": sorted(EXPECTED_REPLACEMENTS),
        "gates": gates,
        "missing_gates": missing,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the strict Sinkhorn-only manuscript variant evidence.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    try:
        report = validate(args.root)
    except EvidenceValidationError as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
