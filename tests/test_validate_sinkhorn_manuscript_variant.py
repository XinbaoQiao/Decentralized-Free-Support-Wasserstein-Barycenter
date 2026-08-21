from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "validate_sinkhorn_manuscript_variant.py"
SPEC = importlib.util.spec_from_file_location("validate_sinkhorn_manuscript_variant", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

EXPECTED_REPLACEMENTS = MODULE.EXPECTED_REPLACEMENTS
SOURCE_ZIP_SHA256 = MODULE.SOURCE_ZIP_SHA256
EvidenceValidationError = MODULE.EvidenceValidationError
validate_builder_integrity = MODULE.validate_builder_integrity
validate_config_diff = MODULE.validate_config_diff
validate_replacement_manifest = MODULE.validate_replacement_manifest
validate_sinkhorn_audit = MODULE.validate_sinkhorn_audit


def _audit() -> dict[str, object]:
    def scope(sinkhorn: int, emd: int = 0) -> dict[str, object]:
        return {
            "sinkhorn_calls": sinkhorn,
            "sinkhorn_converged": sinkhorn,
            "sinkhorn_not_converged": 0,
            "emd_fallbacks": 0,
            "solver_requested": {"emd": emd, "sinkhorn": sinkhorn},
            "effective_solver": {"emd": emd, "sinkhorn": sinkhorn},
        }

    return {
        "sinkhorn_calls": 14,
        "sinkhorn_converged": 14,
        "sinkhorn_not_converged": 0,
        "emd_fallbacks": 0,
        "fallback_count": 0,
        "solver_requested": {"emd": 3, "sinkhorn": 14},
        "effective_solver": {"emd": 3, "sinkhorn": 14},
        "scopes": {
            "update_local_ot": scope(6),
            "round_diagnostic": scope(8),
            "exact_emd_evaluation": scope(0, 3),
            "unspecified": scope(0),
        },
        "numeric_contract": {
            "method": "sinkhorn",
            "dtype": "float64",
            "cost_metric": "sqeuclidean",
            "cost_scaling": "none",
            "numItermax": 1000,
            "stopThr": 1e-9,
            "marginal_tol": 1e-6,
        },
    }


def test_sinkhorn_audit_requires_exact_counts_convergence_and_exact_emd() -> None:
    validate_sinkhorn_audit(_audit(), update_calls=6, diagnostic_calls=8, exact_emd_calls=3, method="sinkhorn")
    for path, value in (
        (("sinkhorn_calls",), 13),
        (("sinkhorn_not_converged",), 1),
        (("emd_fallbacks",), 1),
        (("scopes", "exact_emd_evaluation", "solver_requested"), {"emd": 2, "sinkhorn": 0}),
    ):
        tampered = copy.deepcopy(_audit())
        cursor = tampered
        for key in path[:-1]:
            cursor = cursor[key]  # type: ignore[index,assignment]
        cursor[path[-1]] = value  # type: ignore[index]
        with pytest.raises(EvidenceValidationError):
            validate_sinkhorn_audit(tampered, update_calls=6, diagnostic_calls=8, exact_emd_calls=3, method="sinkhorn")


def test_config_diff_allows_only_solver_and_output_dir() -> None:
    authority = {"free": {"solver": "emd", "eta": 0.2}, "output_dir": "old"}
    variant = {"free": {"solver": "sinkhorn", "eta": 0.2}, "output_dir": "new"}
    validate_config_diff(authority, variant, solver_path="free.solver")
    variant["free"]["eta"] = 0.3
    with pytest.raises(EvidenceValidationError, match="unexpected config changes"):
        validate_config_diff(authority, variant, solver_path="free.solver")


def test_replacement_manifest_is_exactly_three_approved_figures() -> None:
    payload = {"schema_version": 1, "replacements": [
        {"member": member, "source": source} for member, source in EXPECTED_REPLACEMENTS.items()
    ]}
    validate_replacement_manifest(payload)
    complete, count = MODULE._replacement_progress(
        {"schema_version": 1, "replacements": payload["replacements"][:1]}
    )
    assert complete is False
    assert count == 1
    tampered = copy.deepcopy(payload)
    tampered["replacements"].append({"member": "main.tex", "source": "changed.tex"})
    with pytest.raises(EvidenceValidationError):
        validate_replacement_manifest(tampered)


def test_consumed_index_drift_fails_but_excluded_drift_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    consumed = tmp_path / "consumed.json"
    excluded = tmp_path / "excluded.json"
    consumed.write_text("frozen", encoding="utf-8")
    excluded.write_text("post-index", encoding="utf-8")
    monkeypatch.setattr(MODULE, "CONSUMED_INDEX_PATHS", ("consumed.json",))
    monkeypatch.setattr(
        MODULE, "EXCLUDED_NON_CONSUMED_INDEX_PATHS", ("excluded.json",)
    )
    index = {
        "records": [
            {
                "authoritative": True,
                "path": "consumed.json",
                "sha256": hashlib.sha256(b"frozen").hexdigest(),
            },
            {
                "authoritative": True,
                "path": "excluded.json",
                "sha256": "0" * 64,
            },
        ]
    }
    detail = MODULE._validate_consumed_index(tmp_path, index)
    assert detail["informational_warnings"][0]["classification"] == (
        "excluded_non_consumed_index_drift"
    )
    index["records"][0]["sha256"] = "0" * 64
    with pytest.raises(EvidenceValidationError, match="SHA256 mismatch"):
        MODULE._validate_consumed_index(tmp_path, index)


def test_builder_integrity_rejects_changed_tex_or_extra_member() -> None:
    source_hashes = {
        "main.tex": hashlib.sha256(b"source").hexdigest(),
        "refs.bib": hashlib.sha256(b"refs").hexdigest(),
        "style.sty": hashlib.sha256(b"style").hexdigest(),
        **{member: hashlib.sha256(member.encode()).hexdigest() for member in EXPECTED_REPLACEMENTS},
    }
    variant_hashes = dict(source_hashes)
    for member in EXPECTED_REPLACEMENTS:
        variant_hashes[member] = hashlib.sha256((member + " variant").encode()).hexdigest()
    payload = {
        "status": "complete",
        "claim_tier": "reproduction-variant",
        "source_archive": {"sha256": SOURCE_ZIP_SHA256, "member_hashes": source_hashes},
        "replacements": [{"member": member} for member in EXPECTED_REPLACEMENTS],
        "policy": {
            "source_text_frozen": True,
            "non_replaced_member_hashes_required_unchanged": True,
        },
        "build": {"executed": True},
        "artifacts": {"baseline_pdf": {}, "variant_pdf": {}},
        "integrity": {
            "baseline": {"verified": True, "changed_members": [], "member_hashes": source_hashes},
            "variant": {
                "verified": True,
                "changed_members": sorted(EXPECTED_REPLACEMENTS),
                "non_replaced_members_unchanged": len(source_hashes) - 3,
                "member_hashes": variant_hashes,
            },
        },
    }
    validate_builder_integrity(payload, source_hashes)
    changed_tex = copy.deepcopy(payload)
    changed_tex["integrity"]["variant"]["member_hashes"]["main.tex"] = "0" * 64
    with pytest.raises(EvidenceValidationError, match="non-replaced member changed"):
        validate_builder_integrity(changed_tex, source_hashes)
    extra = copy.deepcopy(payload)
    extra["integrity"]["variant"]["changed_members"].append("main.tex")
    with pytest.raises(EvidenceValidationError, match="exactly three"):
        validate_builder_integrity(extra, source_hashes)
