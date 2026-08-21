from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from types import ModuleType
from typing import Any

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def module() -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "compose_sharp_sinkhorn_agent_count_figure.py"
    spec = importlib.util.spec_from_file_location(
        "compose_sharp_sinkhorn_agent_count_figure",
        path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tex_keeps_authority_as_base_and_overlays_only_free_plot_body(module):
    paths = {
        "authority_10": Path("authority-10.pdf"),
        "authority_1024": Path("authority-1024.pdf"),
        "variant_10": Path("variant-10.pdf"),
        "variant_1024": Path("variant-1024.pdf"),
    }
    tex = module.render_tex(**paths)
    assert tex.count("authority-10.pdf") == 1
    assert tex.count("authority-1024.pdf") == 1
    assert tex.count("variant-10.pdf") == 1
    assert tex.count("variant-1024.pdf") == 1
    assert tex.count("trim=176.0bp 22.0bp 176.0bp 59.0bp,clip") == 2
    assert "10\\\\Agents" in tex
    assert "1024\\\\Agents" in tex


def test_rejects_wrong_single_scale_page_size(module):
    authority = (
        PROJECT_ROOT
        / "outputs"
        / "sharp_features_agent_count_comparison_formal"
        / "sharp_features_fixed_vs_free_10_vs_1024.pdf"
    )
    with pytest.raises(module.CompositionContractError, match="page size"):
        module._require_page(
            authority,
            expected_size=module.EXPECTED_SINGLE_PAGE_SIZE,
        )


def test_same_source_fixture_compiles_to_exact_authority_mediabox(module, tmp_path):
    authority_10 = (
        PROJECT_ROOT
        / "outputs"
        / "sharp_features_fixed_vs_free_formal_10"
        / "sharp_features_fixed_vs_free.pdf"
    )
    authority_1024 = (
        PROJECT_ROOT
        / "outputs"
        / "sharp_features_fixed_vs_free_formal_1024"
        / "sharp_features_fixed_vs_free.pdf"
    )
    target = (
        PROJECT_ROOT
        / "outputs"
        / "sharp_features_agent_count_comparison_formal"
        / "sharp_features_fixed_vs_free_10_vs_1024.pdf"
    )
    variant_10 = tmp_path / "10.pdf"
    variant_1024 = tmp_path / "1024.pdf"
    shutil.copyfile(authority_10, variant_10)
    shutil.copyfile(authority_1024, variant_1024)

    output_dir = tmp_path / "output"
    manifest = module.compose(
        authority_10=authority_10,
        authority_1024=authority_1024,
        variant_10=variant_10,
        variant_1024=variant_1024,
        target_authority=target,
        output_dir=output_dir,
        _allow_same_source_fixture=True,
    )
    assert manifest["validation"]["output_mediabox_matches_zip_authority"] is True
    assert manifest["outputs"]["pdf"]["page_size_pt"] == [595.663, 380.631]
    assert (output_dir / f"{module.OUTPUT_STEM}.png").is_file()

    baseline_prefix = tmp_path / "baseline"
    generated_prefix = tmp_path / "generated"
    for source, prefix in (
        (target, baseline_prefix),
        (output_dir / f"{module.OUTPUT_STEM}.pdf", generated_prefix),
    ):
        subprocess.run(
            ["pdftoppm", "-png", "-r", "144", "-singlefile", str(source), str(prefix)],
            check=True,
            capture_output=True,
        )
    comparison = subprocess.run(
        [
            "compare",
            "-metric",
            "AE",
            str(baseline_prefix.with_suffix(".png")),
            str(generated_prefix.with_suffix(".png")),
            "null:",
        ],
        capture_output=True,
        text=True,
    )
    # Re-overlaying identical vector content can alter a narrow antialiased
    # clip boundary, but the same-source reconstruction must remain visually
    # equivalent to the paper authority.
    assert int(comparison.stderr.strip()) < 3000


def _scale10_metrics(module: ModuleType) -> dict[str, Any]:
    return json.loads(
        (
            module.DEFAULT_VARIANT_ROOT
            / "10"
            / "sharp_features_fixed_vs_free_metrics.json"
        ).read_text(encoding="utf-8")
    )


def test_scale10_formal_variant_evidence_is_strict(module):
    index = module._read_json(module.AUTHORITY_INDEX)
    evidence = module._validate_variant_artifact(
        scale=10,
        variant_pdf=module.DEFAULT_VARIANT_10,
        index=index,
    )
    assert evidence["sinkhorn_audit"] == {
        "expected_per_scope": 200,
        "expected_total": 400,
    }
    assert evidence["objective_evaluator"] == "exact_discrete_emd2"


def test_rejects_arbitrary_same_size_variant_pdf(module, tmp_path):
    arbitrary = tmp_path / "sharp_features_fixed_vs_free.pdf"
    shutil.copyfile(module.DEFAULT_AUTHORITY_10, arbitrary)
    with pytest.raises(module.CompositionContractError, match="formal output path"):
        module._validate_variant_artifact(
            scale=10,
            variant_pdf=arbitrary,
            index=module._read_json(module.AUTHORITY_INDEX),
        )


@pytest.mark.parametrize(
    ("scope", "field", "value"),
    [
        ("update_local_ot", "solver_requested", {"emd": 0, "sinkhorn": 199}),
        ("round_diagnostic", "effective_solver", {"emd": 0, "sinkhorn": 199}),
        ("update_local_ot", "sinkhorn_converged", 199),
        ("round_diagnostic", "nonconverged_count", 1),
        ("unspecified", "sinkhorn_calls", 1),
        ("exact_emd_evaluation", "effective_solver", {"emd": 1, "sinkhorn": 0}),
    ],
)
def test_rejects_tampered_scope_counts(module, scope, field, value):
    metrics = _scale10_metrics(module)
    audit = metrics["methods"]["free"]["solver_audit"]
    audit["scopes"][scope][field] = value
    with pytest.raises(module.CompositionContractError):
        module._validate_sinkhorn_audit(audit, scale=10, rounds=20)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("free", "rounds"), 21),
        (("free", "sinkhorn_reg"), 0.1),
        (("line", "data_seed"), 99),
        (("graph", "seed"), 99),
        (("visualization", "display_rounds", "free"), 11),
        (("seed",), 99),
        (("centralized", "solver"), "sinkhorn"),
    ],
)
def test_rejects_non_solver_config_drift(module, path, value):
    authority = yaml.safe_load(
        (
            PROJECT_ROOT / "configs" / "sharp_features_fixed_vs_free_formal_10.yaml"
        ).read_text(encoding="utf-8")
    )
    variant = copy.deepcopy(authority)
    variant["free"]["solver"] = "sinkhorn"
    variant["output_dir"] = "outputs/sinkhorn_paper_variant/sharp/10"
    target = variant
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(module.CompositionContractError, match="config diff"):
        module._validate_solver_only_diff(authority, variant, scale=10)


def test_tau001_diff_accepts_only_reg_solver_and_isolated_output(module, tmp_path):
    authority = yaml.safe_load(
        (
            PROJECT_ROOT / "configs" / "sharp_features_fixed_vs_free_formal_10.yaml"
        ).read_text(encoding="utf-8")
    )
    variant_root = tmp_path / "sinkhorn_tau_001" / "sharp"
    variant = copy.deepcopy(authority)
    variant["free"]["solver"] = "sinkhorn"
    variant["free"]["sinkhorn_reg"] = 0.01
    variant["output_dir"] = str((variant_root / "10").resolve())
    assert module._validate_solver_only_diff(
        authority,
        variant,
        scale=10,
        variant_root=variant_root,
        sinkhorn_reg=0.01,
    )["free.sinkhorn_reg"] == {
        "authority": 0.05,
        "variant": 0.01,
    }
    with pytest.raises(module.CompositionContractError, match="config diff"):
        module._validate_solver_only_diff(
            authority,
            variant,
            scale=10,
            variant_root=variant_root,
            sinkhorn_reg=0.05,
        )


def test_tau001_regularization_metadata_separates_solver_and_evaluator(module):
    evaluation_contract = {
        "objective_solver": "emd2",
        "exact_discrete_measures": True,
        "compute_sinkhorn_objective": False,
        "sinkhorn_reg": 0.05,
        "sinkhorn_reg_status": "dormant",
    }
    manifest = {
        "variant_solver_sinkhorn_reg": 0.01,
        "evaluation_contract": copy.deepcopy(evaluation_contract),
    }
    provenance = copy.deepcopy(manifest)
    assert module._validate_regularization_metadata(
        manifest=manifest,
        provenance=provenance,
        sinkhorn_reg=0.01,
        scale=10,
    ) == evaluation_contract

    manifest["evaluation_contract"]["sinkhorn_reg"] = 0.01
    with pytest.raises(module.CompositionContractError, match="evaluation contract"):
        module._validate_regularization_metadata(
            manifest=manifest,
            provenance=provenance,
            sinkhorn_reg=0.01,
            scale=10,
        )


def test_legacy_tau005_regularization_metadata_remains_accepted(module):
    legacy = {
        "evaluation_contract": {
            "objective_solver": "emd2",
            "exact_discrete_measures": True,
            "sinkhorn_reg": 0.05,
        },
    }
    module._validate_regularization_metadata(
        manifest=legacy,
        provenance=legacy,
        sinkhorn_reg=0.05,
        scale=10,
    )


def test_rejects_non_exact_objective_evaluator(module):
    metrics = _scale10_metrics(module)
    metrics["methods"]["free"]["objective"]["evaluator"][
        "objective_solver"
    ] = "sinkhorn"
    with pytest.raises(module.CompositionContractError, match="exact EMD2"):
        module._validate_exact_emd2_evaluator(metrics, scale=10)

    metrics = _scale10_metrics(module)
    metrics["methods"]["free"]["objective"]["evaluator"]["sinkhorn_reg"] = 0.01
    with pytest.raises(module.CompositionContractError, match="exact EMD2"):
        module._validate_exact_emd2_evaluator(metrics, scale=10)


def test_rejects_terminal_nonconvergence(module):
    metrics = _scale10_metrics(module)
    audit = metrics["methods"]["free"]["solver_audit"]
    audit["specialized_adapter"]["terminal_nonconverged_calls"] = 1
    with pytest.raises(module.CompositionContractError, match="specialized adapter"):
        module._validate_sinkhorn_audit(audit, scale=10, rounds=20)


def test_rejects_bound_file_hash_tampering(module, tmp_path):
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"formal payload")
    with pytest.raises(module.CompositionContractError, match="SHA256"):
        module._require_bound_file(
            {
                "path": str(payload),
                "sha256": "0" * 64,
            },
            payload,
            label="fixture payload",
        )


def test_rejects_renderer_source_drift(module, tmp_path, monkeypatch):
    changed_renderer = tmp_path / "renderer.py"
    changed_renderer.write_text("# changed renderer\n", encoding="utf-8")
    monkeypatch.setattr(module, "RENDERER_SOURCE", changed_renderer)
    with pytest.raises(module.CompositionContractError, match="renderer source"):
        module._validate_source_code_bindings()


def test_rejects_compositor_source_drift(module, tmp_path, monkeypatch):
    changed_compositor = tmp_path / "compositor.py"
    changed_compositor.write_text(
        (
            'EXPECTED_COMPOSITOR_SOURCE_SHA256 = "'
            + module.EXPECTED_COMPOSITOR_SOURCE_SHA256
            + '"\n# changed compositor\n'
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "COMPOSITOR_SOURCE", changed_compositor)
    with pytest.raises(module.CompositionContractError, match="compositor source"):
        module._validate_source_code_bindings()


def test_cli_has_no_fixture_bypass_flag(module):
    completed = subprocess.run(
        ["python", str(module.COMPOSITOR_SOURCE), "--allow-same-source-fixture"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "unrecognized arguments" in completed.stderr
