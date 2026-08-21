from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "compose_mnist_sinkhorn_figure.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("compose_mnist_sinkhorn_figure", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def compositor():
    return _load_module()


def _tools_available() -> bool:
    return all(shutil.which(name) for name in ("pdfinfo", "mutool", "pdftoppm"))


def test_crop_rectangles_are_confined_to_free_support_group(compositor) -> None:
    rects = compositor.FREE_SUPPORT_RECTS
    assert [rect.name for rect in rects] == ["round_0", "round_1", "round_3", "round_5"]
    assert all(rect.left >= 846.0 for rect in rects)
    assert all(rect.right <= compositor.PAGE_WIDTH_BP for rect in rects)
    assert all(0.0 <= rect.bottom < rect.top <= compositor.PAGE_HEIGHT_BP for rect in rects)
    assert max(rect.top for rect in rects) < 398.0


@pytest.mark.skipif(not _tools_available(), reason="Poppler and MuPDF are required")
def test_same_source_reconstruction_is_region_confined(tmp_path: Path, compositor) -> None:
    authority = compositor.AUTHORITY_PDF
    output = tmp_path / "same_source.pdf"
    payload = compositor.compose(
        authority=authority,
        variant=authority,
        output=output,
        manifest=tmp_path / "manifest.json",
        preview=tmp_path / "preview.png",
        allow_same_source_fixture=True,
    )
    validation = payload["validation"]
    assert validation["same_source_fixture"] is True
    assert validation["outside_allowed_rectangles_pixels"] == 0
    assert validation["changed_pixels"] <= compositor.SAME_SOURCE_MAX_CHANGED_PIXELS
    bbox = validation["difference_bbox_pixels"]
    assert bbox is None or bbox[2] - bbox[0] <= 2
    assert compositor._page_geometry(output) == (
        1,
        compositor.PAGE_WIDTH_BP,
        compositor.PAGE_HEIGHT_BP,
    )


def test_same_source_requires_explicit_test_interface(tmp_path: Path, compositor) -> None:
    with pytest.raises(ValueError, match="test-only"):
        compositor.compose(
            authority=compositor.AUTHORITY_PDF,
            variant=compositor.AUTHORITY_PDF,
            output=tmp_path / "forbidden.pdf",
            manifest=tmp_path / "manifest.json",
            preview=tmp_path / "preview.png",
        )


@pytest.mark.skipif(not _tools_available(), reason="Poppler and MuPDF are required")
def test_formal_variant_changes_only_free_support_rectangles(
    tmp_path: Path, compositor
) -> None:
    output = tmp_path / "formal.pdf"
    payload = compositor.compose(
        authority=compositor.AUTHORITY_PDF,
        variant=compositor.VARIANT_PDF,
        output=output,
        manifest=tmp_path / "manifest.json",
        preview=tmp_path / "preview.png",
    )
    validation = payload["validation"]
    assert validation["same_source_fixture"] is False
    assert validation["changed_pixels"] > 0
    assert validation["outside_allowed_rectangles_pixels"] == 0
    assert payload["authority"]["sha256"] == compositor.AUTHORITY_SHA256
    assert payload["variant"]["render_manifest"]["validated"] is True


def test_arbitrary_same_size_pdf_without_companion_manifest_is_rejected(
    tmp_path: Path, compositor
) -> None:
    arbitrary = tmp_path / "arbitrary.pdf"
    shutil.copyfile(compositor.VARIANT_PDF, arbitrary)
    with pytest.raises(FileNotFoundError):
        compositor.compose(
            authority=compositor.AUTHORITY_PDF,
            variant=arbitrary,
            output=tmp_path / "output.pdf",
            manifest=tmp_path / "manifest.json",
            preview=tmp_path / "preview.png",
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda payload: payload["renderer"].update(sha256="0" * 64), "renderer source hash"),
        (lambda payload: payload["inputs"]["metrics"].update(sha256="0" * 64), "metrics hash"),
        (lambda payload: payload["outputs"]["pdf"].update(sha256="0" * 64), "pdf output hash"),
        (
            lambda payload: payload["parameters"].update(cmap="viridis"),
            "frozen paper render",
        ),
        (
            lambda payload: payload["evidence_validation"].update(fallback_count=1),
            "semantic evidence",
        ),
    ],
)
def test_tampered_render_manifest_is_rejected(
    tmp_path: Path, compositor, mutation, message: str
) -> None:
    payload = json.loads(compositor.VARIANT_RENDER_MANIFEST.read_text(encoding="utf-8"))
    mutation(payload)
    manifest = tmp_path / "tampered.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        compositor._validate_formal_render_manifest(
            variant=compositor.VARIANT_PDF,
            render_manifest=manifest,
        )


def _copy_formal_evidence(tmp_path: Path, compositor) -> Path:
    output_dir = tmp_path / "formal_evidence"
    (output_dir / "round_data").mkdir(parents=True)
    for relative in ("metrics.json", "provenance.json", "solver_audit.json"):
        shutil.copyfile(compositor.VARIANT_PDF.parent / relative, output_dir / relative)
    shutil.copyfile(
        compositor.VARIANT_PDF.parent / "round_data" / "manifest.json",
        output_dir / "round_data" / "manifest.json",
    )
    return output_dir


def test_renderer_accepts_explicit_tau_001_evidence(tmp_path: Path, compositor) -> None:
    output_dir = _copy_formal_evidence(tmp_path, compositor)
    scientific_change = {
        "free_support.solver": {"authority": "emd", "variant": "sinkhorn"},
        "free_support.sinkhorn_reg": {"authority": 0.05, "variant": 0.01},
        "evaluation.sinkhorn_reg": {"authority": 0.05, "variant": 0.01},
    }
    metrics_path = output_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["sinkhorn_solver_only_variant"]["scientific_change"] = scientific_change
    metrics["sinkhorn_solver_only_variant"]["sinkhorn_reg"] = 0.01
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    provenance_path = output_dir / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    config_gate = provenance["config_diff_gate"]
    config_gate["scientific_change"] = scientific_change
    config_gate["evaluation_contract"]["sinkhorn_reg"] = 0.01
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")

    renderer = compositor._load_renderer_module()
    evidence = renderer._validate_sinkhorn_evidence(
        output_dir,
        expected_sinkhorn_reg=0.01,
    )
    assert evidence["sinkhorn_reg"] == 0.01
    assert evidence["scientific_change"] == scientific_change

    with pytest.raises(ValueError, match="scientific change"):
        renderer._validate_sinkhorn_evidence(output_dir)


@pytest.mark.parametrize(
    ("target", "mutation", "message"),
    [
        (
            "provenance.json",
            lambda payload: payload["config_diff_gate"]["scientific_change"].update(
                {"free_support.solver": {"authority": "emd", "variant": "emd"}}
            ),
            "scientific change",
        ),
        (
            "provenance.json",
            lambda payload: payload["baseline_preservation"].update(status="failed"),
            "baseline preservation",
        ),
        (
            "solver_audit.json",
            lambda payload: payload.update(fallback_count=1),
            "fallback_count",
        ),
        (
            "solver_audit.json",
            lambda payload: payload.update(nonconverged_count=1),
            "nonconverged_count",
        ),
        (
            "solver_audit.json",
            lambda payload: payload["scopes"]["exact_emd_evaluation"]["effective_solver"].update(
                emd=1023
            ),
            "exact_emd_evaluation effective solvers",
        ),
    ],
)
def test_renderer_rejects_forged_or_failed_experiment_evidence(
    tmp_path: Path,
    compositor,
    target: str,
    mutation,
    message: str,
) -> None:
    output_dir = _copy_formal_evidence(tmp_path, compositor)
    target_path = output_dir / target
    payload = json.loads(target_path.read_text(encoding="utf-8"))
    mutation(payload)
    target_path.write_text(json.dumps(payload), encoding="utf-8")
    renderer = compositor._load_renderer_module()
    with pytest.raises(ValueError, match=message):
        renderer._validate_sinkhorn_evidence(output_dir)
