from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "build_sinkhorn_manuscript_variant.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "build_sinkhorn_manuscript_variant", SCRIPT_PATH
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _minimal_pdf(*, width: int = 200, height: int = 100) -> bytes:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
            "/Resources << >> /Contents 4 0 R >>"
        ).encode(),
        b"<< /Length 0 >>\nstream\n\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode())
        output.extend(obj)
        output.extend(b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n"
        ).encode()
    )
    return bytes(output)


def _write_fixture(
    tmp_path: Path,
    *,
    replacement_width: int = 200,
    replacement_member: str = "Figures/figure3.pdf",
) -> tuple[Path, Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    source_zip = tmp_path / "paper.zip"
    with zipfile.ZipFile(source_zip, "w") as archive:
        archive.writestr("main.tex", r"\documentclass{article}\begin{document}x\end{document}")
        archive.writestr("Sections/experiments.tex", "frozen experiment settings")
        archive.writestr("mybib.bib", "@article{frozen}")
        archive.writestr("Figures/figure3.pdf", _minimal_pdf())
    replacement = tmp_path / "replacement.pdf"
    replacement.write_bytes(
        _minimal_pdf(width=replacement_width) + b"% replacement artifact\n"
    )
    manifest = tmp_path / "replacements.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "replacements": [
                    {"member": replacement_member, "source": replacement.name}
                ],
            }
        ),
        encoding="utf-8",
    )
    return source_zip, replacement, manifest


def test_rejects_text_table_and_style_replacements(tmp_path):
    module = _load_module()
    for member in (
        "Sections/5_experiments.tex",
        "Sections/Appendices/table.tex",
        "mybib.bib",
        "iclr2026_conference.sty",
        "Figures/nested/figure.pdf",
    ):
        _, _, manifest = _write_fixture(tmp_path / member.replace("/", "_"), replacement_member=member)
        with pytest.raises(ValueError, match=r"Figures/\*\.pdf"):
            module.load_replacements(manifest, source_root=manifest.parent)


def test_rejects_zip_slip_before_extraction(tmp_path):
    module = _load_module()
    source_zip = tmp_path / "malicious.zip"
    with zipfile.ZipFile(source_zip, "w") as archive:
        archive.writestr("main.tex", "main")
        archive.writestr("../escaped.tex", "escape")
    with pytest.raises(ValueError, match="unsafe ZIP member"):
        module.inspect_source_archive(source_zip)


def test_rejects_replacement_page_size_mismatch(tmp_path):
    module = _load_module()
    source_zip, _, manifest = _write_fixture(tmp_path, replacement_width=201)
    source_hashes, _ = module.inspect_source_archive(source_zip)
    replacements = module.load_replacements(manifest, source_root=tmp_path)
    with pytest.raises(ValueError, match="page size/MediaBox mismatch"):
        module.validate_replacements(
            source_zip=source_zip,
            source_hashes=source_hashes,
            replacements=replacements,
            scratch_root=tmp_path / "scratch",
        )


def test_pdfinfo_page_size_parser_accepts_named_paper_suffix():
    module = _load_module()
    assert module._parse_number_list(
        "612 x 792 pts (letter)",
        expected=2,
        label="Page size",
    ) == (612.0, 792.0)


def test_validate_only_preserves_every_non_replaced_member(tmp_path):
    module = _load_module()
    source_zip, replacement, replacement_manifest = _write_fixture(tmp_path)
    result = module.build_manuscript_variant(
        source_zip=source_zip,
        replacement_manifest=replacement_manifest,
        source_root=tmp_path,
        work_root=tmp_path / "work",
        output_dir=tmp_path / "output",
        mode="validate-only",
        engine="auto",
    )

    assert result["status"] == "validated_without_compilation"
    assert result["claim_tier"] == "reproduction-variant"
    assert result["build"]["executed"] is False
    assert result["integrity"]["baseline"]["changed_members"] == []
    assert result["integrity"]["variant"]["changed_members"] == ["Figures/figure3.pdf"]
    assert result["integrity"]["variant"]["non_replaced_members_unchanged"] == 3
    assert (
        result["integrity"]["variant"]["member_hashes"]["Figures/figure3.pdf"]
        == module._sha256(replacement)
    )
    persisted = json.loads((tmp_path / "output" / "manifest.json").read_text())
    assert persisted == result


def test_cli_dry_run_validates_without_extracting_or_compiling(tmp_path):
    source_zip, _, replacement_manifest = _write_fixture(tmp_path)
    work_root = PROJECT_ROOT / "tmp" / "pdfs" / f"unused-work-{tmp_path.name}"
    output_dir = PROJECT_ROOT / "output" / "pdf" / f"unused-output-{tmp_path.name}"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--source-zip",
            str(source_zip),
            "--replacement-manifest",
            str(replacement_manifest),
            "--source-root",
            str(tmp_path),
            "--work-root",
            str(work_root),
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["status"] == "dry_run_validated"
    assert payload["build"]["executed"] is False
    assert payload["replacements"][0]["member"] == "Figures/figure3.pdf"
    assert not work_root.exists()
    assert not output_dir.exists()


@pytest.mark.parametrize(
    ("option", "unsafe_path"),
    (
        ("--work-root", PROJECT_ROOT.parent),
        ("--work-root", PROJECT_ROOT / "src"),
        ("--output-dir", Path("/tmp")),
    ),
)
def test_cli_rejects_broad_or_out_of_policy_directories(
    tmp_path,
    option,
    unsafe_path,
):
    source_zip, _, replacement_manifest = _write_fixture(tmp_path)
    work_root = PROJECT_ROOT / "tmp" / "pdfs" / f"safe-work-{tmp_path.name}"
    output_dir = PROJECT_ROOT / "output" / "pdf" / f"safe-output-{tmp_path.name}"
    arguments = [
        sys.executable,
        str(SCRIPT_PATH),
        "--source-zip",
        str(source_zip),
        "--replacement-manifest",
        str(replacement_manifest),
        "--source-root",
        str(tmp_path),
        "--work-root",
        str(work_root),
        "--output-dir",
        str(output_dir),
        "--dry-run",
        "--force",
    ]
    arguments[arguments.index(option) + 1] = str(unsafe_path)

    completed = subprocess.run(
        arguments,
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 2
    assert "must be a non-root descendant" in completed.stderr


def test_force_guard_rejects_workspace_project_source_and_tmp():
    module = _load_module()
    for target in (PROJECT_ROOT.parent, PROJECT_ROOT / "src", Path("/tmp")):
        with pytest.raises(ValueError, match="broad directory"):
            module._guard_removal_target(
                target,
                allowed_parents=(Path("/"),),
                protected_paths=(),
            )


@pytest.mark.parametrize(
    ("work_name", "output_name"),
    (
        ("same", "same"),
        ("work", "work/output"),
        ("output/work", "output"),
    ),
)
def test_rejects_overlapping_work_and_output_directories(
    tmp_path,
    work_name,
    output_name,
):
    module = _load_module()
    source_zip, _, replacement_manifest = _write_fixture(tmp_path)

    with pytest.raises(ValueError, match="must be disjoint"):
        module.build_manuscript_variant(
            source_zip=source_zip,
            replacement_manifest=replacement_manifest,
            source_root=tmp_path,
            work_root=tmp_path / work_name,
            output_dir=tmp_path / output_name,
            mode="dry-run",
            engine="auto",
        )


def test_force_rejects_target_containing_frozen_inputs(tmp_path):
    module = _load_module()
    protected_root = tmp_path / "protected"
    source_zip, _, replacement_manifest = _write_fixture(protected_root)

    with pytest.raises(ValueError, match="containing protected input"):
        module.build_manuscript_variant(
            source_zip=source_zip,
            replacement_manifest=replacement_manifest,
            source_root=protected_root,
            work_root=protected_root,
            output_dir=tmp_path / "output",
            mode="validate-only",
            engine="auto",
            force=True,
            force_allowed_parents=(tmp_path,),
        )

    assert source_zip.is_file()
    assert replacement_manifest.is_file()


def test_force_requires_explicit_allowed_parent(tmp_path):
    module = _load_module()
    source_zip, _, replacement_manifest = _write_fixture(tmp_path)
    work_root = tmp_path / "work"
    output_dir = tmp_path / "output"
    work_root.mkdir()

    with pytest.raises(ValueError, match="non-root descendant"):
        module.build_manuscript_variant(
            source_zip=source_zip,
            replacement_manifest=replacement_manifest,
            source_root=tmp_path,
            work_root=work_root,
            output_dir=output_dir,
            mode="validate-only",
            engine="auto",
            force=True,
        )


def test_cli_accepts_project_local_calibration_and_final_targets(tmp_path):
    source_zip, _, replacement_manifest = _write_fixture(tmp_path)
    work_root = PROJECT_ROOT / "tmp" / "pdfs" / f"calibration-{tmp_path.name}"
    output_dir = PROJECT_ROOT / "output" / "pdf" / f"final-{tmp_path.name}"

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--source-zip",
            str(source_zip),
            "--replacement-manifest",
            str(replacement_manifest),
            "--source-root",
            str(tmp_path),
            "--work-root",
            str(work_root),
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["status"] == "dry_run_validated"
    assert not work_root.exists()
    assert not output_dir.exists()


def test_force_guard_accepts_project_local_calibration_and_final_targets(tmp_path):
    module = _load_module()
    work_root = PROJECT_ROOT / "tmp" / "pdfs" / f"calibration-{tmp_path.name}"
    output_dir = PROJECT_ROOT / "output" / "pdf" / f"final-{tmp_path.name}"

    module._guard_removal_target(
        work_root,
        allowed_parents=(PROJECT_ROOT / "tmp" / "pdfs",),
        protected_paths=(tmp_path / "source.zip",),
    )
    module._guard_removal_target(
        output_dir,
        allowed_parents=(PROJECT_ROOT / "output" / "pdf",),
        protected_paths=(tmp_path / "source.zip",),
    )


def test_cli_rejects_symlink_boundary(tmp_path):
    source_zip, _, replacement_manifest = _write_fixture(tmp_path)
    link = PROJECT_ROOT / "tmp" / "pdfs" / f"link-{tmp_path.name}"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(tmp_path, target_is_directory=True)
    try:
        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--source-zip",
                str(source_zip),
                "--replacement-manifest",
                str(replacement_manifest),
                "--source-root",
                str(tmp_path),
                "--work-root",
                str(link / "work"),
                "--output-dir",
                str(PROJECT_ROOT / "output" / "pdf" / f"safe-{tmp_path.name}"),
                "--dry-run",
            ],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
    finally:
        link.unlink()

    assert completed.returncode == 2
    assert "symbolic-link boundary" in completed.stderr
