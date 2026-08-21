#!/usr/bin/env python3
"""Compose a solver-only MNIST figure from frozen authority and variant PDFs.

The authority PDF remains the complete page background.  Only the image axes of
the four Free-support snapshots are clipped from the Sinkhorn variant and
overlaid.  Titles, group headings, support-size labels, round labels, separators,
and both fixed-support groups therefore remain authority content.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageChops


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUTHORITY_PDF = (
    PROJECT_ROOT
    / "outputs"
    / "mnist_fixed_vs_free_formal_1024"
    / "fixed_vs_free_round_snapshots.pdf"
)
VARIANT_PDF = (
    PROJECT_ROOT
    / "outputs"
    / "sinkhorn_paper_variant"
    / "mnist"
    / "fixed_vs_free_round_snapshots.pdf"
)
OUTPUT_PDF = (
    PROJECT_ROOT
    / "outputs"
    / "sinkhorn_paper_variant"
    / "mnist"
    / "fixed_vs_free_round_snapshots_solver_only.pdf"
)
VARIANT_RENDER_MANIFEST = VARIANT_PDF.with_name(
    f"{VARIANT_PDF.stem}_render_manifest.json"
)
RENDERER_PATH = PROJECT_ROOT / "scripts" / "render_mnist_round_snapshots.py"
LEGACY_RENDERER_SHA256 = {
    "60d910ad7a487c434bb80885e485ea7e1bb4b4c85452845c25bcf9c81fdc0b14",
}

AUTHORITY_SHA256 = "d0f78a62412f257e61fbfc3665545e0710b7110467ff05ff0ac870798af58678"
PAGE_WIDTH_BP = 1207.63
PAGE_HEIGHT_BP = 502.992
VALIDATION_DPI = 240
PIXELS_PER_BP = VALIDATION_DPI / 72.0
SAME_SOURCE_MAX_CHANGED_PIXELS = 2_000


@dataclass(frozen=True)
class CropRect:
    """A lower-left-origin PDF rectangle in PostScript points."""

    name: str
    left: float
    bottom: float
    right: float
    top: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.top - self.bottom

    def pixel_gate(self, *, padding: int = 2) -> tuple[int, int, int, int]:
        """Return a conservative top-left-origin 240 dpi pixel gate."""

        x0 = round(self.left * PIXELS_PER_BP) - padding
        x1 = round(self.right * PIXELS_PER_BP) + padding
        y0 = round((PAGE_HEIGHT_BP - self.top) * PIXELS_PER_BP) - padding
        y1 = round((PAGE_HEIGHT_BP - self.bottom) * PIXELS_PER_BP) + padding
        return x0, y0, x1, y1


# These are the exact four axes boxes emitted by the frozen Matplotlib renderer
# (including the thin axes border).  No heading or label lies inside them.
FREE_SUPPORT_RECTS: tuple[CropRect, ...] = (
    CropRect("round_0", 846.630919, 234.161933, 1009.163127, 396.694141),
    CropRect("round_1", 1042.573838, 234.161933, 1205.106046, 396.694141),
    CropRect("round_3", 846.630919, 10.537859, 1009.163127, 173.070067),
    CropRect("round_5", 1042.573838, 10.537859, 1205.106046, 173.070067),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_path(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _load_json_object(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _load_renderer_module():
    spec = importlib.util.spec_from_file_location("_mnist_evidence_renderer", RENDERER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load renderer source: {RENDERER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _resolve_bound_path(base: Path, relative: object, label: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError(f"{label} path must be a non-empty relative path")
    candidate = (base / relative).resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError as error:
        raise ValueError(f"{label} path escapes the formal variant directory") from error
    return candidate


def _validate_formal_render_manifest(
    *,
    variant: Path,
    render_manifest: Path,
    expected_sinkhorn_reg: float = 0.05,
) -> dict[str, object]:
    manifest = _load_json_object(render_manifest)
    if manifest.get("schema_version") != 1:
        raise ValueError("render manifest schema_version must be 1")
    if manifest.get("artifact_type") != "mnist_sinkhorn_round_snapshot_render":
        raise ValueError("render manifest artifact_type is invalid")

    renderer = manifest.get("renderer")
    if not isinstance(renderer, dict):
        raise ValueError("render manifest renderer binding is missing")
    expected_renderer_path = RENDERER_PATH.relative_to(PROJECT_ROOT).as_posix()
    if renderer.get("path") != expected_renderer_path:
        raise ValueError("render manifest renderer path is invalid")
    trusted_renderer_hashes = {_sha256(RENDERER_PATH), *LEGACY_RENDERER_SHA256}
    if renderer.get("sha256") not in trusted_renderer_hashes:
        raise ValueError("render manifest renderer source hash is stale or forged")

    variant_dir = variant.parent.resolve()
    expected_inputs = {
        "metrics": "metrics.json",
        "provenance": "provenance.json",
        "solver_audit": "solver_audit.json",
        "round_manifest": "round_data/manifest.json",
    }
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict) or set(inputs) != set(expected_inputs):
        raise ValueError("render manifest input bindings are incomplete")
    for label, expected_relative in expected_inputs.items():
        binding = inputs[label]
        if not isinstance(binding, dict) or binding.get("path") != expected_relative:
            raise ValueError(f"render manifest {label} path is invalid")
        bound_path = _resolve_bound_path(variant_dir, binding.get("path"), label)
        if not bound_path.is_file() or binding.get("sha256") != _sha256(bound_path):
            raise ValueError(f"render manifest {label} hash is stale or forged")

    expected_parameters = {
        "fixed_rounds": [0, 100, 1000, 5000],
        "free_rounds": [0, 1, 3, 5],
        "output_name": "fixed_vs_free_round_snapshots",
        "cmap": "gray_r",
        "dpi": 300,
    }
    if manifest.get("parameters") != expected_parameters:
        raise ValueError("render manifest parameters do not match the frozen paper render")

    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != {"pdf", "png"}:
        raise ValueError("render manifest output bindings are incomplete")
    expected_output_names = {
        "pdf": "fixed_vs_free_round_snapshots.pdf",
        "png": "fixed_vs_free_round_snapshots.png",
    }
    for label, expected_name in expected_output_names.items():
        binding = outputs[label]
        if not isinstance(binding, dict) or binding.get("path") != expected_name:
            raise ValueError(f"render manifest {label} output path is invalid")
        bound_path = _resolve_bound_path(variant_dir, binding.get("path"), label)
        if label == "pdf" and bound_path != variant.resolve():
            raise ValueError("render manifest PDF does not bind the requested variant")
        if not bound_path.is_file() or binding.get("sha256") != _sha256(bound_path):
            raise ValueError(f"render manifest {label} output hash is stale or forged")

    renderer_module = _load_renderer_module()
    validated = renderer_module._validate_sinkhorn_evidence(
        variant_dir,
        expected_sinkhorn_reg=expected_sinkhorn_reg,
    )
    if not isinstance(validated, dict):
        raise ValueError("formal variant is missing Sinkhorn evidence")
    normalized = {key: value for key, value in validated.items() if key != "paths"}
    if manifest.get("evidence_validation") != normalized:
        raise ValueError("render manifest semantic evidence summary is stale or forged")
    return manifest


def _run(command: Sequence[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command),
        cwd=cwd,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _require_tools() -> None:
    missing = [name for name in ("pdfinfo", "mutool", "pdftoppm") if shutil.which(name) is None]
    if missing:
        raise RuntimeError(f"Missing required PDF tools: {', '.join(missing)}")


def _page_geometry(path: Path) -> tuple[int, float, float]:
    completed = _run(("pdfinfo", str(path)))
    pages: int | None = None
    width: float | None = None
    height: float | None = None
    for line in completed.stdout.splitlines():
        if line.startswith("Pages:"):
            pages = int(line.split(":", 1)[1].strip())
        elif line.startswith("Page size:"):
            fields = line.split(":", 1)[1].strip().split()
            width = float(fields[0])
            height = float(fields[2])
    if pages is None or width is None or height is None:
        raise RuntimeError(f"Could not parse PDF geometry for {path}")
    return pages, width, height


def _validate_input(path: Path, *, authority: bool) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    pages, width, height = _page_geometry(path)
    if pages != 1:
        raise ValueError(f"{path} must contain exactly one page, got {pages}")
    if abs(width - PAGE_WIDTH_BP) > 0.001 or abs(height - PAGE_HEIGHT_BP) > 0.001:
        raise ValueError(
            f"{path} page size is {width} x {height} pt; "
            f"expected {PAGE_WIDTH_BP} x {PAGE_HEIGHT_BP} pt"
        )
    if authority:
        actual = _sha256(path)
        if actual != AUTHORITY_SHA256:
            raise ValueError(
                f"Authority SHA256 mismatch: expected {AUTHORITY_SHA256}, got {actual}"
            )


def _mutool_source() -> str:
    clips: list[str] = []
    for rect in FREE_SUPPORT_RECTS:
        clips.append(
            f'"q {rect.left:.6f} {rect.bottom:.6f} '
            f'{rect.width:.6f} {rect.height:.6f} re W n '
            '/SinkhornVariant Do Q\\n"'
        )
    clip_source = " +\n    ".join(clips)
    return f"""\
var authority = Document.openDocument(scriptArgs[0]);
var variant = Document.openDocument(scriptArgs[1]);
var output = scriptArgs[2];
var variantPage = variant.findPage(0);
var variantContents = variantPage.get("Contents");
if (!variantContents || !variantContents.isStream())
    throw new Error("Variant page must have one stream Contents object");
var formDictionary = authority.newDictionary();
formDictionary.put("Type", "XObject");
formDictionary.put("Subtype", "Form");
formDictionary.put("FormType", 1);
formDictionary.put("BBox", [0, 0, {PAGE_WIDTH_BP}, {PAGE_HEIGHT_BP}]);
formDictionary.put("Resources", authority.graftObject(variantPage.getInheritable("Resources")));
var variantForm = authority.addStream(variantContents.readStream(), formDictionary);
var authorityPage = authority.findPage(0);
var resources = authorityPage.getInheritable("Resources").resolve();
var xobjects = resources.get("XObject");
if (!xobjects) {{
    xobjects = authority.newDictionary();
    resources.put("XObject", xobjects);
}}
xobjects.put("SinkhornVariant", variantForm);
var overlaySource =
    {clip_source};
var overlayStream = authority.addStream(overlaySource);
var oldContents = authorityPage.get("Contents");
if (oldContents.isArray()) {{
    oldContents.push(overlayStream);
}} else {{
    var contentArray = authority.newArray();
    contentArray.push(oldContents);
    contentArray.push(overlayStream);
    authorityPage.put("Contents", contentArray);
}}
authority.save(output, "garbage,compress");
"""


def _render_png(pdf_path: Path, png_path: Path) -> None:
    prefix = png_path.with_suffix("")
    _run(
        (
            "pdftoppm",
            "-f",
            "1",
            "-singlefile",
            "-r",
            str(VALIDATION_DPI),
            "-png",
            str(pdf_path),
            str(prefix),
        )
    )


def _diff_statistics(
    authority_png: Path,
    output_png: Path,
) -> tuple[tuple[int, int, int, int] | None, int, int]:
    authority = Image.open(authority_png).convert("RGB")
    output = Image.open(output_png).convert("RGB")
    if authority.size != output.size:
        raise ValueError(f"Rendered image size mismatch: {authority.size} != {output.size}")
    diff = ImageChops.difference(authority, output)
    bbox = diff.getbbox()
    changed_pixels = 0
    outside_pixels = 0
    gates = tuple(rect.pixel_gate() for rect in FREE_SUPPORT_RECTS)
    if bbox is not None:
        diff_mask = diff.convert("L").point(lambda value: 255 if value else 0)
        changed_pixels = sum(1 for value in diff_mask.get_flattened_data() if value)
        pixels = diff_mask.load()
        if pixels is None:
            raise RuntimeError("Pillow did not expose rendered difference pixels")
        for y in range(diff_mask.height):
            for x in range(diff_mask.width):
                if pixels[x, y] and not any(
                    x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in gates
                ):
                    outside_pixels += 1
    return bbox, changed_pixels, outside_pixels


def compose(
    *,
    authority: Path,
    variant: Path,
    output: Path,
    manifest: Path,
    preview: Path,
    render_manifest: Path | None = None,
    allow_same_source_fixture: bool = False,
    sinkhorn_reg: float = 0.05,
) -> dict[str, object]:
    _require_tools()
    _validate_input(authority, authority=True)
    _validate_input(variant, authority=False)
    same_source = _sha256(authority) == _sha256(variant)
    validated_render_manifest: dict[str, object] | None = None
    resolved_render_manifest: Path | None = None
    if same_source:
        if not allow_same_source_fixture:
            raise ValueError(
                "Same-source reconstruction is test-only and requires "
                "allow_same_source_fixture=True"
            )
    else:
        resolved_render_manifest = (
            render_manifest.resolve()
            if render_manifest is not None
            else variant.with_name(f"{variant.stem}_render_manifest.json").resolve()
        )
        validated_render_manifest = _validate_formal_render_manifest(
            variant=variant,
            render_manifest=resolved_render_manifest,
            expected_sinkhorn_reg=sinkhorn_reg,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    preview.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="mnist_solver_only_", dir=output.parent) as raw_dir:
        work_dir = Path(raw_dir)
        mutool_path = work_dir / "compose.js"
        mutool_path.write_text(_mutool_source(), encoding="utf-8")
        _run(
            (
                "mutool",
                "run",
                str(mutool_path),
                str(authority),
                str(variant),
                str(output),
            ),
            cwd=work_dir,
        )

        authority_png = work_dir / "authority.png"
        _render_png(authority, authority_png)
        _render_png(output, preview)
        bbox, changed_pixels, outside_pixels = _diff_statistics(authority_png, preview)

    _validate_input(output, authority=False)
    if outside_pixels:
        raise RuntimeError(
            f"Solver-only composition changed {outside_pixels} pixels outside Free-support gates"
        )
    if same_source:
        # Re-embedding the identical vector page can alter only rasterizer decisions
        # along the four narrow crop boundaries.  This cap is intentionally far
        # below one percent of the full 240 dpi page.
        if changed_pixels > SAME_SOURCE_MAX_CHANGED_PIXELS:
            raise RuntimeError(
                f"Same-source reconstruction changed {changed_pixels} pixels; "
                f"expected <= {SAME_SOURCE_MAX_CHANGED_PIXELS}"
            )
    elif changed_pixels == 0:
        raise RuntimeError("Formal Sinkhorn composition made no rendered pixel changes")

    payload: dict[str, object] = {
        "schema_version": 1,
        "method": "frozen-authority-background_with_clipped_free-support_overlays",
        "authority": {
            "path": _manifest_path(authority),
            "sha256": _sha256(authority),
        },
        "variant": {
            "path": _manifest_path(variant),
            "sha256": _sha256(variant),
            "sinkhorn_reg": float(sinkhorn_reg),
            "render_manifest": (
                {
                    "path": _manifest_path(resolved_render_manifest),
                    "sha256": _sha256(resolved_render_manifest),
                    "validated": validated_render_manifest is not None,
                }
                if resolved_render_manifest is not None
                else None
            ),
        },
        "output": {
            "path": _manifest_path(output),
            "sha256": _sha256(output),
            "preview_png": _manifest_path(preview),
        },
        "page": {
            "pages": 1,
            "width_bp": PAGE_WIDTH_BP,
            "height_bp": PAGE_HEIGHT_BP,
        },
        "validation": {
            "dpi": VALIDATION_DPI,
            "same_source_fixture": same_source,
            "same_source_max_changed_pixels": SAME_SOURCE_MAX_CHANGED_PIXELS,
            "difference_bbox_pixels": list(bbox) if bbox is not None else None,
            "changed_pixels": changed_pixels,
            "outside_allowed_rectangles_pixels": outside_pixels,
            "allowed_rectangles_pixel_padding": 2,
        },
        "free_support_crop_rectangles_bp": [
            {
                "name": rect.name,
                "left": rect.left,
                "bottom": rect.bottom,
                "right": rect.right,
                "top": rect.top,
                "pixel_gate_240dpi": list(rect.pixel_gate()),
            }
            for rect in FREE_SUPPORT_RECTS
        ],
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Overlay only the four MNIST Free-support image axes onto the frozen paper figure."
    )
    parser.add_argument("--authority", type=Path, default=AUTHORITY_PDF)
    parser.add_argument("--variant", type=Path, default=VARIANT_PDF)
    parser.add_argument("--output", type=Path, default=OUTPUT_PDF)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--render-manifest", type=Path)
    parser.add_argument("--sinkhorn-reg", type=float, default=0.05)
    args = parser.parse_args()
    output = args.output.resolve()
    manifest = (
        args.manifest.resolve()
        if args.manifest
        else output.with_name(f"{output.stem}_manifest.json")
    )
    preview = (
        args.preview.resolve()
        if args.preview
        else output.with_name(f"{output.stem}.png")
    )
    payload = compose(
        authority=args.authority.resolve(),
        variant=args.variant.resolve(),
        output=output,
        manifest=manifest,
        preview=preview,
        render_manifest=(
            args.render_manifest.resolve() if args.render_manifest is not None else None
        ),
        sinkhorn_reg=float(args.sinkhorn_reg),
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
