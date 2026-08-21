from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Iterable, Sequence
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ZIP = PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip"
DEFAULT_WORK_ROOT = PROJECT_ROOT / "tmp" / "pdfs" / "sinkhorn_solver_variant"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "pdf" / "sinkhorn_solver_variant"
MAIN_TEX = "main.tex"
MANIFEST_SCHEMA_VERSION = 1
CLAIM_TIER = "reproduction-variant"
CLI_WORK_PARENT = PROJECT_ROOT / "tmp" / "pdfs"
CLI_OUTPUT_PARENTS = (PROJECT_ROOT / "output" / "pdf", CLI_WORK_PARENT)


@dataclass(frozen=True)
class Replacement:
    member: str
    source: Path


@dataclass(frozen=True)
class PdfGeometry:
    pages: int
    width_points: float
    height_points: float
    media_box: tuple[float, float, float, float]

    def as_dict(self) -> dict[str, object]:
        return {
            "pages": self.pages,
            "width_points": self.width_points,
            "height_points": self.height_points,
            "media_box": list(self.media_box),
        }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_display(path: Path, *, root: Path = PROJECT_ROOT) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _load_json_object(path: Path, *, label: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read valid {label} JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} JSON root must be an object")
    return payload


def _validate_member_path(name: str) -> PurePosixPath:
    if not name or "\\" in name:
        raise ValueError(f"unsafe ZIP member path: {name!r}")
    member = PurePosixPath(name)
    if member.is_absolute() or any(part in ("", ".", "..") for part in member.parts):
        raise ValueError(f"unsafe ZIP member path: {name!r}")
    return member


def _validate_replacement_member(name: str) -> None:
    member = _validate_member_path(name)
    if (
        len(member.parts) != 2
        or member.parts[0] != "Figures"
        or member.suffix.lower() != ".pdf"
    ):
        raise ValueError(
            "replacement members must match Figures/*.pdf; TeX, bibliography, "
            "style, table, and nested-path replacement is forbidden"
        )


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    unix_mode = info.external_attr >> 16
    return stat.S_ISLNK(unix_mode)


def inspect_source_archive(source_zip: Path) -> tuple[dict[str, str], dict[str, zipfile.ZipInfo]]:
    if not source_zip.is_file():
        raise ValueError(f"source ZIP is missing: {source_zip}")
    hashes: dict[str, str] = {}
    infos: dict[str, zipfile.ZipInfo] = {}
    with zipfile.ZipFile(source_zip) as archive:
        if archive.testzip() is not None:
            raise ValueError("source ZIP failed CRC validation")
        for info in archive.infolist():
            member = _validate_member_path(info.filename)
            normalized = member.as_posix()
            if normalized in infos:
                raise ValueError(f"source ZIP contains duplicate member: {normalized}")
            if _is_zip_symlink(info):
                raise ValueError(f"source ZIP contains forbidden symbolic link: {normalized}")
            infos[normalized] = info
            if not info.is_dir():
                hashes[normalized] = _sha256_bytes(archive.read(info))
    if MAIN_TEX not in hashes:
        raise ValueError(f"source ZIP is missing required entrypoint: {MAIN_TEX}")
    return hashes, infos


def load_replacements(
    replacement_manifest: Path,
    *,
    source_root: Path = PROJECT_ROOT,
) -> list[Replacement]:
    payload = _load_json_object(replacement_manifest, label="replacement manifest")
    if payload.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"replacement manifest schema_version must be {MANIFEST_SCHEMA_VERSION}"
        )
    raw_replacements = payload.get("replacements")
    if not isinstance(raw_replacements, list) or not raw_replacements:
        raise ValueError("replacement manifest must contain a non-empty replacements array")
    replacements: list[Replacement] = []
    seen: set[str] = set()
    root = source_root.resolve()
    for index, raw in enumerate(raw_replacements):
        if not isinstance(raw, dict) or set(raw) != {"member", "source"}:
            raise ValueError(
                f"replacement {index} must contain exactly member and source"
            )
        member = raw["member"]
        source = raw["source"]
        if not isinstance(member, str) or not isinstance(source, str):
            raise ValueError(f"replacement {index} member and source must be strings")
        _validate_replacement_member(member)
        if member in seen:
            raise ValueError(f"duplicate replacement member: {member}")
        seen.add(member)
        source_path = Path(source)
        if source_path.is_absolute() or any(part == ".." for part in source_path.parts):
            raise ValueError(
                f"replacement source must be a source-root-relative path: {source!r}"
            )
        resolved_source = (root / source_path).resolve()
        try:
            resolved_source.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"replacement source escapes source root: {source!r}") from exc
        if not resolved_source.is_file():
            raise ValueError(f"replacement PDF is missing: {source}")
        replacements.append(Replacement(member=member, source=resolved_source))
    return replacements


def _parse_number_list(value: str, *, expected: int, label: str) -> tuple[float, ...]:
    tokens = re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", value)
    if len(tokens) != expected:
        raise ValueError(f"pdfinfo returned invalid {label}: {value!r}")
    try:
        return tuple(float(token) for token in tokens)
    except ValueError as exc:
        raise ValueError(f"pdfinfo returned invalid {label}: {value!r}") from exc


def inspect_pdf(path: Path) -> PdfGeometry:
    if shutil.which("pdfinfo") is None:
        raise RuntimeError("pdfinfo is required for strict PDF page and MediaBox validation")
    completed = subprocess.run(
        ["pdfinfo", "-box", str(path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise ValueError(f"invalid PDF {path}: {detail}")
    fields: dict[str, str] = {}
    for line in completed.stdout.splitlines():
        key, separator, value = line.partition(":")
        if separator:
            fields[key.strip()] = value.strip()
    try:
        pages = int(fields["Pages"])
        page_size = _parse_number_list(fields["Page size"], expected=2, label="Page size")
        media_box = _parse_number_list(fields["MediaBox"], expected=4, label="MediaBox")
    except KeyError as exc:
        raise ValueError(f"pdfinfo did not report {exc.args[0]} for {path}") from exc
    return PdfGeometry(
        pages=pages,
        width_points=page_size[0],
        height_points=page_size[1],
        media_box=(media_box[0], media_box[1], media_box[2], media_box[3]),
    )


def _geometry_matches(left: PdfGeometry, right: PdfGeometry) -> bool:
    left_values = (
        left.width_points,
        left.height_points,
        *left.media_box,
    )
    right_values = (
        right.width_points,
        right.height_points,
        *right.media_box,
    )
    return left.pages == right.pages and all(
        abs(a - b) <= 1e-3 for a, b in zip(left_values, right_values)
    )


def validate_replacements(
    *,
    source_zip: Path,
    source_hashes: dict[str, str],
    replacements: Sequence[Replacement],
    scratch_root: Path,
) -> list[dict[str, object]]:
    scratch_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="replacement_validation_", dir=scratch_root) as tmp:
        temporary_root = Path(tmp)
        with zipfile.ZipFile(source_zip) as archive:
            for index, replacement in enumerate(replacements):
                if replacement.member not in source_hashes:
                    raise ValueError(
                        f"replacement member is absent from source ZIP: {replacement.member}"
                    )
                original_path = temporary_root / f"original_{index}.pdf"
                original_path.write_bytes(archive.read(replacement.member))
                original_geometry = inspect_pdf(original_path)
                replacement_geometry = inspect_pdf(replacement.source)
                if original_geometry.pages != 1:
                    raise ValueError(
                        f"original figure must be one page: {replacement.member} "
                        f"has {original_geometry.pages}"
                    )
                if replacement_geometry.pages != 1:
                    raise ValueError(
                        f"replacement figure must be one page: {replacement.member} "
                        f"has {replacement_geometry.pages}"
                    )
                if not _geometry_matches(original_geometry, replacement_geometry):
                    raise ValueError(
                        f"replacement PDF page size/MediaBox mismatch for "
                        f"{replacement.member}: original={original_geometry.as_dict()} "
                        f"replacement={replacement_geometry.as_dict()}"
                    )
                records.append(
                    {
                        "member": replacement.member,
                        "source": _relative_display(replacement.source),
                        "original_sha256": source_hashes[replacement.member],
                        "replacement_sha256": _sha256(replacement.source),
                        "original_pdf": original_geometry.as_dict(),
                        "replacement_pdf": replacement_geometry.as_dict(),
                    }
                )
    return records


def _safe_extract(source_zip: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    root = destination.resolve()
    with zipfile.ZipFile(source_zip) as archive:
        for info in archive.infolist():
            member = _validate_member_path(info.filename)
            if _is_zip_symlink(info):
                raise ValueError(f"source ZIP contains forbidden symbolic link: {info.filename}")
            target = (destination / Path(*member.parts)).resolve()
            try:
                target.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"ZIP member escapes extraction root: {info.filename}") from exc
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def _member_hashes(root: Path, members: Iterable[str]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for member in members:
        path = root / Path(*PurePosixPath(member).parts)
        if not path.is_file():
            raise ValueError(f"extracted manuscript member is missing: {member}")
        hashes[member] = _sha256(path)
    return hashes


def _verify_tree(
    *,
    root: Path,
    source_hashes: dict[str, str],
    expected_replacements: dict[str, str],
) -> dict[str, object]:
    actual_hashes = _member_hashes(root, source_hashes)
    changed = sorted(
        member
        for member, source_hash in source_hashes.items()
        if actual_hashes[member] != source_hash
    )
    expected_changed = sorted(
        member
        for member, replacement_hash in expected_replacements.items()
        if replacement_hash != source_hashes[member]
    )
    if changed != expected_changed:
        raise ValueError(
            "manuscript source conservation failed: "
            f"changed={changed}, expected_changed={expected_changed}"
        )
    for member, expected_hash in expected_replacements.items():
        if actual_hashes[member] != expected_hash:
            raise ValueError(
                f"replacement hash mismatch after assembly for {member}: "
                f"expected {expected_hash}, got {actual_hashes[member]}"
            )
    return {
        "verified": True,
        "member_count": len(actual_hashes),
        "changed_members": changed,
        "non_replaced_members_unchanged": len(actual_hashes) - len(changed),
        "member_hashes": actual_hashes,
    }


def _absolute_lexical(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _reject_symlink_boundary(path: Path, *, label: str) -> None:
    candidate = Path(path.anchor)
    for part in _absolute_lexical(path).parts[1:]:
        candidate /= part
        if candidate.is_symlink():
            raise ValueError(f"{label} crosses symbolic-link boundary: {candidate}")


def _require_non_root_descendant(
    path: Path,
    allowed_parents: Sequence[Path],
    *,
    label: str,
) -> Path:
    target = _absolute_lexical(path)
    _reject_symlink_boundary(target, label=label)
    for allowed_parent in allowed_parents:
        parent = _absolute_lexical(allowed_parent)
        _reject_symlink_boundary(parent, label=f"{label} allowed parent")
        if target == parent:
            continue
        try:
            target.relative_to(parent)
        except ValueError:
            continue
        if target.resolve() != parent.resolve():
            try:
                target.resolve().relative_to(parent.resolve())
            except ValueError:
                continue
            return target
    allowed = ", ".join(str(_absolute_lexical(parent)) for parent in allowed_parents)
    raise ValueError(f"{label} must be a non-root descendant of: {allowed}")


def _validate_disjoint_directories(work_root: Path, output_dir: Path) -> None:
    work = work_root.resolve()
    output = output_dir.resolve()
    if work == output or work in output.parents or output in work.parents:
        raise ValueError("work root and output directory must be disjoint")


def _guard_removal_target(
    path: Path,
    *,
    allowed_parents: Sequence[Path],
    protected_paths: Sequence[Path],
) -> None:
    target = _require_non_root_descendant(
        path,
        allowed_parents,
        label="force removal target",
    ).resolve()
    broad_directories = {
        Path("/").resolve(),
        Path(tempfile.gettempdir()).resolve(),
        PROJECT_ROOT.parent.resolve(),
        PROJECT_ROOT.resolve(),
        *(path.resolve() for path in (
            PROJECT_ROOT / "assets",
            PROJECT_ROOT / "configs",
            PROJECT_ROOT / "data",
            PROJECT_ROOT / "docs",
            PROJECT_ROOT / "scripts",
            PROJECT_ROOT / "src",
            PROJECT_ROOT / "tests",
        )),
    }
    if target in broad_directories:
        raise ValueError(f"refusing to remove broad directory: {target}")
    for protected_path in protected_paths:
        protected = protected_path.resolve()
        if protected == target or target in protected.parents:
            raise ValueError(
                f"refusing to remove directory containing protected input: {protected}"
            )


def _prepare_empty_dir(
    path: Path,
    *,
    force: bool,
    force_allowed_parents: Sequence[Path],
    protected_paths: Sequence[Path],
) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing directory with symbolic-link boundary: {path}")
    if path.exists():
        if not force:
            raise ValueError(f"directory already exists; pass --force to replace it: {path}")
        _guard_removal_target(
            path,
            allowed_parents=force_allowed_parents,
            protected_paths=protected_paths,
        )
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def _preflight_force_removals(
    paths: Sequence[Path],
    *,
    force: bool,
    force_allowed_parents: Sequence[Path],
    protected_paths: Sequence[Path],
) -> None:
    if not force:
        return
    for path in paths:
        if path.is_symlink():
            raise ValueError(f"refusing directory with symbolic-link boundary: {path}")
        if path.exists():
            _guard_removal_target(
                path,
                allowed_parents=force_allowed_parents,
                protected_paths=protected_paths,
            )


def _resolve_engine(engine: str) -> str:
    if engine == "auto":
        if shutil.which("latexmk"):
            return "latexmk"
        if shutil.which("pdflatex"):
            return "pdflatex"
        raise RuntimeError("neither latexmk nor pdflatex is available")
    if shutil.which(engine) is None:
        raise RuntimeError(f"requested TeX engine is unavailable: {engine}")
    return engine


def _build_commands(engine: str) -> list[list[str]]:
    common = ["-interaction=nonstopmode", "-halt-on-error", "-file-line-error"]
    if engine == "latexmk":
        return [["latexmk", "-pdf", *common, MAIN_TEX]]
    return [
        ["pdflatex", *common, MAIN_TEX],
        ["bibtex", "main"],
        ["pdflatex", *common, MAIN_TEX],
        ["pdflatex", *common, MAIN_TEX],
    ]


def _command_record(command: Sequence[str]) -> str:
    return " ".join(command)


def _run_build(
    *,
    manuscript_root: Path,
    commands: Sequence[Sequence[str]],
    tex_support_dirs: Sequence[Path],
) -> None:
    environment = os.environ.copy()
    if tex_support_dirs:
        support = os.pathsep.join(str(path.resolve()) for path in tex_support_dirs)
        inherited = environment.get("TEXINPUTS", "")
        environment["TEXINPUTS"] = (
            support + os.pathsep + inherited + os.pathsep
        )
    for command in commands:
        completed = subprocess.run(
            list(command),
            cwd=manuscript_root,
            env=environment,
            check=False,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
        )
        if completed.returncode != 0:
            log_path = manuscript_root / "build_failure.log"
            log_path.write_text(
                completed.stdout + "\n" + completed.stderr,
                encoding="utf-8",
            )
            raise RuntimeError(
                f"TeX build failed in {manuscript_root} with "
                f"{_command_record(command)}; see {log_path}"
            )


def _compiled_pdf_record(path: Path) -> dict[str, object]:
    geometry = inspect_pdf(path)
    return {
        "path": _relative_display(path),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
        "page_count": geometry.pages,
        "page_size_points": [geometry.width_points, geometry.height_points],
        "media_box": list(geometry.media_box),
    }


def build_manuscript_variant(
    *,
    source_zip: Path,
    replacement_manifest: Path,
    source_root: Path,
    work_root: Path,
    output_dir: Path,
    mode: str,
    engine: str,
    tex_support_dirs: Sequence[Path] = (),
    force: bool = False,
    force_allowed_parents: Sequence[Path] = (),
) -> dict[str, object]:
    if mode not in {"dry-run", "validate-only", "build"}:
        raise ValueError(f"unsupported mode: {mode}")
    _validate_disjoint_directories(work_root, output_dir)
    source_hashes, _ = inspect_source_archive(source_zip)
    replacements = load_replacements(replacement_manifest, source_root=source_root)
    for support_dir in tex_support_dirs:
        if not support_dir.is_dir():
            raise ValueError(f"TeX support directory is missing: {support_dir}")
    replacement_records = validate_replacements(
        source_zip=source_zip,
        source_hashes=source_hashes,
        replacements=replacements,
        scratch_root=work_root.parent,
    )
    resolved_engine = _resolve_engine(engine)
    commands = _build_commands(resolved_engine)
    manifest: dict[str, object] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "status": "dry_run_validated" if mode == "dry-run" else "prepared",
        "claim_tier": CLAIM_TIER,
        "paper_exact_promotion_status": "not_eligible_intentional_figure_replacement",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_archive": {
            "path": _relative_display(source_zip),
            "sha256": _sha256(source_zip),
            "member_count": len(source_hashes),
            "member_hashes": source_hashes,
        },
        "replacement_manifest": {
            "path": _relative_display(replacement_manifest),
            "sha256": _sha256(replacement_manifest),
        },
        "replacements": replacement_records,
        "policy": {
            "allowed_members": "Figures/*.pdf",
            "source_text_frozen": True,
            "non_replaced_member_hashes_required_unchanged": True,
            "replacement_pdf_single_page_required": True,
            "replacement_pdf_geometry_required_equal": True,
        },
        "build": {
            "mode": mode,
            "engine": resolved_engine,
            "commands": [_command_record(command) for command in commands],
            "tex_support_dirs": [
                _relative_display(path) for path in tex_support_dirs
            ],
            "executed": False,
        },
        "artifacts": {},
    }
    if mode == "dry-run":
        return manifest

    protected_paths = (
        source_zip,
        replacement_manifest,
        *(replacement.source for replacement in replacements),
    )
    _preflight_force_removals(
        (work_root, output_dir),
        force=force,
        force_allowed_parents=force_allowed_parents,
        protected_paths=protected_paths,
    )
    _prepare_empty_dir(
        work_root,
        force=force,
        force_allowed_parents=force_allowed_parents,
        protected_paths=protected_paths,
    )
    _prepare_empty_dir(
        output_dir,
        force=force,
        force_allowed_parents=force_allowed_parents,
        protected_paths=protected_paths,
    )
    baseline_root = work_root / "baseline"
    variant_root = work_root / "variant"
    _safe_extract(source_zip, baseline_root)
    _safe_extract(source_zip, variant_root)
    replacement_hashes: dict[str, str] = {}
    for replacement in replacements:
        destination = variant_root / Path(*PurePosixPath(replacement.member).parts)
        shutil.copyfile(replacement.source, destination)
        replacement_hashes[replacement.member] = _sha256(replacement.source)
    baseline_integrity = _verify_tree(
        root=baseline_root,
        source_hashes=source_hashes,
        expected_replacements={},
    )
    variant_integrity = _verify_tree(
        root=variant_root,
        source_hashes=source_hashes,
        expected_replacements=replacement_hashes,
    )
    manifest["integrity"] = {
        "baseline": baseline_integrity,
        "variant": variant_integrity,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    if mode == "build":
        _run_build(
            manuscript_root=baseline_root,
            commands=commands,
            tex_support_dirs=tex_support_dirs,
        )
        _run_build(
            manuscript_root=variant_root,
            commands=commands,
            tex_support_dirs=tex_support_dirs,
        )
        baseline_pdf = baseline_root / "main.pdf"
        variant_pdf = variant_root / "main.pdf"
        if not baseline_pdf.is_file() or not variant_pdf.is_file():
            raise RuntimeError("TeX build completed without both expected main.pdf files")
        final_baseline = output_dir / "baseline.pdf"
        final_variant = output_dir / "sinkhorn_variant.pdf"
        shutil.copyfile(baseline_pdf, final_baseline)
        shutil.copyfile(variant_pdf, final_variant)
        manifest["artifacts"] = {
            "baseline_pdf": _compiled_pdf_record(final_baseline),
            "variant_pdf": _compiled_pdf_record(final_variant),
        }
        manifest["build"]["executed"] = True  # type: ignore[index]
        manifest["status"] = "complete"
        manifest["integrity"] = {
            "baseline": _verify_tree(
                root=baseline_root,
                source_hashes=source_hashes,
                expected_replacements={},
            ),
            "variant": _verify_tree(
                root=variant_root,
                source_hashes=source_hashes,
                expected_replacements=replacement_hashes,
            ),
        }
    else:
        manifest["status"] = "validated_without_compilation"
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build baseline and Sinkhorn manuscript PDFs from a frozen source ZIP, "
            "allowing only explicit Figures/*.pdf replacements."
        )
    )
    parser.add_argument("--replacement-manifest", type=Path, required=True)
    parser.add_argument("--source-zip", type=Path, default=DEFAULT_SOURCE_ZIP)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Root used to resolve replacement source paths.",
    )
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--engine",
        choices=("auto", "latexmk", "pdflatex"),
        default="auto",
    )
    parser.add_argument(
        "--tex-support-dir",
        type=Path,
        action="append",
        default=[],
        help=(
            "Existing read-only TeX support directory to prepend to TEXINPUTS; "
            "may be repeated."
        ),
    )
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    selected_mode = (
        "dry-run" if args.dry_run else "validate-only" if args.validate_only else "build"
    )
    try:
        _require_non_root_descendant(
            args.work_root,
            (CLI_WORK_PARENT,),
            label="CLI work root",
        )
        _require_non_root_descendant(
            args.output_dir,
            CLI_OUTPUT_PARENTS,
            label="CLI output directory",
        )
        _validate_disjoint_directories(args.work_root, args.output_dir)
        manifest = build_manuscript_variant(
            source_zip=args.source_zip,
            replacement_manifest=args.replacement_manifest,
            source_root=args.source_root,
            work_root=args.work_root,
            output_dir=args.output_dir,
            mode=selected_mode,
            engine=args.engine,
            tex_support_dirs=args.tex_support_dir,
            force=args.force,
            force_allowed_parents=(*CLI_OUTPUT_PARENTS,),
        )
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
