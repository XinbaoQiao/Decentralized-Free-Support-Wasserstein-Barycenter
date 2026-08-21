from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.visualization import render_support_to_image  # noqa: E402


SINKHORN_RENDER_MANIFEST_SUFFIX = "_render_manifest.json"
EXPECTED_SINKHORN_CALLS = 205_824
EXPECTED_UPDATE_CALLS = 102_400
EXPECTED_ROUND_DIAGNOSTIC_CALLS = 103_424
EXPECTED_EXACT_EMD_EVALUATION_CALLS = 1_024


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing required evidence file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label} must be {expected!r}, got {actual!r}")


def _validate_zero_failure_scope(scope: dict[str, Any], label: str) -> None:
    for key in ("fallback_count", "emd_fallbacks", "nonconverged_count", "sinkhorn_not_converged"):
        _require_equal(scope.get(key), 0, f"{label}.{key}")


def _expected_scientific_change(sinkhorn_reg: float) -> dict[str, dict[str, Any]]:
    change: dict[str, dict[str, Any]] = {
        "free_support.solver": {"authority": "emd", "variant": "sinkhorn"}
    }
    if sinkhorn_reg != 0.05:
        for key in ("free_support.sinkhorn_reg", "evaluation.sinkhorn_reg"):
            change[key] = {"authority": 0.05, "variant": sinkhorn_reg}
    return change


def _validate_sinkhorn_evidence(
    output_dir: Path,
    *,
    expected_sinkhorn_reg: float = 0.05,
) -> dict[str, Any] | None:
    expected_sinkhorn_reg = float(expected_sinkhorn_reg)
    if not np.isfinite(expected_sinkhorn_reg) or expected_sinkhorn_reg <= 0.0:
        raise ValueError("expected_sinkhorn_reg must be finite and positive")
    metrics_path = output_dir / "metrics.json"
    metrics = _load_json_object(metrics_path)
    variant = metrics.get("sinkhorn_solver_only_variant")
    if variant is None:
        return None
    if not isinstance(variant, dict):
        raise ValueError("metrics.sinkhorn_solver_only_variant must be an object")
    _require_equal(variant.get("status"), "complete", "metrics variant status")
    _require_equal(variant.get("claim_tier"), "reproduction-variant", "metrics claim tier")
    _require_equal(variant.get("allow_emd_fallback"), False, "metrics allow_emd_fallback")
    _require_equal(
        variant.get("evaluation_objective_solver"),
        "emd",
        "metrics evaluation objective solver",
    )
    expected_change = _expected_scientific_change(expected_sinkhorn_reg)
    _require_equal(
        variant.get("scientific_change"),
        expected_change,
        "metrics scientific change",
    )
    recorded_sinkhorn_reg = variant.get("sinkhorn_reg")
    if recorded_sinkhorn_reg is not None or expected_sinkhorn_reg != 0.05:
        _require_equal(
            recorded_sinkhorn_reg,
            expected_sinkhorn_reg,
            "metrics Sinkhorn regularization",
        )

    provenance_path = output_dir / str(variant.get("provenance", "provenance.json"))
    solver_audit_path = output_dir / str(variant.get("solver_audit", "solver_audit.json"))
    round_manifest_path = output_dir / "round_data" / "manifest.json"
    provenance = _load_json_object(provenance_path)
    solver_audit = _load_json_object(solver_audit_path)
    _load_json_object(round_manifest_path)

    _require_equal(provenance.get("status"), "complete", "provenance status")
    _require_equal(provenance.get("claim_tier"), "reproduction-variant", "provenance claim tier")
    config_gate = provenance.get("config_diff_gate")
    if not isinstance(config_gate, dict):
        raise ValueError("provenance.config_diff_gate must be an object")
    expected_config_gate_keys = {
        "allow_emd_fallback",
        "claim_tier",
        "evaluation_contract",
        "operational_changes",
        "scientific_change",
        "status",
    }
    _require_equal(
        set(config_gate),
        expected_config_gate_keys,
        "config diff fields",
    )
    _require_equal(config_gate.get("status"), "passed", "config diff status")
    _require_equal(config_gate.get("claim_tier"), "reproduction-variant", "config diff claim tier")
    _require_equal(config_gate.get("allow_emd_fallback"), False, "config diff fallback")
    _require_equal(
        config_gate.get("scientific_change"),
        expected_change,
        "config diff scientific change",
    )
    _require_equal(
        config_gate.get("evaluation_contract"),
        {"objective_solver": "emd", "sinkhorn_reg": expected_sinkhorn_reg},
        "config diff evaluation contract",
    )
    operational_changes = config_gate.get("operational_changes")
    if not isinstance(operational_changes, dict) or set(operational_changes) != {"output_dir"}:
        raise ValueError("config diff operational changes must contain only output_dir")

    preservation = provenance.get("baseline_preservation")
    if not isinstance(preservation, dict):
        raise ValueError("provenance.baseline_preservation must be an object")
    _require_equal(preservation.get("status"), "passed", "baseline preservation status")
    _require_equal(
        preservation.get("methods"),
        ["fixed_78", "fixed_support"],
        "baseline preservation methods",
    )
    artifacts = preservation.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("baseline preservation artifacts must be an object")
    _require_equal(artifacts.get("status"), "passed", "baseline artifact status")
    artifact_files = artifacts.get("files")
    if not isinstance(artifact_files, list) or not artifact_files:
        raise ValueError("baseline preservation artifact list must be non-empty")
    for index, item in enumerate(artifact_files):
        if not isinstance(item, dict):
            raise ValueError(f"baseline artifact {index} must be an object")
        _require_equal(
            item.get("output_sha256"),
            item.get("authority_sha256"),
            f"baseline artifact {index} hash preservation",
        )

    audit_gate = provenance.get("solver_audit_gate")
    if not isinstance(audit_gate, dict):
        raise ValueError("provenance.solver_audit_gate must be an object")
    expected_gate = {
        "expected_exact_emd_evaluation_calls": EXPECTED_EXACT_EMD_EVALUATION_CALLS,
        "expected_round_diagnostic_calls": EXPECTED_ROUND_DIAGNOSTIC_CALLS,
        "expected_update_calls": EXPECTED_UPDATE_CALLS,
        "fallback_count": 0,
        "nonconverged_count": 0,
        "status": "passed",
    }
    _require_equal(audit_gate, expected_gate, "provenance solver audit gate")

    _validate_zero_failure_scope(solver_audit, "solver audit")
    _require_equal(solver_audit.get("sinkhorn_calls"), EXPECTED_SINKHORN_CALLS, "Sinkhorn calls")
    _require_equal(
        solver_audit.get("sinkhorn_converged"),
        EXPECTED_SINKHORN_CALLS,
        "converged Sinkhorn calls",
    )
    _require_equal(
        solver_audit.get("solver_requested"),
        {"emd": EXPECTED_EXACT_EMD_EVALUATION_CALLS, "sinkhorn": EXPECTED_SINKHORN_CALLS},
        "requested solvers",
    )
    _require_equal(
        solver_audit.get("effective_solver"),
        {"emd": EXPECTED_EXACT_EMD_EVALUATION_CALLS, "sinkhorn": EXPECTED_SINKHORN_CALLS},
        "effective solvers",
    )
    numeric_contract = solver_audit.get("numeric_contract")
    if not isinstance(numeric_contract, dict):
        raise ValueError("solver_audit.numeric_contract must be an object")
    _require_equal(numeric_contract.get("method"), "sinkhorn", "numeric Sinkhorn method")

    scopes = solver_audit.get("scopes")
    if not isinstance(scopes, dict):
        raise ValueError("solver_audit.scopes must be an object")
    expected_scopes = {
        "update_local_ot": (EXPECTED_UPDATE_CALLS, 0),
        "round_diagnostic": (EXPECTED_ROUND_DIAGNOSTIC_CALLS, 0),
        "exact_emd_evaluation": (0, EXPECTED_EXACT_EMD_EVALUATION_CALLS),
    }
    for scope_name, (sinkhorn_calls, emd_calls) in expected_scopes.items():
        scope = scopes.get(scope_name)
        if not isinstance(scope, dict):
            raise ValueError(f"missing solver audit scope {scope_name}")
        _validate_zero_failure_scope(scope, f"solver audit scope {scope_name}")
        _require_equal(scope.get("sinkhorn_calls"), sinkhorn_calls, f"{scope_name} Sinkhorn calls")
        _require_equal(
            scope.get("effective_solver"),
            {"emd": emd_calls, "sinkhorn": sinkhorn_calls},
            f"{scope_name} effective solvers",
        )
        _require_equal(
            scope.get("solver_requested"),
            {"emd": emd_calls, "sinkhorn": sinkhorn_calls},
            f"{scope_name} requested solvers",
        )
        if sinkhorn_calls:
            _require_equal(
                scope.get("sinkhorn_converged"),
                sinkhorn_calls,
                f"{scope_name} converged calls",
            )

    result = {
        "status": "passed",
        "claim_tier": "reproduction-variant",
        "scientific_change": expected_change,
        "baseline_preservation": "passed",
        "sinkhorn_calls": EXPECTED_SINKHORN_CALLS,
        "exact_emd_evaluation_calls": EXPECTED_EXACT_EMD_EVALUATION_CALLS,
        "fallback_count": 0,
        "nonconverged_count": 0,
        "paths": {
            "metrics": metrics_path,
            "provenance": provenance_path,
            "solver_audit": solver_audit_path,
            "round_manifest": round_manifest_path,
        },
    }
    if expected_sinkhorn_reg != 0.05:
        result["sinkhorn_reg"] = expected_sinkhorn_reg
    return result


def _write_sinkhorn_render_manifest(
    *,
    output_dir: Path,
    output_name: str,
    png_path: Path,
    pdf_path: Path,
    fixed_rounds: list[int],
    free_rounds: list[int],
    cmap: str,
    dpi: int,
    evidence: dict[str, Any] | None,
) -> Path | None:
    if evidence is None:
        return None
    evidence_paths = evidence["paths"]
    if not isinstance(evidence_paths, dict):
        raise ValueError("validated evidence paths are missing")
    bound_inputs: dict[str, dict[str, Any]] = {}
    for label in ("metrics", "provenance", "solver_audit", "round_manifest"):
        path = evidence_paths[label]
        if not isinstance(path, Path):
            raise ValueError(f"validated {label} path is invalid")
        bound_inputs[label] = {
            "path": path.relative_to(output_dir).as_posix(),
            "sha256": _sha256(path),
        }
    renderer_path = Path(__file__).resolve()
    manifest_path = output_dir / f"{output_name}{SINKHORN_RENDER_MANIFEST_SUFFIX}"
    payload = {
        "schema_version": 1,
        "artifact_type": "mnist_sinkhorn_round_snapshot_render",
        "renderer": {
            "path": renderer_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": _sha256(renderer_path),
        },
        "inputs": bound_inputs,
        "parameters": {
            "fixed_rounds": fixed_rounds,
            "free_rounds": free_rounds,
            "output_name": output_name,
            "cmap": cmap,
            "dpi": dpi,
        },
        "outputs": {
            "pdf": {"path": pdf_path.name, "sha256": _sha256(pdf_path)},
            "png": {"path": png_path.name, "sha256": _sha256(png_path)},
        },
        "evidence_validation": {
            key: value for key, value in evidence.items() if key != "paths"
        },
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def _parse_rounds(value: str) -> list[int]:
    rounds = [int(item.strip()) for item in str(value).split(",") if item.strip()]
    if len(rounds) != 4:
        raise ValueError("round list must contain exactly four comma-separated values")
    if any(item < 0 for item in rounds):
        raise ValueError("round values must be nonnegative")
    return rounds


def _round_to_index(round_value: int, num_saved_rounds: int) -> int:
    if int(round_value) <= 0:
        return 0
    idx = int(round_value) - 1
    if idx >= int(num_saved_rounds):
        raise ValueError(f"round {round_value} is unavailable; only {num_saved_rounds} rounds are saved")
    return idx


def _saved_round_index(
    round_value: int,
    num_saved_rounds: int,
    round_metadata: dict[str, Any] | None,
) -> int:
    metadata = dict(round_metadata or {})
    mapping = metadata.get("checkpoint_round_to_index")
    if isinstance(mapping, dict):
        key = str(int(round_value))
        if key not in mapping:
            available = ", ".join(str(item) for item in metadata.get("checkpoint_rounds", []))
            raise ValueError(f"round {round_value} is unavailable; saved checkpoints are [{available}]")
        idx = int(mapping[key])
        if idx < 0 or idx >= int(num_saved_rounds):
            raise ValueError(f"round {round_value} maps to invalid saved index {idx}")
        return idx
    return _round_to_index(round_value, num_saved_rounds)


def _rasterize_measure_image(
    support: np.ndarray,
    weights: np.ndarray,
    *,
    image_size: int,
    bandwidth: float,
) -> np.ndarray:
    del bandwidth
    size = int(image_size)
    if size <= 0:
        raise ValueError("image_size must be positive")
    points = np.asarray(support, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"support must have shape [m, 2], got {points.shape}")
    atom_weights = np.asarray(weights, dtype=np.float64)
    if atom_weights.shape != (points.shape[0],):
        raise ValueError(f"weights must have shape [{points.shape[0]}], got {atom_weights.shape}")
    total = float(atom_weights.sum())
    if total <= 0.0 or not np.isfinite(total):
        raise ValueError("weights must have positive finite total mass")
    atom_weights = atom_weights / total

    cols = np.clip(points[:, 0] * float(size) - 0.5, 0.0, float(size - 1))
    rows = np.clip((1.0 - points[:, 1]) * float(size) - 0.5, 0.0, float(size - 1))
    col0 = np.floor(cols).astype(np.int64)
    row0 = np.floor(rows).astype(np.int64)
    dc = cols - col0
    dr = rows - row0

    image = np.zeros((size, size), dtype=np.float64)
    for row_offset, row_weight in ((0, 1.0 - dr), (1, dr)):
        rr = row0 + row_offset
        valid_r = (rr >= 0) & (rr < size)
        for col_offset, col_weight in ((0, 1.0 - dc), (1, dc)):
            cc = col0 + col_offset
            valid = valid_r & (cc >= 0) & (cc < size)
            if np.any(valid):
                np.add.at(image, (rr[valid], cc[valid]), atom_weights[valid] * row_weight[valid] * col_weight[valid])

    max_value = float(image.max())
    if max_value > 0.0 and np.isfinite(max_value):
        image = image / max_value
    return np.clip(image, 0.0, 1.0)


def _snapshot_bandwidth(viz: dict[str, Any], image_size: int) -> float:
    del image_size
    if "snapshot_splat_bandwidth" in viz:
        return float(viz["snapshot_splat_bandwidth"])
    return float(viz.get("splat_bandwidth", 0.055))


def _load_metrics(output_dir: Path) -> dict[str, Any]:
    path = output_dir / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing metrics file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _round_data_dir(output_dir: Path, metrics: dict[str, Any]) -> Path:
    directory = str(metrics.get("round_data", {}).get("directory", "round_data"))
    path = output_dir / directory
    if not path.is_dir():
        raise FileNotFoundError(f"missing round_data directory: {path}")
    return path


def _load_round_manifest(round_data: Path, metrics: dict[str, Any]) -> dict[str, Any]:
    manifest = dict(metrics.get("round_data", {}))
    manifest_path = round_data / "manifest.json"
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("round_data/manifest.json must contain a JSON object")
        manifest.update(payload)
    return manifest


def _group_round_metadata(manifest: dict[str, Any], *, prefix: str, kind: str) -> dict[str, Any]:
    candidates = [prefix, f"{prefix}_support"]
    if prefix == "fixed" and kind == "fixed":
        candidates.insert(0, "fixed_support")
    if prefix == "free" and kind == "free":
        candidates.insert(0, "free_support")
    for key in candidates:
        value = manifest.get(key)
        if isinstance(value, dict):
            return dict(value)
    return {}


def _fixed_image(
    round_data: Path,
    *,
    prefix: str,
    round_value: int,
    image_size: int,
    bandwidth: float,
    round_metadata: dict[str, Any] | None = None,
) -> np.ndarray:
    support = np.asarray(np.load(round_data / f"{prefix}_support.npy", mmap_mode="r"), dtype=np.float64)
    if int(round_value) == 0:
        initial = np.load(round_data / f"{prefix}_initial_node_weights.npy", mmap_mode="r")
        weights = np.asarray(initial, dtype=np.float64).mean(axis=0)
    else:
        saved = np.load(round_data / f"{prefix}_consensus_weights.npy", mmap_mode="r")
        weights = np.asarray(
            saved[_saved_round_index(round_value, saved.shape[0], round_metadata)],
            dtype=np.float64,
        )
    return _rasterize_measure_image(support, weights, image_size=image_size, bandwidth=bandwidth)


def _free_image(
    round_data: Path,
    *,
    prefix: str,
    round_value: int,
    image_size: int,
    bandwidth: float,
    round_metadata: dict[str, Any] | None = None,
) -> np.ndarray:
    initial_support_path = round_data / f"{prefix}_initial_support.npy"
    support_history_path = round_data / f"{prefix}_consensus_support.npy"
    weights_path = round_data / f"{prefix}_weights.npy"
    if not initial_support_path.is_file() or not support_history_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"missing saved arrays for {prefix}")
    if int(round_value) == 0:
        support = np.asarray(np.load(initial_support_path), dtype=np.float64)
    else:
        saved = np.load(support_history_path, mmap_mode="r")
        support = np.asarray(
            saved[_saved_round_index(round_value, saved.shape[0], round_metadata)],
            dtype=np.float64,
        )
    weights = np.asarray(np.load(weights_path), dtype=np.float64)
    return render_support_to_image(
        support,
        weights=weights,
        image_size=int(image_size),
        bandwidth=float(bandwidth),
        extent=(0.0, 1.0, 0.0, 1.0),
    )


def _available_groups(round_data: Path) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for prefix in ("fixed", "fixed_78"):
        fixed_support_path = round_data / f"{prefix}_support.npy"
        fixed_weights_path = round_data / f"{prefix}_consensus_weights.npy"
        if not fixed_support_path.is_file() or not fixed_weights_path.is_file():
            continue
        fixed_support = np.load(fixed_support_path, mmap_mode="r")
        groups.append(
            {
                "kind": "fixed",
                "title": "Fixed support",
                "support_size": int(fixed_support.shape[0]),
                "prefix": prefix,
            }
        )
    for prefix in ("free",):
        weights_path = round_data / f"{prefix}_weights.npy"
        support_path = round_data / f"{prefix}_consensus_support.npy"
        if weights_path.is_file() and support_path.is_file():
            weights = np.load(weights_path, mmap_mode="r")
            groups.append(
                {
                    "kind": "free",
                    "title": "Free support",
                    "support_size": int(weights.shape[0]),
                    "prefix": prefix,
                }
            )
    if not groups:
        raise FileNotFoundError("no fixed/free snapshot arrays found in round_data")
    return groups


def _draw_group_headers(fig: Figure, axes: np.ndarray, groups: list[dict[str, Any]]) -> None:
    for group_idx, group in enumerate(groups):
        left_ax = axes[0, group_idx * 2]
        right_ax = axes[0, group_idx * 2 + 1]
        left_box = left_ax.get_position()
        right_box = right_ax.get_position()
        center_x = 0.5 * (left_box.x0 + right_box.x1)
        fig.text(
            center_x,
            0.975,
            str(group["title"]),
            ha="center",
            va="top",
            fontsize=30,
            fontweight="bold",
            color="#030712",
        )
        fig.text(
            center_x,
            0.890,
            f"Support size = {int(group['support_size'])}",
            ha="center",
            va="top",
            fontsize=22,
            color="#374151",
        )
    for group_idx in range(1, len(groups)):
        prev_box = axes[0, group_idx * 2 - 1].get_position()
        next_box = axes[0, group_idx * 2].get_position()
        x = 0.5 * (prev_box.x1 + next_box.x0)
        fig.add_artist(
            Line2D(
                [x, x],
                [0.065, 0.825],
                transform=fig.transFigure,
                color="#9ca3af",
                linewidth=2.4,
                zorder=0,
            )
        )


def render_round_snapshots(
    *,
    output_dir: Path,
    fixed_rounds: list[int],
    free_rounds: list[int],
    output_name: str,
    cmap: str,
    dpi: int,
    sinkhorn_reg: float = 0.05,
) -> tuple[Path, Path]:
    metrics = _load_metrics(output_dir)
    evidence = _validate_sinkhorn_evidence(
        output_dir,
        expected_sinkhorn_reg=sinkhorn_reg,
    )
    round_data = _round_data_dir(output_dir, metrics)
    round_manifest = _load_round_manifest(round_data, metrics)
    image_shape = tuple(int(item) for item in metrics.get("dataset", {}).get("image_shape", [28, 28]))
    if len(image_shape) != 2:
        raise ValueError("metrics.dataset.image_shape must contain two values")
    viz = dict(metrics.get("visualization", {}))
    image_size = int(viz.get("image_size", image_shape[0]))
    bandwidth = _snapshot_bandwidth(viz, image_size)
    groups = _available_groups(round_data)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    snapshot_gap_width = 0.16
    separator_width = 0.34
    width_ratios: list[float] = []
    group_grid_cols: list[tuple[int, int]] = []
    for group_idx in range(len(groups)):
        left_col = len(width_ratios)
        width_ratios.extend([1.0, snapshot_gap_width, 1.0])
        group_grid_cols.append((left_col, left_col + 2))
        if group_idx != len(groups) - 1:
            width_ratios.append(separator_width)

    fig = plt.figure(figsize=(17.3, 7.6), dpi=int(dpi), facecolor="white")
    grid = fig.add_gridspec(
        2,
        len(width_ratios),
        left=0.028,
        right=0.992,
        bottom=0.055,
        top=0.81,
        width_ratios=width_ratios,
        wspace=0.035,
        hspace=0.18,
    )
    axes = np.empty((2, 2 * len(groups)), dtype=object)
    for row in range(2):
        for group_idx, (left_col, right_col) in enumerate(group_grid_cols):
            axes[row, group_idx * 2] = fig.add_subplot(grid[row, left_col])
            axes[row, group_idx * 2 + 1] = fig.add_subplot(grid[row, right_col])

    for group_idx, group in enumerate(groups):
        rounds = fixed_rounds if group["kind"] == "fixed" else free_rounds
        for local_idx, round_value in enumerate(rounds):
            row = local_idx // 2
            col = group_idx * 2 + local_idx % 2
            ax = axes[row, col]
            if group["kind"] == "fixed":
                image = _fixed_image(
                    round_data,
                    prefix=str(group["prefix"]),
                    round_value=round_value,
                    image_size=image_size,
                    bandwidth=bandwidth,
                    round_metadata=_group_round_metadata(
                        round_manifest,
                        prefix=str(group["prefix"]),
                        kind="fixed",
                    ),
                )
                ax.imshow(image, cmap=cmap, vmin=0.0, vmax=1.0, origin="upper", interpolation="nearest")
            else:
                image = _free_image(
                    round_data,
                    prefix=str(group["prefix"]),
                    round_value=round_value,
                    image_size=image_size,
                    bandwidth=bandwidth,
                    round_metadata=_group_round_metadata(
                        round_manifest,
                        prefix=str(group["prefix"]),
                        kind="free",
                    ),
                )
                ax.imshow(image, cmap=cmap, vmin=0.0, vmax=1.0, origin="lower", interpolation="nearest")
            ax.set_title(f"Round = {round_value}", fontsize=21, fontweight="bold", pad=4, color="#030712")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.85)
                spine.set_color("#cbd5e1")

    _draw_group_headers(fig, axes, groups)
    png_path = output_dir / f"{output_name}.png"
    pdf_path = output_dir / f"{output_name}.pdf"
    fig.savefig(png_path, dpi=int(dpi), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    _write_sinkhorn_render_manifest(
        output_dir=output_dir,
        output_name=output_name,
        png_path=png_path,
        pdf_path=pdf_path,
        fixed_rounds=fixed_rounds,
        free_rounds=free_rounds,
        cmap=cmap,
        dpi=dpi,
        evidence=evidence,
    )
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render fixed/free MNIST barycenter round snapshots from saved round_data.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "mnist_fixed_vs_free_long")
    parser.add_argument("--fixed-rounds", default="0,100,1000,5000")
    parser.add_argument("--free-rounds", default="0,1,3,5")
    parser.add_argument("--output-name", default="fixed_vs_free_round_snapshots")
    parser.add_argument("--cmap", default="gray_r")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--sinkhorn-reg", type=float, default=0.05)
    args = parser.parse_args()

    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    png_path, pdf_path = render_round_snapshots(
        output_dir=output_dir,
        fixed_rounds=_parse_rounds(args.fixed_rounds),
        free_rounds=_parse_rounds(args.free_rounds),
        output_name=str(args.output_name),
        cmap=str(args.cmap),
        dpi=int(args.dpi),
        sinkhorn_reg=float(args.sinkhorn_reg),
    )
    summary = {"png": str(png_path), "pdf": str(pdf_path)}
    render_manifest = output_dir / f"{args.output_name}{SINKHORN_RENDER_MANIFEST_SUFFIX}"
    if render_manifest.is_file():
        summary["render_manifest"] = str(render_manifest)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
