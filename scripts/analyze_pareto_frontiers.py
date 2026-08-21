from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHOD_LABELS = {
    "ours_decentralized_free_support_itg": "Ours (free-support ITG)",
    "uribe_2018_distributed_agd": "Uribe",
    "dvurechenskii_2018_apdsgd": "Dvurechenskii",
    "kroshnin_2019_accelerated_dual": "Kroshnin",
    "zhang_2023_a2dwb": "A2DWB",
    "fixed_support": "Fixed-support (784)",
    "fixed_78": "Fixed-support (78)",
    "free_support": "Free-support ITG",
}
GAUSSIAN_METHODS = (
    "ours_decentralized_free_support_itg",
    "uribe_2018_distributed_agd",
    "dvurechenskii_2018_apdsgd",
    "kroshnin_2019_accelerated_dual",
    "zhang_2023_a2dwb",
)
GAUSSIAN_PRIMARY_METHODS = GAUSSIAN_METHODS[:-1]
MNIST_METHODS = ("fixed_support", "fixed_78", "free_support")
COST_KEYS = ("elapsed_seconds", "communication_bytes", "ot_entries")
ALL_KEYS = ("objective",) + COST_KEYS


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _project_path(value: Path) -> Path:
    return value if value.is_absolute() else PROJECT_ROOT / value


def _finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _dominates(left: dict[str, Any], right: dict[str, Any], keys: Iterable[str]) -> bool:
    values_left = [float(left[key]) for key in keys]
    values_right = [float(right[key]) for key in keys]
    return all(a <= b for a, b in zip(values_left, values_right)) and any(
        a < b for a, b in zip(values_left, values_right)
    )


def pareto_flags(rows: list[dict[str, Any]], keys: tuple[str, ...] = ALL_KEYS) -> list[bool]:
    """Return minimization Pareto flags without silently imputing missing costs."""
    flags = [False] * len(rows)
    eligible = [
        index
        for index, row in enumerate(rows)
        if all(_finite(row.get(key)) for key in keys)
    ]
    for index in eligible:
        flags[index] = not any(
            other != index and _dominates(rows[other], rows[index], keys)
            for other in eligible
        )
    return flags


def _row(
    *,
    scenario: str,
    protocol: str,
    method: str,
    seed: Any,
    round_value: Any,
    objective: Any,
    elapsed_seconds: Any,
    communication_bytes: Any,
    ot_entries: Any,
    measurement_status: str,
    resource_source: str,
    objective_source: str,
    claim_tier: str,
) -> dict[str, Any]:
    return {
        "scenario": scenario,
        "protocol": protocol,
        "method": method,
        "label": METHOD_LABELS.get(method, method),
        "seed": seed,
        "round": round_value,
        "objective": float(objective),
        "elapsed_seconds": float(elapsed_seconds),
        "communication_bytes": float(communication_bytes),
        "ot_entries": float(ot_entries),
        "measurement_status": measurement_status,
        "resource_source": resource_source,
        "objective_source": objective_source,
        "claim_tier": claim_tier,
    }


def _compute_entries(run: dict[str, Any]) -> int:
    computation = dict(run.get("computation", {}))
    return int(computation.get("training_cost_entries", 0)) + int(
        computation.get("objective_cost_entries", 0)
    )


def load_gaussian_terminal(source_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metrics_path in sorted(source_root.glob("seed_*/baseline_comparison_metrics.json")):
        payload = _load_json(metrics_path)
        seed = metrics_path.parent.name.removeprefix("seed_")
        for run in payload.get("runs", []):
            method = str(run.get("method_id", ""))
            if method not in GAUSSIAN_METHODS:
                continue
            communication = dict(run.get("communication", {}))
            runtime = dict(run.get("runtime", {}))
            rows.append(
                _row(
                    scenario="gaussian_1024",
                    protocol="terminal_full_horizon",
                    method=method,
                    seed=seed,
                    round_value=run.get("computation", {}).get("rounds"),
                    objective=run.get("final_wb_objective"),
                    elapsed_seconds=runtime.get("total_seconds"),
                    communication_bytes=communication.get("communication_bytes"),
                    ot_entries=_compute_entries(run),
                    measurement_status="measured_terminal_run",
                    resource_source=str(metrics_path.relative_to(PROJECT_ROOT)),
                    objective_source=str(metrics_path.relative_to(PROJECT_ROOT)),
                    claim_tier=(
                        "controlled-baseline"
                        if method == "zhang_2023_a2dwb"
                        else "reproduction-variant"
                    ),
                )
            )
    return rows


def load_gaussian_stable_audit(resource_path: Path) -> list[dict[str, Any]]:
    """Load the old stable-round table only as an explicitly mismatched audit."""
    payload = _load_json(resource_path)
    rows: list[dict[str, Any]] = []
    for method, item in payload.get("methods", {}).items():
        if method not in GAUSSIAN_METHODS:
            continue
        objective_samples = item.get("objective", {}).get("samples", [])
        elapsed_samples = item.get("wall_clock", {}).get("samples", [])
        communication_samples = item.get("communication", {}).get("samples", [])
        compute_samples = item.get("compute", {}).get("samples", [])
        rounds = item.get("stable_round", {}).get("samples", [])
        for index, objective in enumerate(objective_samples):
            rows.append(
                _row(
                    scenario="gaussian_1024",
                    protocol="stable_round_audit_mismatched_checkpoint",
                    method=method,
                    seed=str(index),
                    round_value=rounds[index] if index < len(rounds) else None,
                    objective=objective,
                    elapsed_seconds=elapsed_samples[index],
                    communication_bytes=float(communication_samples[index]) * 8.0,
                    ot_entries=compute_samples[index],
                    measurement_status="post_hoc_or_mismatched_checkpoint",
                    resource_source=str(resource_path.relative_to(PROJECT_ROOT)),
                    objective_source=str(resource_path.relative_to(PROJECT_ROOT)),
                    claim_tier="controlled-baseline",
                )
            )
    return rows


def _mean_rows(rows: list[dict[str, Any]], *, protocol: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for method in sorted({str(row["method"]) for row in rows}):
        selected = [row for row in rows if row["method"] == method]
        if not selected:
            continue
        base = dict(selected[0])
        base.update(
            {
                "protocol": protocol,
                "seed": "mean",
                "round": float(np.mean([float(row["round"]) for row in selected])),
                "objective": float(np.mean([row["objective"] for row in selected])),
                "elapsed_seconds": float(np.mean([row["elapsed_seconds"] for row in selected])),
                "communication_bytes": float(
                    np.mean([row["communication_bytes"] for row in selected])
                ),
                "ot_entries": float(np.mean([row["ot_entries"] for row in selected])),
                "measurement_status": "measured_seed_mean",
                "resource_source": ";".join(sorted({row["resource_source"] for row in selected})),
                "objective_source": ";".join(sorted({row["objective_source"] for row in selected})),
            }
        )
        output.append(base)
    return output


def _mnist_terminal_rows(metrics_path: Path) -> list[dict[str, Any]]:
    payload = _load_json(metrics_path)
    rows: list[dict[str, Any]] = []
    for method in MNIST_METHODS:
        item = dict(payload.get("methods", {}).get(method, {}))
        if not item:
            continue
        communication = dict(item.get("communication", {}))
        computation = dict(item.get("computation", {}))
        runtime = dict(item.get("runtime", {}))
        rows.append(
            _row(
                scenario="mnist_1024",
                protocol="formal_terminal_horizon",
                method=method,
                seed=str(payload.get("seed", "unknown")),
                round_value=item.get("rounds"),
                objective=item.get("final_emd_objective"),
                elapsed_seconds=runtime.get(
                    "total_seconds",
                    payload.get("runtime_by_phase", {}).get(f"{method}_seconds"),
                ),
                communication_bytes=communication.get("communication_bytes"),
                ot_entries=computation.get("ot_cost_matrix_entries"),
                measurement_status="measured_terminal_run_different_horizons",
                resource_source=str(metrics_path.relative_to(PROJECT_ROOT)),
                objective_source=str(metrics_path.relative_to(PROJECT_ROOT)),
                claim_tier="reproduction-variant",
            )
        )
    return rows


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_mnist_probe(probe_root: Path) -> list[dict[str, Any]]:
    round_root = probe_root / "round_data"
    output: list[dict[str, Any]] = []
    paths = {
        "fixed_support": round_root / "fixed_round_metrics.jsonl",
        "fixed_78": round_root / "fixed_78_round_metrics.jsonl",
        "free_support": round_root / "free_round_metrics.jsonl",
    }
    for method, path in paths.items():
        if not path.exists():
            continue
        for raw in _read_jsonl(path):
            metric = dict(raw.get("metrics", {}))
            communication = dict(raw.get("communication_cumulative", {}))
            computation = dict(raw.get("computation_cumulative", {}))
            runtime = dict(raw.get("runtime", {}))
            elapsed = runtime.get("cumulative_elapsed_seconds")
            if elapsed is None:
                history_elapsed = raw.get("cumulative_elapsed_seconds")
                elapsed = history_elapsed
            if elapsed is None:
                continue
            output.append(
                _row(
                    scenario="mnist_1024",
                    protocol="measured_ten_round_probe",
                    method=method,
                    seed="3407",
                    round_value=int(raw.get("round", 0)) + 1,
                    objective=metric.get(
                        "estimated_consensus_barycenter_objective",
                        metric.get("estimated_global_barycenter_objective"),
                    ),
                    elapsed_seconds=elapsed,
                    communication_bytes=communication.get("communication_bytes"),
                    ot_entries=computation.get("ot_cost_matrix_entries"),
                    measurement_status="measured_per_round",
                    resource_source=str(path.relative_to(PROJECT_ROOT)),
                    objective_source=str(path.relative_to(PROJECT_ROOT)),
                    claim_tier="reproduction-variant",
                )
            )
    return output


def _annotate_frontiers(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    annotated = [dict(row) for row in rows]
    flags = {
        "pareto_objective_elapsed": pareto_flags(annotated, ("objective", "elapsed_seconds")),
        "pareto_objective_bytes": pareto_flags(annotated, ("objective", "communication_bytes")),
        "pareto_objective_ot_entries": pareto_flags(annotated, ("objective", "ot_entries")),
        "pareto_all_four": pareto_flags(annotated, ALL_KEYS),
    }
    for index, row in enumerate(annotated):
        for name, values in flags.items():
            row[name] = bool(values[index])
    return annotated


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "scenario",
        "protocol",
        "method",
        "label",
        "seed",
        "round",
        "objective",
        "elapsed_seconds",
        "communication_bytes",
        "ot_entries",
        "measurement_status",
        "resource_source",
        "objective_source",
        "claim_tier",
        "pareto_objective_elapsed",
        "pareto_objective_bytes",
        "pareto_objective_ot_entries",
        "pareto_all_four",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def _plot(rows: list[dict[str, Any]], path: Path, *, title: str) -> None:
    if not rows:
        return
    colors = {
        method: color
        for method, color in zip(
            sorted({str(row["method"]) for row in rows}),
            ("#b23a48", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"),
        )
    }
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), constrained_layout=True)
    x_specs = (
        ("elapsed_seconds", "Actual elapsed time (s)"),
        ("communication_bytes", "Transmitted bytes"),
        ("ot_entries", "Processed OT entries"),
    )
    for axis, (x_key, xlabel) in zip(axes, x_specs):
        for method in sorted({str(row["method"]) for row in rows}):
            selected = sorted(
                [row for row in rows if row["method"] == method],
                key=lambda row: float(row["round"]),
            )
            x = np.asarray([float(row[x_key]) for row in selected], dtype=float)
            y = np.asarray([float(row["objective"]) for row in selected], dtype=float)
            axis.plot(x, y, color=colors[method], alpha=0.45, linewidth=1.2)
            axis.scatter(
                x,
                y,
                color=colors[method],
                s=24,
                alpha=0.82,
                label=METHOD_LABELS.get(method, method),
            )
            frontier = [row for row in selected if row.get("pareto_all_four")]
            if frontier:
                axis.scatter(
                    [float(row[x_key]) for row in frontier],
                    [float(row["objective"]) for row in frontier],
                    facecolors="none",
                    edgecolors="black",
                    linewidths=1.0,
                    s=80,
                )
        axis.set_xscale("log")
        axis.set_xlabel(xlabel)
        axis.set_ylabel("WB objective (lower is better)")
        axis.grid(True, which="both", alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle(title)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _write_report(path: Path, datasets: dict[str, list[dict[str, Any]]]) -> None:
    def fmt(value: Any) -> str:
        return f"{float(value):.6g}"

    lines = [
        "# Measured Pareto efficiency audit",
        "",
        "All four Pareto dimensions are minimized: exact WB objective, actual elapsed seconds, transmitted bytes, and processed OT cost-matrix entries. A point is on the 4D frontier when no other point is weakly better in every dimension and strictly better in at least one.",
        "",
        "## Primary measured slices",
        "",
        "The Gaussian ten-round rows and MNIST ten-round rows are the primary measured evidence. They use actual method-loop wall-clock and protocol-counted cumulative resources; no linear horizon scaling is used.",
        "",
        "### Gaussian 1024-agent, ten-round endpoint means",
        "",
        "| Method | WB objective | Seconds | Bytes | OT entries | 4D Pareto |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for row in datasets["gaussian_ten_round_measured"]:
        lines.append(
            f"| {row['label']} | {fmt(row['objective'])} | {fmt(row['elapsed_seconds'])} | {fmt(row['communication_bytes'])} | {fmt(row['ot_entries'])} | {'yes' if row['pareto_all_four'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "### MNIST 1024-agent, round-10 endpoint",
            "",
            "| Method | WB objective | Seconds | Bytes | OT entries | 4D Pareto |",
            "|---|---:|---:|---:|---:|:---:|",
        ]
    )
    for method in MNIST_METHODS:
        candidates = [
            row
            for row in datasets["mnist_ten_round_measured"]
            if row["method"] == method and int(row["round"]) == 10
        ]
        if not candidates:
            continue
        row = candidates[0]
        lines.append(
            f"| {row['label']} | {fmt(row['objective'])} | {fmt(row['elapsed_seconds'])} | {fmt(row['communication_bytes'])} | {fmt(row['ot_entries'])} | {'yes' if row['pareto_all_four'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "- The Gaussian full-horizon table is a same-500-round measured endpoint comparison. It does not claim equal objective precision or a common stopping threshold.",
            "- The existing Gaussian stable-round resource table is retained only as an audit slice: original-four timing is a controlled estimate, and objective/resource checkpoints are not treated as a common measured threshold.",
            "- The formal MNIST 5,000-round fixed-support versus 100-round free-support totals are retained only as unequal-horizon terminal evidence. They are excluded from the primary Pareto headline.",
            "- A2DWB remains a controlled baseline and is not mixed into the primary four-method Gaussian ten-round probe.",
            "",
            "Generated artifacts: `pareto_points.csv`, `pareto_points.json`, `pareto_frontier_primary_measured.csv`, `pareto_frontier_all_four.csv`, `gaussian_terminal_pareto.(png|pdf)`, and `mnist_ten_round_pareto.(png|pdf)`.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build measured Pareto frontiers from existing experiment artifacts.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "pareto_analysis")
    parser.add_argument(
        "--gaussian-source-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "figure3_added_baselines" / "source_metrics",
    )
    parser.add_argument(
        "--gaussian-stable-resource-table",
        type=Path,
        default=PROJECT_ROOT
        / "outputs"
        / "figure3_added_baselines"
        / "final_figure"
        / "decentralized_baseline_appendix_resource_table.json",
    )
    parser.add_argument(
        "--gaussian-probe-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "gaussian_pareto_probe_1024",
    )
    parser.add_argument(
        "--mnist-formal-metrics",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "mnist_fixed_vs_free_formal_1024" / "metrics.json",
    )
    parser.add_argument(
        "--mnist-probe-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "mnist_pareto_probe_1024_v2",
    )
    args = parser.parse_args()
    output_dir = _project_path(args.output_dir)
    gaussian_source_root = _project_path(args.gaussian_source_root)
    gaussian_stable_resource_table = _project_path(args.gaussian_stable_resource_table)
    gaussian_probe_root = _project_path(args.gaussian_probe_root)
    mnist_formal_metrics = _project_path(args.mnist_formal_metrics)
    mnist_probe_root = _project_path(args.mnist_probe_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    gaussian_terminal = load_gaussian_terminal(gaussian_source_root)
    gaussian_terminal_mean = _mean_rows(
        gaussian_terminal,
        protocol="terminal_full_horizon_seed_mean",
    )
    gaussian_stable = load_gaussian_stable_audit(gaussian_stable_resource_table)
    gaussian_probe = load_gaussian_terminal(gaussian_probe_root) if gaussian_probe_root.exists() else []
    gaussian_probe = [
        dict(row, protocol="measured_ten_round_probe")
        for row in gaussian_probe
    ]
    gaussian_probe_mean = _mean_rows(gaussian_probe, protocol="measured_ten_round_probe_seed_mean") if gaussian_probe else []

    mnist_terminal = _mnist_terminal_rows(mnist_formal_metrics)
    mnist_probe = load_mnist_probe(mnist_probe_root) if mnist_probe_root.exists() else []

    datasets = {
        "gaussian_terminal_measured": _annotate_frontiers(gaussian_terminal_mean),
        "gaussian_ten_round_measured": _annotate_frontiers(gaussian_probe_mean),
        "gaussian_stable_audit_not_primary": _annotate_frontiers(gaussian_stable),
        "mnist_formal_terminal_not_common_horizon": _annotate_frontiers(mnist_terminal),
        "mnist_ten_round_measured": _annotate_frontiers(mnist_probe),
    }
    all_rows: list[dict[str, Any]] = []
    for name, rows in datasets.items():
        for row in rows:
            row["dataset_slice"] = name
            all_rows.append(row)

    _write_csv(output_dir / "pareto_points.csv", all_rows)
    (output_dir / "pareto_points.json").write_text(
        json.dumps(all_rows, indent=2, sort_keys=True), encoding="utf-8"
    )
    primary_slices = {"gaussian_ten_round_measured", "mnist_ten_round_measured"}
    primary_frontier_rows = [
        row
        for row in all_rows
        if row.get("dataset_slice") in primary_slices and bool(row.get("pareto_all_four", False))
    ]
    frontier_rows = [row for row in all_rows if bool(row.get("pareto_all_four", False))]
    _write_csv(output_dir / "pareto_frontier_primary_measured.csv", primary_frontier_rows)
    _write_csv(output_dir / "pareto_frontier_all_four.csv", frontier_rows)

    summary = {
        "schema_version": 1,
        "claim_tier": "reproduction_variant",
        "definition": {
            "direction": "minimize WB objective, actual elapsed seconds, transmitted bytes, and processed OT entries",
            "dominance": "weakly no worse in every listed dimension and strictly better in at least one",
            "primary_slices": ["gaussian_ten_round_measured", "mnist_ten_round_measured"],
        },
        "evidence_boundaries": [
            {
                "slice": "gaussian_terminal_measured",
                "status": "measured",
                "note": "Each method is evaluated at its actual 500-round terminal checkpoint; this is a same-horizon endpoint Pareto, not a common-objective-threshold stopping comparison.",
            },
            {
                "slice": "gaussian_ten_round_measured",
                "status": "measured",
                "note": "Each point is the actual endpoint of a ten-round run on the original 1024-agent Gaussian scene.",
            },
            {
                "slice": "gaussian_stable_audit_not_primary",
                "status": "not_primary",
                "note": "The existing stable-round table combines post-hoc resource checkpoints with objective values at the 500-round checkpoint and estimated timing for the original four methods; it is retained only as an audit comparison.",
            },
            {
                "slice": "mnist_formal_terminal_not_common_horizon",
                "status": "not_primary",
                "note": "The formal MNIST paths use 5,000 fixed-support rounds versus 100 free-support rounds; actual totals are reported but are not presented as equal-precision complexity.",
            },
            {
                "slice": "mnist_ten_round_measured",
                "status": "measured",
                "note": "All three MNIST methods use exactly ten real rounds, with per-round cumulative elapsed time, bytes, and OT entries.",
            },
        ],
        "source_artifacts": {
            "gaussian_source_root": str(gaussian_source_root.relative_to(PROJECT_ROOT)),
            "gaussian_stable_resource_table": str(gaussian_stable_resource_table.relative_to(PROJECT_ROOT)),
            "gaussian_probe_root": str(gaussian_probe_root.relative_to(PROJECT_ROOT)),
            "mnist_formal_metrics": str(mnist_formal_metrics.relative_to(PROJECT_ROOT)),
            "mnist_probe_root": str(mnist_probe_root.relative_to(PROJECT_ROOT)),
        },
        "counts": {name: len(rows) for name, rows in datasets.items()},
        "primary_frontier_count": len(primary_frontier_rows),
        "frontier_count": len(frontier_rows),
        "status": "complete" if gaussian_probe and mnist_probe else "partial_waiting_for_measured_probes",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    if datasets["gaussian_terminal_measured"]:
        _plot(
            datasets["gaussian_terminal_measured"],
            output_dir / "gaussian_terminal_pareto.png",
            title="Gaussian 1024-agent: measured terminal Pareto comparison",
        )
    if datasets["mnist_ten_round_measured"]:
        _plot(
            datasets["mnist_ten_round_measured"],
            output_dir / "mnist_ten_round_pareto.png",
            title="MNIST 1024-agent: measured ten-round Pareto comparison",
        )
    _write_report(output_dir / "pareto_report.md", datasets)
    print(json.dumps({"output_dir": str(output_dir), "status": summary["status"], "counts": summary["counts"]}, indent=2))


if __name__ == "__main__":
    main()
