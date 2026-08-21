from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import scipy
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SRC = PROJECT_ROOT / "src"
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from decentralized_wb.centralized_fixed_support import (  # noqa: E402
    solve_centralized_fixed_support_lp,
)
from decentralized_wb.distributions import DiscreteMeasure  # noqa: E402
from decentralized_wb.experiment_artifacts import regular_grid_support  # noqa: E402
from decentralized_wb.metrics import estimated_consensus_barycenter_objective  # noqa: E402


KROSHNIN_METHOD_ID = "kroshnin_2019_accelerated_dual"


def _relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_measures(support_path: Path, weight_path: Path) -> list[DiscreteMeasure]:
    supports = np.load(support_path, allow_pickle=False)
    weights = np.load(weight_path, allow_pickle=False)
    if supports.ndim != 3 or weights.ndim != 2:
        raise ValueError("measure arrays must have shapes [n, q, d] and [n, q]")
    if supports.shape[:2] != weights.shape:
        raise ValueError("measure support and weight shapes do not match")
    return [
        DiscreteMeasure(support=supports[index], weights=weights[index])
        for index in range(supports.shape[0])
    ]


def _load_comparison_values(config: dict[str, Any]) -> dict[int, dict[str, float]]:
    seeds = [int(seed) for seed in config["seeds"]]
    template = str(config["inputs"]["decentralized_metrics_template"])
    exact_path = PROJECT_ROOT / str(config["inputs"]["exact_aggregation_summary"])
    exact_records = json.loads(exact_path.read_text(encoding="utf-8"))["records"]
    exact_by_seed = {
        int(record["seed"]): float(record["final_objective"])
        for record in exact_records
    }

    nodewise_path = PROJECT_ROOT / str(config["inputs"]["nodewise_seed_table"])
    with nodewise_path.open("r", encoding="utf-8", newline="") as handle:
        nodewise_rows = list(csv.DictReader(handle))
    nodewise_by_seed = {
        int(row["seed"]): row
        for row in nodewise_rows
        if str(row["state"]).startswith("fixed_s3:terminal_original")
    }
    final_consensus_by_seed = {
        int(row["seed"]): row
        for row in nodewise_rows
        if str(row["state"]).startswith("fixed_s3:terminal_final_consensus")
    }

    values: dict[int, dict[str, float]] = {}
    for seed in seeds:
        metrics_path = PROJECT_ROOT / template.format(seed=seed)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        fixed_run = next(
            run for run in metrics["runs"] if run["method_id"] == KROSHNIN_METHOD_ID
        )
        node_row = nodewise_by_seed[seed]
        final_row = final_consensus_by_seed[seed]
        values[seed] = {
            "best_decentralized_fixed_eval_objective": float(
                fixed_run["final_wb_objective"]
            ),
            "exact_aggregation_free_eval_objective": exact_by_seed[seed],
            "finite_gossip_oracle_eval_objective": float(node_row["oracle_F_bar"]),
            "finite_gossip_mean_node_eval_objective": float(node_row["node_F_mean"]),
            "final_consensus_mean_node_eval_objective": float(final_row["node_F_mean"]),
        }
    return values


def _mean_std(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "sample_std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
    }


def _load_nodewise_aggregate(config: dict[str, Any]) -> dict[str, dict[str, str]]:
    path = PROJECT_ROOT / str(config["inputs"]["nodewise_aggregate_table"])
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        str(row["state"]): row
        for row in rows
        if row["dataset"] == "gaussian" and row["variant"] == "fixed_s3"
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    objective_fields = (
        "centralized_fixed_train_objective",
        "centralized_fixed_eval_objective",
        "histogram_mean_eval_objective",
        "best_decentralized_fixed_eval_objective",
        "exact_aggregation_free_eval_objective",
        "finite_gossip_oracle_eval_objective",
        "finite_gossip_mean_node_eval_objective",
        "final_consensus_mean_node_eval_objective",
        "representation_gain",
        "fixed_solver_optimization_gap",
        "evaluator_readout_decentralization_gap",
        "node_held_decentralization_gap",
        "final_consensus_decentralization_gap",
    )
    return {
        "seed_count": len(rows),
        "seeds": [int(row["seed"]) for row in rows],
        "metrics": {
            field: _mean_std([float(row[field]) for row in rows])
            for field in objective_fields
        },
        "all_lp_optimal": all(bool(row["lp_success"]) for row in rows),
        "maximum_lp_equality_residual": max(
            float(row["lp_maximum_equality_residual"]) for row in rows
        ),
        "maximum_lp_simplex_sum_error": max(
            float(row["lp_simplex_sum_error"]) for row in rows
        ),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_aggregate_csv(path: Path, aggregate: dict[str, Any]) -> None:
    rows = [
        {"metric": name, "mean": values["mean"], "sample_std": values["sample_std"]}
        for name, values in aggregate["metrics"].items()
    ]
    _write_csv(path, rows)


def _fmt(metric: dict[str, float], digits: int = 7) -> str:
    return f"${metric['mean']:.{digits}f} \\pm {metric['sample_std']:.{digits}f}$"


def _write_latex(
    path: Path,
    aggregate: dict[str, Any],
    nodewise: dict[str, dict[str, str]],
) -> None:
    metrics = aggregate["metrics"]
    terminal = nodewise["terminal_original"]
    final_consensus = nodewise["terminal_final_consensus"]

    def cell(row: dict[str, str], field: str, digits: int = 7) -> str:
        mean = float(row[f"{field}_mean"])
        std = float(row[f"{field}_std_sample"])
        return f"${mean:.{digits}f} \\pm {std:.{digits}f}$"

    def communication_gb(row: dict[str, str]) -> str:
        mean = float(row["total_deployment_communication_bytes_mean"]) / 1.0e9
        std = float(row["total_deployment_communication_bytes_std_sample"]) / 1.0e9
        return f"${mean:.3f} \\pm {std:.3f}$"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\renewcommand{\arraystretch}{1.18}",
        (
            r"\caption{\textbf{Gaussian representation, optimization, and "
            r"decentralization decomposition.} All values are exact-EMD "
            r"evaluation objectives, reported as mean $\pm$ sample standard "
            r"deviation over five matched seeds. The centralized fixed-support "
            r"row is obtained by solving the common $8\times8$-grid weight "
            r"problem as a sparse linear program to numerical optimality.}"
        ),
        r"\label{tab:gaussian_representation_decentralization}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}l l c l@{}}",
        r"\toprule",
        r"\multicolumn{4}{@{}l}{\textbf{Panel A: representation and optimization decomposition}} \\",
        r"\midrule",
        r"\textbf{Support / aggregation} & \textbf{Quantity} & \textbf{WB objective or gap} & \textbf{Interpretation} \\",
        r"\midrule",
        "Fixed $8\\times8$ grid, centralized LP & $F^\\star_{\\mathrm{fix}}$ & "
        + _fmt(metrics["centralized_fixed_eval_objective"])
        + r" & Fixed-support capacity control \\",
        "Fixed $8\\times8$ grid, best method by five-seed mean (Kroshnin) & $F(a_{\\mathrm{Kroshnin}})$ & "
        + _fmt(metrics["best_decentralized_fixed_eval_objective"])
        + r" & Includes fixed-solver optimization error \\",
        "Movable support, exact-aggregation ITG & $F(B_{\\mathrm{EA}})$ & "
        + _fmt(metrics["exact_aggregation_free_eval_objective"])
        + r" & Matched free-support reference \\",
        "Movable support, finite-gossip ITG & $F(\\bar B)$ & "
        + _fmt(metrics["finite_gossip_oracle_eval_objective"])
        + r" & Evaluator-only readout \\",
        "Movable support, finite-gossip ITG & $n^{-1}\\sum_iF(B_i)$ & "
        + _fmt(metrics["finite_gossip_mean_node_eval_objective"])
        + r" & Actual node-held outputs \\",
        "Movable support, plus 45 final gossip steps & $n^{-1}\\sum_iF(B_i^{\\mathrm{final}})$ & "
        + _fmt(metrics["final_consensus_mean_node_eval_objective"])
        + r" & Charged deployable consensus \\",
        r"\midrule",
        "Representation gain & $F^\\star_{\\mathrm{fix}}-F(B_{\\mathrm{EA}})$ & "
        + _fmt(metrics["representation_gain"])
        + r" & Isolates support mobility \\",
        "Fixed-solver optimization gap & $F(a_{\\mathrm{Kroshnin}})-F^\\star_{\\mathrm{fix}}$ & "
        + _fmt(metrics["fixed_solver_optimization_gap"])
        + r" & Error not attributable to representation \\",
        "Evaluator-readout decentralization gap & $F(\\bar B)-F(B_{\\mathrm{EA}})$ & "
        + _fmt(metrics["evaluator_readout_decentralization_gap"], digits=9)
        + r" & Requires evaluator aggregation \\",
        "Node-held decentralization gap & $n^{-1}\\sum_iF(B_i)-F(B_{\\mathrm{EA}})$ & "
        + _fmt(metrics["node_held_decentralization_gap"])
        + r" & Before final consensus \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\vspace{0.6em}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}l c c c c c c@{}}",
        r"\toprule",
        r"\multicolumn{7}{@{}l}{\textbf{Panel B: evaluator-only versus node-held output quality}} \\",
        r"\midrule",
        r"\textbf{Finite-gossip output} & $F(\bar B)$ & Mean $F(B_i)$ & Median $F(B_i)$ & Worst $F(B_i)$ & Norm. disagreement & Total comm. (GB) \\",
        r"\midrule",
        "Original terminal, fixed $S=3$ & "
        + cell(terminal, "oracle_F_bar")
        + " & "
        + cell(terminal, "node_F_mean")
        + " & "
        + cell(terminal, "node_F_median")
        + " & "
        + cell(terminal, "node_F_max")
        + " & "
        + cell(terminal, "normalized_disagreement_rms", digits=6)
        + " & "
        + communication_gb(terminal)
        + r" \\",
        "Plus 45-step final consensus & "
        + cell(final_consensus, "oracle_F_bar")
        + " & "
        + cell(final_consensus, "node_F_mean")
        + " & "
        + cell(final_consensus, "node_F_median")
        + " & "
        + cell(final_consensus, "node_F_max")
        + " & "
        + cell(final_consensus, "normalized_disagreement_rms", digits=9)
        + " & "
        + communication_gb(final_consensus)
        + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\end{table*}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_report(path: Path, aggregate: dict[str, Any]) -> None:
    m = aggregate["metrics"]
    text = f"""# Gaussian centralized fixed-support oracle

Status: complete controlled baseline over five frozen Gaussian seeds.

The common 64-location 8x8 grid weight problem was solved as one sparse linear
program per seed. The LP optimizes the training measures; every value used in
the paper decomposition is then recomputed on the independent evaluation
measures with exact EMD.

## Main result

- Centralized fixed-support evaluation objective: {m['centralized_fixed_eval_objective']['mean']:.12g} +/- {m['centralized_fixed_eval_objective']['sample_std']:.12g}
- Exact-aggregation free-support evaluation objective: {m['exact_aggregation_free_eval_objective']['mean']:.12g} +/- {m['exact_aggregation_free_eval_objective']['sample_std']:.12g}
- Representation gain: {m['representation_gain']['mean']:.12g} +/- {m['representation_gain']['sample_std']:.12g}
- Best fixed-support decentralized method by five-seed mean (Kroshnin) evaluation objective: {m['best_decentralized_fixed_eval_objective']['mean']:.12g} +/- {m['best_decentralized_fixed_eval_objective']['sample_std']:.12g}
- Fixed-solver optimization gap: {m['fixed_solver_optimization_gap']['mean']:.12g} +/- {m['fixed_solver_optimization_gap']['sample_std']:.12g}
- Evaluator-readout decentralization gap: {m['evaluator_readout_decentralization_gap']['mean']:.12g} +/- {m['evaluator_readout_decentralization_gap']['sample_std']:.12g}
- Node-held decentralization gap: {m['node_held_decentralization_gap']['mean']:.12g} +/- {m['node_held_decentralization_gap']['sample_std']:.12g}

## Claim boundary

This is a controlled baseline for the paper's 1,024-agent reproduction variant,
not a paper-exact reproduction of an upstream centralized experiment. The
network-average finite-gossip value remains evaluator-only; the node-held and
charged-final-consensus rows are separate deployment diagnostics.
"""
    path.write_text(text, encoding="utf-8")


def _write_aggregate_artifacts(
    config_path: Path,
    config: dict[str, Any],
    output_dir: Path,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    rows = sorted(rows, key=lambda row: int(row["seed"]))
    _write_csv(output_dir / "per_seed_results.csv", rows)
    aggregate = _aggregate(rows)
    _write_aggregate_csv(output_dir / "aggregate_metrics.csv", aggregate)
    nodewise = _load_nodewise_aggregate(config)
    input_paths = [
        PROJECT_ROOT / str(config["inputs"]["exact_aggregation_summary"]),
        PROJECT_ROOT / str(config["inputs"]["nodewise_seed_table"]),
        PROJECT_ROOT / str(config["inputs"]["nodewise_aggregate_table"]),
    ]
    input_paths.extend(
        PROJECT_ROOT
        / str(config["inputs"]["decentralized_metrics_template"]).format(seed=seed)
        for seed in config["seeds"]
    )
    manifest = {
        "schema_version": 1,
        "experiment": config["experiment"],
        "claim_tier": config["claim_tier"],
        "status": "completed",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "config": _relative(config_path),
        "config_sha256": _sha256(config_path),
        "protocol": config["protocol"],
        "solver": config["solver"],
        "execution": config["execution"],
        "input_sha256": {_relative(path): _sha256(path) for path in input_paths},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "aggregate": aggregate,
        "artifacts": {
            "per_seed_results": _relative(output_dir / "per_seed_results.csv"),
            "aggregate_metrics": _relative(output_dir / "aggregate_metrics.csv"),
            "latex_table": _relative(output_dir / "gaussian_objective_decomposition.tex"),
            "report": _relative(output_dir / "RESULTS.md"),
        },
    }
    _write_latex(
        output_dir / "gaussian_objective_decomposition.tex", aggregate, nodewise
    )
    _write_report(output_dir / "RESULTS.md", aggregate)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def aggregate_existing(config_path: Path) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("experiment") != "gaussian_centralized_fixed_support_oracle":
        raise ValueError("unexpected experiment config")
    output_dir = PROJECT_ROOT / str(config["output_dir"])
    rows = []
    for seed in (int(value) for value in config["seeds"]):
        result_path = output_dir / "per_seed" / f"seed_{seed}" / "result.json"
        if not result_path.is_file():
            raise FileNotFoundError(f"missing seed result: {result_path}")
        evidence = json.loads(result_path.read_text(encoding="utf-8"))
        if evidence.get("status") != "completed" or not evidence["row"]["lp_success"]:
            raise RuntimeError(f"seed {seed} is not a completed optimal result")
        rows.append(evidence["row"])
    return _write_aggregate_artifacts(config_path, config, output_dir, rows)


def run(
    config_path: Path,
    selected_seeds: list[int] | None = None,
    *,
    write_aggregate: bool = True,
) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("experiment") != "gaussian_centralized_fixed_support_oracle":
        raise ValueError("unexpected experiment config")
    seeds = [int(seed) for seed in config["seeds"]]
    if selected_seeds is not None:
        unknown = sorted(set(selected_seeds) - set(seeds))
        if unknown:
            raise ValueError(f"selected seeds are outside the frozen roster: {unknown}")
        seeds = [seed for seed in seeds if seed in set(selected_seeds)]

    output_dir = PROJECT_ROOT / str(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    per_seed_dir = output_dir / "per_seed"
    per_seed_dir.mkdir(parents=True, exist_ok=True)
    comparison = _load_comparison_values(config)
    protocol = config["protocol"]
    fixed_support = regular_grid_support(
        protocol["fixed_support_domain"],
        tuple(int(value) for value in protocol["fixed_support_shape"]),
    )

    rows: list[dict[str, Any]] = []
    dataset_root = PROJECT_ROOT / str(config["inputs"]["dataset_root"])
    for seed in seeds:
        seed_dir = per_seed_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        dataset_dir = dataset_root / f"seed_{seed}" / "dataset"
        train_support_path = dataset_dir / "train_measure_supports.npy"
        train_weight_path = dataset_dir / "train_measure_weights.npy"
        eval_support_path = dataset_dir / "eval_measure_supports.npy"
        eval_weight_path = dataset_dir / "eval_measure_weights.npy"
        train_measures = _load_measures(train_support_path, train_weight_path)
        eval_measures = _load_measures(eval_support_path, eval_weight_path)
        if len(train_measures) != int(protocol["train_measure_count"]):
            raise ValueError("unexpected training measure count")
        if len(eval_measures) != int(protocol["evaluation_measure_count"]):
            raise ValueError("unexpected evaluation measure count")

        solver_cfg = config["solver"]
        result = solve_centralized_fixed_support_lp(
            fixed_support,
            train_measures,
            primal_feasibility_tolerance=float(
                solver_cfg["primal_feasibility_tolerance"]
            ),
            dual_feasibility_tolerance=float(
                solver_cfg["dual_feasibility_tolerance"]
            ),
            ipm_optimality_tolerance=float(
                solver_cfg["ipm_optimality_tolerance"]
            ),
        )
        exact_train = estimated_consensus_barycenter_objective(
            fixed_support,
            result.weights,
            train_measures,
            solver="emd",
            num_workers=int(config["execution"]["evaluation_workers"]),
            audit_scope="exact_emd_evaluation",
            allow_emd_fallback=False,
        )
        exact_eval = estimated_consensus_barycenter_objective(
            fixed_support,
            result.weights,
            eval_measures,
            solver="emd",
            num_workers=int(config["execution"]["evaluation_workers"]),
            audit_scope="exact_emd_evaluation",
            allow_emd_fallback=False,
        )
        histogram_weights = np.mean(
            np.stack([measure.weights for measure in train_measures], axis=0), axis=0
        )
        histogram_eval = estimated_consensus_barycenter_objective(
            fixed_support,
            histogram_weights,
            eval_measures,
            solver="emd",
            num_workers=int(config["execution"]["evaluation_workers"]),
            audit_scope="exact_emd_evaluation",
            allow_emd_fallback=False,
        )
        existing = comparison[seed]
        row = {
            "seed": seed,
            "centralized_fixed_train_objective": exact_train,
            "centralized_fixed_eval_objective": exact_eval,
            "histogram_mean_eval_objective": histogram_eval,
            **existing,
            "representation_gain": exact_eval
            - existing["exact_aggregation_free_eval_objective"],
            "fixed_solver_optimization_gap": existing[
                "best_decentralized_fixed_eval_objective"
            ]
            - exact_eval,
            "evaluator_readout_decentralization_gap": existing[
                "finite_gossip_oracle_eval_objective"
            ]
            - existing["exact_aggregation_free_eval_objective"],
            "node_held_decentralization_gap": existing[
                "finite_gossip_mean_node_eval_objective"
            ]
            - existing["exact_aggregation_free_eval_objective"],
            "final_consensus_decentralization_gap": existing[
                "final_consensus_mean_node_eval_objective"
            ]
            - existing["exact_aggregation_free_eval_objective"],
            "lp_success": result.success,
            "lp_status": result.status,
            "lp_iterations": result.iterations,
            "lp_runtime_seconds": result.runtime_seconds,
            "lp_objective": result.objective,
            "lp_exact_train_objective_delta": exact_train - result.objective,
            "lp_variable_count": result.variable_count,
            "lp_equality_constraint_count": result.equality_constraint_count,
            "lp_equality_nonzero_count": result.equality_nonzero_count,
            "lp_maximum_equality_residual": result.maximum_equality_residual,
            "lp_simplex_sum_error": result.simplex_sum_error,
            "lp_minimum_weight": result.minimum_weight,
        }
        np.save(seed_dir / "centralized_fixed_weights.npy", result.weights)
        evidence = {
            "schema_version": 1,
            "experiment": config["experiment"],
            "claim_tier": config["claim_tier"],
            "seed": seed,
            "status": "completed",
            "solver": result.solver,
            "solver_message": result.message,
            "row": row,
            "inputs": {
                _relative(path): _sha256(path)
                for path in (
                    train_support_path,
                    train_weight_path,
                    eval_support_path,
                    eval_weight_path,
                )
            },
            "artifacts": {
                "weights": _relative(seed_dir / "centralized_fixed_weights.npy")
            },
        }
        (seed_dir / "result.json").write_text(
            json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        rows.append(row)

    aggregate = _aggregate(rows)
    if write_aggregate:
        return _write_aggregate_artifacts(config_path, config, output_dir, rows)
    return {"aggregate": aggregate}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Solve the Gaussian centralized fixed-support WB oracle."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT
        / "configs"
        / "gaussian_centralized_fixed_support_oracle_1024.yaml",
    )
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument(
        "--seed-only",
        action="store_true",
        help="write only independent per-seed evidence; safe for parallel launches",
    )
    parser.add_argument(
        "--aggregate-existing",
        action="store_true",
        help="aggregate the complete frozen roster from existing per-seed evidence",
    )
    args = parser.parse_args()
    if args.aggregate_existing:
        if args.seed or args.seed_only:
            parser.error("--aggregate-existing cannot be combined with seed options")
        manifest = aggregate_existing(args.config)
    else:
        if args.seed_only and not args.seed:
            parser.error("--seed-only requires at least one --seed")
        manifest = run(args.config, args.seed, write_aggregate=not args.seed_only)
    print(json.dumps(manifest["aggregate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
