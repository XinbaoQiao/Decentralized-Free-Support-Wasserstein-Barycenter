"""Run the own-method fixed-depth versus increasing-depth comparison.

The base configuration is the existing Figure 3/1024-agent configuration.
Only the gossip-depth schedule is changed between variants.  Each completed
round is flushed to both CSV and JSONL so a detached run remains inspectable.
"""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (SCRIPT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from decentralized_wb.experiment_artifacts import (  # noqa: E402
    directed_message_count,
    jsonable,
    regular_grid_support,
)
from decentralized_wb.graph import build_graph_topology  # noqa: E402
from decentralized_wb.metrics import estimated_consensus_barycenter_objective  # noqa: E402
from decentralized_wb.mixing import build_mixing_matrix, check_mixing_matrix  # noqa: E402
from decentralized_wb.ot_solver import get_ot_solver_audit, reset_ot_solver_audit  # noqa: E402
from decentralized_wb.runner import (  # noqa: E402
    InterpolateThenGossipRunner,
    build_gossip_steps_schedule,
)
from run_decentralized_baseline_comparison import (  # noqa: E402
    OURS_METHOD_ID,
    _build_kroshnin_dataset,
    _initial_itg_support,
    _load_config,
    _resolve_config,
)
from decentralized_wb.experiment_artifacts import apply_override  # noqa: E402


MANIFEST_FILENAME = "manifest.json"
COMPARISON_JSON_FILENAME = "comparison_summary.json"
COMPARISON_CSV_FILENAME = "comparison_summary.csv"
ROUND_COLUMNS = (
    "variant",
    "seed",
    "round_index",
    "round_number",
    "gossip_depth",
    "eta",
    "barycenter_objective",
    "runner_diagnostic_objective",
    "support_motion_squared",
    "support_motion_rms",
    "stationarity_residual",
    "consensus_error_squared",
    "consensus_error_rms",
    "local_interpolation_residual",
    "gossip_equivalence_error",
    "directed_messages",
    "communication_scalars",
    "communication_bytes",
    "cumulative_gossip_depth",
    "cumulative_communication_scalars",
    "cumulative_communication_bytes",
    "elapsed_seconds",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(jsonable(payload), sort_keys=False), encoding="utf-8")


def _resolve_project_path(value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_theory_config(path: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    theory = _load_config(path)
    base_value = theory.get("base_config", "configs/decentralized_baseline_objective_curves_1024.yaml")
    base_path = _resolve_project_path(base_value)
    base_config = _load_config(base_path)
    return theory, base_config, base_path


def _variant_specs(theory: dict[str, Any], base_config: dict[str, Any]) -> list[dict[str, Any]]:
    configured = theory.get("variants")
    if configured is None:
        configured = [
            {"name": "fixed_s3", "schedule": "constant", "gossip_steps": 3},
            {"name": "increasing_log_squared", "schedule": "log_squared", "gossip_steps": 3},
        ]
    if not isinstance(configured, list) or not configured:
        raise ValueError("variants must be a non-empty list")
    base_steps = int(dict(base_config.get("budget", {})).get("gossip_steps", 3))
    base_topology = str(dict(base_config.get("graph", {})).get("topology", "exponential"))
    variants: list[dict[str, Any]] = []
    names: set[str] = set()
    for item in configured:
        if not isinstance(item, dict):
            raise ValueError("each variant must be a mapping")
        variant = dict(item)
        name = str(variant.get("name", "")).strip()
        if not name or name in names or "/" in name or "\\" in name:
            raise ValueError(f"variant name must be unique and path-safe: {name!r}")
        schedule = str(variant.get("schedule", "constant")).strip()
        steps = int(variant.get("gossip_steps", base_steps))
        topology = str(variant.get("topology", base_topology)).strip()
        if steps < 0:
            raise ValueError("variant gossip_steps must be nonnegative")
        # Validate the schedule before any expensive dataset construction.
        build_gossip_steps_schedule(schedule, fixed_steps=steps)
        if not topology:
            raise ValueError("variant topology must be non-empty")
        variant.update(
            {
                "name": name,
                "schedule": schedule,
                "gossip_steps": steps,
                "topology": topology,
            }
        )
        variants.append(variant)
        names.add(name)
    return variants


def _seed_list(theory: dict[str, Any], base_config: dict[str, Any]) -> list[int]:
    configured = theory.get("seeds")
    if configured is None:
        configured = dict(base_config.get("seed_sweep", {})).get("seeds", [base_config.get("seed", 3407)])
    if not isinstance(configured, (list, tuple)) or not configured:
        raise ValueError("seeds must be a non-empty sequence")
    seeds = [int(value) for value in configured]
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    return seeds


def _seed_config(base_config: dict[str, Any], seed: int) -> dict[str, Any]:
    config = deepcopy(base_config)
    config["seed"] = int(seed)
    config.setdefault("measure_setting", {})
    config["measure_setting"]["data_seed"] = int(seed)
    config["measure_setting"]["train_sample_seed"] = int(seed) + 1
    config["measure_setting"]["eval_sample_seed"] = int(seed) + 2
    config.setdefault("graph", {})
    config["graph"]["seed"] = int(seed) + 20
    return config


def _round_row(
    *,
    variant_name: str,
    seed: int,
    round_result: Any,
    barycenter_objective: float,
    directed_per_gossip: int,
    payload_dim: int,
    cumulative_gossip_depth: int,
    cumulative_communication_scalars: int,
    cumulative_communication_bytes: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    metrics = round_result.metrics
    motion_squared = float(metrics["successive_update_residual"])
    consensus_squared = float(metrics["consensus_residual"])
    depth = int(round_result.gossip_steps)
    per_round_directed = int(directed_per_gossip * depth)
    per_round_scalars = int(per_round_directed * payload_dim)
    per_round_bytes = int(per_round_scalars * 8)
    return {
        "variant": variant_name,
        "seed": int(seed),
        "round_index": int(round_result.round_idx),
        "round_number": int(round_result.round_idx) + 1,
        "gossip_depth": depth,
        "eta": float(round_result.eta),
        "barycenter_objective": float(barycenter_objective),
        "runner_diagnostic_objective": float(metrics["estimated_global_barycenter_objective"]),
        "support_motion_squared": motion_squared,
        "support_motion_rms": float(math.sqrt(max(0.0, motion_squared))),
        # This is the observable successive-support residual used as a
        # stationarity proxy; it is not a theorem certificate by itself.
        "stationarity_residual": float(math.sqrt(max(0.0, motion_squared))),
        "consensus_error_squared": consensus_squared,
        "consensus_error_rms": float(math.sqrt(max(0.0, consensus_squared))),
        "local_interpolation_residual": float(metrics["local_interpolation_residual"]),
        "gossip_equivalence_error": float(metrics["gossip_equivalence_error"]),
        "directed_messages": per_round_directed,
        "communication_scalars": per_round_scalars,
        "communication_bytes": per_round_bytes,
        "cumulative_gossip_depth": int(cumulative_gossip_depth),
        "cumulative_communication_scalars": int(cumulative_communication_scalars),
        "cumulative_communication_bytes": int(cumulative_communication_bytes),
        "elapsed_seconds": float(elapsed_seconds),
    }


def _write_summary(
    output_dir: Path,
    *,
    variant: dict[str, Any],
    seed: int,
    resolved_config: dict[str, Any],
    graph_diagnostics: dict[str, Any],
    mixing_diagnostics: dict[str, Any],
    rows: list[dict[str, Any]],
    requested_rounds: int,
    solver_audit: dict[str, Any],
    started_at: str,
    completed_at: str,
) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot summarize a run with no round rows")
    final = rows[-1]
    objective_values = [float(row["barycenter_objective"]) for row in rows]
    summary = {
        "schema_version": 1,
        "experiment": "theory_increasing_gossip_depth",
        "claim_tier": "reproduction_variant",
        "method_id": OURS_METHOD_ID,
        "variant": dict(variant),
        "seed": int(seed),
        "requested_rounds": int(requested_rounds),
        "completed_rounds": len(rows),
        "objective_source": "evaluation_measures_exact_emd",
        "stationarity_definition": "sqrt(mean_node_frobenius_squared_support_update)",
        "stationarity_claim_boundary": "observable residual proxy, not a theorem certificate",
        "initial_objective": objective_values[0],
        "final_objective": objective_values[-1],
        "minimum_objective": min(objective_values),
        "final_support_motion_rms": float(final["support_motion_rms"]),
        "final_consensus_error_rms": float(final["consensus_error_rms"]),
        "total_gossip_depth": int(final["cumulative_gossip_depth"]),
        "total_communication_scalars": int(final["cumulative_communication_scalars"]),
        "total_communication_bytes": int(final["cumulative_communication_bytes"]),
        "graph": graph_diagnostics,
        "mixing": mixing_diagnostics,
        "resolved_config": resolved_config,
        "solver_audit": solver_audit,
        "started_at": started_at,
        "completed_at": completed_at,
    }
    _atomic_json(output_dir / "summary.json", summary)
    return summary


def _run_variant_seed(
    *,
    base_config: dict[str, Any],
    variant: dict[str, Any],
    seed: int,
    run_dir: Path,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    start = time.perf_counter()
    config = _seed_config(base_config, seed)
    config["output_dir"] = _relative_path(run_dir)
    config["budget"] = dict(config.get("budget", {}))
    config["budget"]["gossip_steps"] = int(variant["gossip_steps"])
    config["graph"] = dict(config.get("graph", {}))
    config["graph"]["topology"] = str(variant["topology"])
    config = _resolve_config(config)
    config["theory_schedule"] = {
        "name": str(variant["schedule"]),
        "formula": (
            "ceil((log(r + 2))^2), natural log, zero-based r"
            if str(variant["schedule"]).lower().replace("-", "_") in {
                "log_squared",
                "increasing_log_squared",
                "theoretical_log_squared",
            }
            else "constant depth"
        ),
    }
    _write_yaml(run_dir / "resolved_config.yaml", config)

    dataset = _build_kroshnin_dataset(config)
    domain = dataset.metadata["domain"]
    fixed_support = regular_grid_support(domain, tuple(config["fixed_support"]["grid_shape"]))
    graph_cfg = config["graph"]
    adjacency = build_graph_topology(
        int(dataset.metadata["num_agents"]),
        str(graph_cfg["topology"]),
        grid_shape=graph_cfg.get("grid_shape"),
        edge_prob=graph_cfg.get("edge_prob"),
        geometric_radius=graph_cfg.get("geometric_radius"),
        seed=int(graph_cfg["seed"]),
    )
    mixing = build_mixing_matrix(adjacency, method=str(graph_cfg["mixing_method"]))
    graph_diagnostics = {
        "num_agents": int(dataset.metadata["num_agents"]),
        "num_undirected_edges": int(np.count_nonzero(adjacency) // 2),
        "topology": str(graph_cfg["topology"]),
    }
    mixing_diagnostics = check_mixing_matrix(mixing, adjacency=adjacency)
    ours = dict(config["baselines"][OURS_METHOD_ID])
    initial_support = _initial_itg_support(
        fixed_support,
        num_atoms=int(ours["num_atoms"]),
        initialization=dict(ours.get("initialization", {})),
        seed=int(seed) + 100,
    )
    schedule = build_gossip_steps_schedule(str(variant["schedule"]), fixed_steps=int(variant["gossip_steps"]))
    reset_ot_solver_audit()
    runner = InterpolateThenGossipRunner(
        measures=dataset.train_measures,
        initial_support=initial_support,
        mixing_matrix=mixing,
        gossip_steps=int(variant["gossip_steps"]),
        gossip_steps_schedule=schedule,
        rounds=int(config["budget"]["rounds"]),
        eta=float(ours["eta"]),
        solver=str(ours["solver"]),
        sinkhorn_reg=float(config["evaluation"]["sinkhorn_reg"]),
        algorithm_variant=str(ours["algorithm_variant"]),
        num_workers=int(config["execution"]["num_workers"]),
        compute_gossip_equivalence=bool(config["execution"]["compute_gossip_equivalence"]),
        allow_emd_fallback=str(ours["solver"]).lower().strip() != "sinkhorn",
    )
    directed_per_gossip = directed_message_count(mixing)
    payload_dim = int(initial_support.size)
    weights = np.asarray(runner.state.weights, dtype=np.float64)
    csv_path = run_dir / "per_round.csv"
    jsonl_path = run_dir / "per_round.jsonl"
    rows: list[dict[str, Any]] = []
    cumulative_depth = 0
    cumulative_scalars = 0
    cumulative_bytes = 0
    with csv_path.open("w", encoding="utf-8", newline="") as csv_handle, jsonl_path.open(
        "w", encoding="utf-8"
    ) as jsonl_handle:
        writer = csv.DictWriter(csv_handle, fieldnames=list(ROUND_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for _ in range(int(config["budget"]["rounds"])):
            round_result = runner.step()
            consensus_support = np.asarray(round_result.next_supports, dtype=np.float64).mean(axis=0)
            objective = estimated_consensus_barycenter_objective(
                consensus_support,
                weights,
                dataset.eval_measures,
                solver=str(config["evaluation"]["objective_solver"]),
                sinkhorn_reg=float(config["evaluation"]["sinkhorn_reg"]),
                num_workers=int(config["execution"]["num_workers"]),
                audit_scope="exact_emd_evaluation",
                allow_emd_fallback=False,
            )
            depth = int(round_result.gossip_steps)
            per_round_scalars = int(directed_per_gossip * depth * payload_dim)
            per_round_bytes = int(per_round_scalars * 8)
            cumulative_depth += depth
            cumulative_scalars += per_round_scalars
            cumulative_bytes += per_round_bytes
            row = _round_row(
                variant_name=str(variant["name"]),
                seed=int(seed),
                round_result=round_result,
                barycenter_objective=float(objective),
                directed_per_gossip=directed_per_gossip,
                payload_dim=payload_dim,
                cumulative_gossip_depth=cumulative_depth,
                cumulative_communication_scalars=cumulative_scalars,
                cumulative_communication_bytes=cumulative_bytes,
                elapsed_seconds=time.perf_counter() - start,
            )
            rows.append(row)
            writer.writerow(row)
            csv_handle.flush()
            jsonl_handle.write(json.dumps(jsonable(row), sort_keys=True) + "\n")
            jsonl_handle.flush()
    completed_at = _utc_now()
    summary = _write_summary(
        run_dir,
        variant=variant,
        seed=seed,
        resolved_config=config,
        graph_diagnostics=graph_diagnostics,
        mixing_diagnostics=mixing_diagnostics,
        rows=rows,
        requested_rounds=int(config["budget"]["rounds"]),
        solver_audit=get_ot_solver_audit(),
        started_at=started_at,
        completed_at=completed_at,
    )
    return {
        "run_id": f"{variant['name']}_seed_{seed}",
        "variant": str(variant["name"]),
        "seed": int(seed),
        "status": "completed",
        "summary": _relative_path(run_dir / "summary.json"),
        "per_round_csv": _relative_path(csv_path),
        "per_round_jsonl": _relative_path(jsonl_path),
        "completed_rounds": int(summary["completed_rounds"]),
        "final_objective": float(summary["final_objective"]),
        "final_support_motion_rms": float(summary["final_support_motion_rms"]),
        "final_consensus_error_rms": float(summary["final_consensus_error_rms"]),
        "total_communication_bytes": int(summary["total_communication_bytes"]),
    }


def _write_comparison(output_dir: Path, records: list[dict[str, Any]]) -> None:
    _atomic_json(
        output_dir / COMPARISON_JSON_FILENAME,
        {
            "schema_version": 1,
            "experiment": "theory_increasing_gossip_depth",
            "claim_tier": "reproduction_variant",
            "records": records,
        },
    )
    if not records:
        return
    fields = (
        "run_id",
        "variant",
        "seed",
        "status",
        "completed_rounds",
        "final_objective",
        "final_support_motion_rms",
        "final_consensus_error_rms",
        "total_communication_bytes",
    )
    with (output_dir / COMPARISON_CSV_FILENAME).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "theory_increasing_gossip_depth_1024.yaml",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--variant", action="append", dest="selected_variants", default=None)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()

    theory, base_config, base_path = _load_theory_config(args.config)
    for override in args.override:
        apply_override(base_config, override)
    variants = _variant_specs(theory, base_config)
    if args.selected_variants:
        selected = set(args.selected_variants)
        unknown = selected - {str(item["name"]) for item in variants}
        if unknown:
            raise ValueError(f"unknown variant(s): {sorted(unknown)}")
        variants = [item for item in variants if str(item["name"]) in selected]
        if not variants:
            raise ValueError("--variant must select at least one configured variant")
    seeds = list(args.seeds) if args.seeds else _seed_list(theory, base_config)
    output_value = args.output_dir if args.output_dir is not None else theory.get(
        "output_dir", "outputs/theory_increasing_gossip_depth_1024"
    )
    output_dir = _resolve_project_path(output_value)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "runs").mkdir(parents=True, exist_ok=True)
    resolved_top_level = {
        "schema_version": 1,
        "experiment": "theory_increasing_gossip_depth",
        "claim_tier": "reproduction_variant",
        "base_config": _relative_path(base_path),
        "variants": variants,
        "seeds": [int(seed) for seed in seeds],
        "only_method": OURS_METHOD_ID,
        "objective_source": "evaluation_measures_exact_emd",
        "stationarity_definition": "sqrt(mean_node_frobenius_squared_support_update)",
        "stationarity_claim_boundary": "observable residual proxy, not a theorem certificate",
        "resource_policy": "CPU NumPy/POT path; sequential variants and seeds; no GPU claim",
    }
    _write_yaml(output_dir / "resolved_config.yaml", {**theory, **resolved_top_level})
    manifest_path = output_dir / MANIFEST_FILENAME
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "theory_increasing_gossip_depth",
        "claim_tier": "reproduction_variant",
        "status": "running",
        "pid": int(os.getpid()),
        "started_at": _utc_now(),
        "base_config": _relative_path(base_path),
        "variants": variants,
        "seeds": [int(seed) for seed in seeds],
        "completed_runs": [],
        "failed_runs": [],
    }
    _atomic_json(manifest_path, manifest)
    records: list[dict[str, Any]] = []
    try:
        for variant in variants:
            for seed in seeds:
                run_dir = output_dir / "runs" / str(variant["name"]) / f"seed_{int(seed)}"
                try:
                    record = _run_variant_seed(
                        base_config=base_config,
                        variant=variant,
                        seed=int(seed),
                        run_dir=run_dir,
                    )
                except Exception as exc:
                    failure = {
                        "run_id": f"{variant['name']}_seed_{seed}",
                        "variant": str(variant["name"]),
                        "seed": int(seed),
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    _atomic_json(run_dir / "failure.json", failure)
                    manifest["failed_runs"].append(failure)
                    manifest["status"] = "failed"
                    manifest["updated_at"] = _utc_now()
                    _atomic_json(manifest_path, manifest)
                    raise
                records.append(record)
                manifest["completed_runs"].append(record)
                manifest["updated_at"] = _utc_now()
                _atomic_json(manifest_path, manifest)
                _write_comparison(output_dir, records)
        manifest["status"] = "completed"
    except Exception:
        manifest["completed_at"] = _utc_now()
        _atomic_json(manifest_path, manifest)
        raise
    manifest["completed_at"] = _utc_now()
    _atomic_json(manifest_path, manifest)
    _write_comparison(output_dir, records)
    print(
        json.dumps(
            {
                "manifest": _relative_path(manifest_path),
                "comparison_json": _relative_path(output_dir / COMPARISON_JSON_FILENAME),
                "comparison_csv": _relative_path(output_dir / COMPARISON_CSV_FILENAME),
                "completed_runs": len(records),
                "status": manifest["status"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
