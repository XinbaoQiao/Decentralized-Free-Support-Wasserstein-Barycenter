"""Recompute reviewer-requested nodewise WB objectives and charged consensus data.

The Gaussian path deterministically replays the existing 1024-agent, five-seed
reproduction variant because the original run did not retain node supports.
The MNIST path consumes the retained checkpoint arrays without retraining.
Every expensive nodewise evaluation is resumable at node granularity.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import json
import multiprocessing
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

from decentralized_wb.distributions import DiscreteMeasure  # noqa: E402
from decentralized_wb.experiment_artifacts import (  # noqa: E402
    directed_message_count,
    jsonable,
    regular_grid_support,
)
from decentralized_wb.graph import build_graph_topology  # noqa: E402
from decentralized_wb.metrics import (  # noqa: E402
    estimated_consensus_barycenter_objective,
    estimated_global_barycenter_objective,
)
from decentralized_wb.mixing import build_mixing_matrix, check_mixing_matrix  # noqa: E402
from decentralized_wb.oracle_diagnostics import (  # noqa: E402
    apply_final_consensus,
    final_consensus_communication,
    normalize_node_weights,
    objective_distribution,
    single_node_global_objective,
    support_disagreement_diagnostics,
)
from decentralized_wb.runner import (  # noqa: E402
    InterpolateThenGossipRunner,
    RunnerState,
    build_gossip_steps_schedule,
)
from run_decentralized_baseline_comparison import (  # noqa: E402
    OURS_METHOD_ID,
    _build_kroshnin_dataset,
    _initial_itg_support,
    _load_config,
    _resolve_config,
)
from run_increasing_gossip_depth_experiment import (  # noqa: E402
    _load_theory_config,
    _seed_config,
    _variant_specs,
)


_PROCESS_EVAL_MEASURES: list[DiscreteMeasure] | None = None


def _initialize_nodewise_process(
    measure_supports_path: str,
    measure_weights_path: str,
) -> None:
    global _PROCESS_EVAL_MEASURES
    supports = np.load(measure_supports_path, mmap_mode="r")
    weights = np.load(measure_weights_path, mmap_mode="r")
    _PROCESS_EVAL_MEASURES = _measures_from_arrays(supports, weights)


def _process_node_objective(task: tuple[int, np.ndarray, np.ndarray]) -> tuple[int, float]:
    node_index, support, weights = task
    if _PROCESS_EVAL_MEASURES is None:
        raise RuntimeError("process evaluator measures were not initialized")
    value = single_node_global_objective(
        support,
        weights,
        _PROCESS_EVAL_MEASURES,
        solver="emd",
        num_workers=1,
    )
    return int(node_index), float(value)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _resolve_path(value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT_ROOT / path


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(jsonable(payload), sort_keys=False), encoding="utf-8")


def _load_revision_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("revision config must be a mapping")
    if int(payload.get("schema_version", -1)) != 1:
        raise ValueError("revision config schema_version must be 1")
    if payload.get("experiment") != "reviewer_oracle_objective_revision":
        raise ValueError("unexpected revision experiment name")
    if payload.get("claim_tier") != "reproduction_variant":
        raise ValueError("claim_tier must remain reproduction_variant")
    return payload


def _discrete_arrays(measures: list[DiscreteMeasure]) -> tuple[np.ndarray, np.ndarray]:
    supports = np.stack([np.asarray(measure.support, dtype=np.float64) for measure in measures], axis=0)
    weights = np.stack([np.asarray(measure.weights, dtype=np.float64) for measure in measures], axis=0)
    return supports, weights


def _measures_from_arrays(supports: np.ndarray, weights: np.ndarray) -> list[DiscreteMeasure]:
    support_values = np.asarray(supports, dtype=np.float64)
    weight_values = np.asarray(weights, dtype=np.float64)
    if support_values.ndim != 3 or weight_values.shape != support_values.shape[:2]:
        raise ValueError("measure arrays must have shapes [n, q, d] and [n, q]")
    return [
        DiscreteMeasure(support=support_values[index], weights=weight_values[index])
        for index in range(support_values.shape[0])
    ]


def _reference_round(reference_root: Path, variant: str, seed: int, round_number: int) -> dict[str, float]:
    path = reference_root / "runs" / str(variant) / f"seed_{int(seed)}" / "per_round.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["round_number"]) == int(round_number):
                return {
                    "oracle_objective": float(row["barycenter_objective"]),
                    "raw_consensus_error_rms": float(row["consensus_error_rms"]),
                    "communication_bytes": float(row["cumulative_communication_bytes"]),
                }
    raise ValueError(f"reference round {round_number} is absent from {path}")


def _nodewise_memmap(path: Path, num_nodes: int) -> np.memmap:
    if path.exists():
        values = np.lib.format.open_memmap(path, mode="r+")
        if values.shape != (int(num_nodes),) or values.dtype != np.float64:
            raise ValueError(f"incompatible resumable objective array: {path}")
        return values
    values = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(int(num_nodes),))
    values[:] = np.nan
    values.flush()
    return values


def _write_node_csv(path: Path, objectives: np.ndarray, disagreement: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["node_index", "global_objective", "normalized_support_disagreement"],
        )
        writer.writeheader()
        for index, (objective, distance) in enumerate(zip(objectives, disagreement, strict=True)):
            writer.writerow(
                {
                    "node_index": int(index),
                    "global_objective": f"{float(objective):.17g}",
                    "normalized_support_disagreement": f"{float(distance):.17g}",
                }
            )


def _evaluate_state(
    *,
    state_dir: Path,
    dataset: str,
    state_name: str,
    supports: np.ndarray,
    weights: np.ndarray,
    eval_measures: list[DiscreteMeasure],
    eval_measure_array_paths: tuple[Path, Path],
    communication: dict[str, Any],
    metadata: dict[str, Any],
    num_workers: int,
    progress_every: int,
    reference_objective: float | None,
    reference_tolerance: float,
) -> dict[str, Any]:
    state_dir.mkdir(parents=True, exist_ok=True)
    summary_path = state_dir / "summary.json"
    if summary_path.is_file():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            return existing

    node_supports = np.asarray(supports, dtype=np.float64)
    node_weights = normalize_node_weights(
        weights,
        num_nodes=node_supports.shape[0],
        num_atoms=node_supports.shape[1],
    )
    np.save(state_dir / "node_supports.npy", node_supports)
    np.save(state_dir / "node_weights.npy", node_weights)
    mean_support = np.mean(node_supports, axis=0)
    np.save(state_dir / "network_average_support.npy", mean_support)
    disagreement, disagreement_summary = support_disagreement_diagnostics(node_supports)
    np.save(state_dir / "normalized_support_disagreement_by_node.npy", disagreement)

    oracle_start = time.perf_counter()
    oracle_objective = single_node_global_objective(
        mean_support,
        node_weights[0],
        eval_measures,
        solver="emd",
        num_workers=int(num_workers),
    )
    oracle_seconds = float(time.perf_counter() - oracle_start)
    shared_weights = bool(np.allclose(node_weights, node_weights[0][None, :], atol=1e-15, rtol=1e-15))
    paired_eval_objective = None
    if shared_weights:
        paired_eval_objective = float(
            estimated_global_barycenter_objective(
                node_supports,
                node_weights[0],
                eval_measures,
                solver="emd",
                num_workers=int(num_workers),
                audit_scope="exact_emd_evaluation",
                allow_emd_fallback=False,
            )
        )

    objective_path = state_dir / "nodewise_global_objectives.npy"
    objective_values = _nodewise_memmap(objective_path, node_supports.shape[0])
    progress_path = state_dir / "progress.json"
    evaluation_start = time.perf_counter()
    missing_indices = [
        int(node_index)
        for node_index in range(node_supports.shape[0])
        if not np.isfinite(objective_values[node_index])
    ]
    measure_supports_path, measure_weights_path = eval_measure_array_paths
    if not measure_supports_path.is_file() or not measure_weights_path.is_file():
        raise FileNotFoundError("nodewise process evaluator arrays are missing")
    spawn_context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=int(num_workers),
        mp_context=spawn_context,
        initializer=_initialize_nodewise_process,
        initargs=(str(measure_supports_path), str(measure_weights_path)),
    ) as pool:
        futures = [
            pool.submit(
                _process_node_objective,
                (node_index, node_supports[node_index], node_weights[node_index]),
            )
            for node_index in missing_indices
        ]
        for future in as_completed(futures):
            node_index, value = future.result()
            objective_values[node_index] = value
            completed = int(np.count_nonzero(np.isfinite(objective_values)))
            if (
                completed % max(1, int(progress_every)) == 0
                or completed == node_supports.shape[0]
            ):
                objective_values.flush()
                progress = {
                    "schema_version": 1,
                    "dataset": dataset,
                    "state": state_name,
                    "status": (
                        "running" if completed < node_supports.shape[0] else "evaluated"
                    ),
                    "completed_nodes": completed,
                    "total_nodes": int(node_supports.shape[0]),
                    "parallelism": "process_by_node",
                    "worker_processes": int(num_workers),
                    "process_start_method": "spawn",
                    "ot_threads_per_process": 1,
                    "updated_at": _utc_now(),
                }
                _atomic_json(progress_path, progress)
                print(json.dumps(progress, sort_keys=True), flush=True)
    objective_values.flush()
    objective_array = np.asarray(objective_values, dtype=np.float64)
    if not np.all(np.isfinite(objective_array)):
        raise FloatingPointError(f"nodewise objective evaluation incomplete for {state_name}")
    nodewise_seconds = float(time.perf_counter() - evaluation_start)
    _write_node_csv(state_dir / "nodewise_global_objectives.csv", objective_array, disagreement)

    reference_delta = None if reference_objective is None else float(oracle_objective - reference_objective)
    reference_status = (
        "not_available"
        if reference_objective is None
        else ("passed" if abs(float(reference_delta)) <= float(reference_tolerance) else "failed")
    )
    summary = {
        "schema_version": 1,
        "experiment": "reviewer_oracle_objective_revision",
        "claim_tier": "reproduction_variant",
        "metric_role": "evaluator_diagnostic",
        "dataset": dataset,
        "state": state_name,
        "status": "completed",
        "num_nodes": int(node_supports.shape[0]),
        "num_atoms": int(node_supports.shape[1]),
        "dimension": int(node_supports.shape[2]),
        "oracle_average_support_objective": float(oracle_objective),
        "paired_eval_objective": paired_eval_objective,
        "nodewise_global_objective": objective_distribution(objective_array),
        "support_disagreement": disagreement_summary,
        "communication": jsonable(communication),
        "reference": {
            "objective": reference_objective,
            "delta": reference_delta,
            "tolerance": float(reference_tolerance),
            "status": reference_status,
        },
        "metadata": jsonable(metadata),
        "runtime": {
            "oracle_objective_seconds": oracle_seconds,
            "nodewise_objective_seconds_this_invocation": nodewise_seconds,
            "nodewise_parallelism": "process_by_node",
            "nodewise_worker_processes": int(num_workers),
            "nodewise_process_start_method": "spawn",
            "ot_threads_per_process": 1,
        },
        "artifacts": {
            "node_supports": _relative(state_dir / "node_supports.npy"),
            "node_weights": _relative(state_dir / "node_weights.npy"),
            "network_average_support": _relative(state_dir / "network_average_support.npy"),
            "nodewise_global_objectives": _relative(objective_path),
            "nodewise_global_objectives_csv": _relative(state_dir / "nodewise_global_objectives.csv"),
            "normalized_support_disagreement": _relative(
                state_dir / "normalized_support_disagreement_by_node.npy"
            ),
        },
        "completed_at": _utc_now(),
    }
    if reference_status == "failed":
        raise RuntimeError(
            f"oracle objective reference mismatch for {dataset}/{state_name}: "
            f"delta={reference_delta} tolerance={reference_tolerance}"
        )
    _atomic_json(summary_path, summary)
    _atomic_json(
        progress_path,
        {
            "schema_version": 1,
            "dataset": dataset,
            "state": state_name,
            "status": "completed",
            "completed_nodes": int(node_supports.shape[0]),
            "total_nodes": int(node_supports.shape[0]),
            "updated_at": _utc_now(),
        },
    )
    return summary


def _replay_gaussian_variant(
    *,
    variant: dict[str, Any],
    seed: int,
    base_config: dict[str, Any],
    dataset: Any,
    fixed_support: np.ndarray,
    mixing: np.ndarray,
    run_dir: Path,
    capture_rounds: list[int],
    resume_every: int,
) -> tuple[dict[int, np.ndarray], dict[int, dict[str, Any]], np.ndarray]:
    run_dir.mkdir(parents=True, exist_ok=True)
    replay_manifest_path = run_dir / "replay_manifest.json"
    capture_paths = {
        int(round_number): run_dir / f"checkpoint_round_{int(round_number)}_node_supports.npy"
        for round_number in capture_rounds
    }
    if replay_manifest_path.is_file():
        existing = json.loads(replay_manifest_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed" and all(path.is_file() for path in capture_paths.values()):
            rows = {
                int(item["round_number"]): item
                for item in existing.get("captured_round_metrics", [])
            }
            return (
                {round_number: np.load(path) for round_number, path in capture_paths.items()},
                rows,
                np.load(run_dir / "mixing_matrix.npy"),
            )

    config = _seed_config(base_config, int(seed))
    config["budget"] = dict(config.get("budget", {}))
    config["budget"]["gossip_steps"] = int(variant["gossip_steps"])
    config["graph"] = dict(config.get("graph", {}))
    config["graph"]["topology"] = str(variant["topology"])
    config = _resolve_config(config)
    _write_yaml(run_dir / "resolved_config.yaml", config)

    ours = dict(config["baselines"][OURS_METHOD_ID])
    initial_support = _initial_itg_support(
        fixed_support,
        num_atoms=int(ours["num_atoms"]),
        initialization=dict(ours.get("initialization", {})),
        seed=int(seed) + 100,
    )
    schedule = build_gossip_steps_schedule(
        str(variant["schedule"]), fixed_steps=int(variant["gossip_steps"])
    )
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
    np.save(run_dir / "mixing_matrix.npy", mixing)
    resume_state_path = run_dir / "replay_resume_supports.npy"
    resume_meta_path = run_dir / "replay_resume.json"
    row_path = run_dir / "replay_per_round.jsonl"
    rows: list[dict[str, Any]] = []
    start_round = 0
    cumulative_depth = 0
    directed_per_step = directed_message_count(mixing)
    payload_dim = int(initial_support.size)
    if resume_meta_path.is_file() and resume_state_path.is_file() and row_path.is_file():
        resume_meta = json.loads(resume_meta_path.read_text(encoding="utf-8"))
        start_round = int(resume_meta.get("completed_rounds", 0))
        if 0 < start_round < int(config["budget"]["rounds"]):
            runner.state = RunnerState(
                supports=np.load(resume_state_path),
                weights=np.asarray(runner.state.weights, dtype=np.float64),
                round_idx=start_round,
            )
            rows = [json.loads(line) for line in row_path.read_text(encoding="utf-8").splitlines()]
            rows = rows[:start_round]
            row_path.write_text(
                "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                encoding="utf-8",
            )
            cumulative_depth = int(sum(int(row["gossip_depth"]) for row in rows))
        else:
            start_round = 0
    mode = "a" if start_round else "w"
    started_at = _utc_now()
    with row_path.open(mode, encoding="utf-8") as handle:
        for _ in range(start_round, int(config["budget"]["rounds"])):
            item = runner.step()
            round_number = int(item.round_idx) + 1
            depth = int(item.gossip_steps)
            cumulative_depth += depth
            row = {
                "round_number": round_number,
                "gossip_depth": depth,
                "cumulative_gossip_depth": cumulative_depth,
                "communication_bytes": int(
                    directed_per_step * cumulative_depth * payload_dim * 8
                ),
                "runner_diagnostic_objective": float(
                    item.metrics["estimated_global_barycenter_objective"]
                ),
                "consensus_error_squared": float(item.metrics["consensus_residual"]),
                "consensus_error_rms": float(np.sqrt(item.metrics["consensus_residual"])),
                "support_motion_squared": float(item.metrics["successive_update_residual"]),
                "support_motion_rms": float(np.sqrt(item.metrics["successive_update_residual"])),
            }
            rows.append(row)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            if round_number in capture_paths:
                np.save(capture_paths[round_number], np.asarray(item.next_supports, dtype=np.float64))
            if round_number % max(1, int(resume_every)) == 0:
                np.save(resume_state_path, np.asarray(item.next_supports, dtype=np.float64))
                _atomic_json(
                    resume_meta_path,
                    {
                        "completed_rounds": round_number,
                        "variant": str(variant["name"]),
                        "seed": int(seed),
                        "updated_at": _utc_now(),
                    },
                )
                print(
                    json.dumps(
                        {
                            "phase": "gaussian_replay",
                            "variant": str(variant["name"]),
                            "seed": int(seed),
                            "completed_rounds": round_number,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    if not all(path.is_file() for path in capture_paths.values()):
        raise RuntimeError(f"Gaussian replay did not produce every checkpoint for {variant['name']}/{seed}")
    captured_rows = [row for row in rows if int(row["round_number"]) in capture_paths]
    manifest = {
        "schema_version": 1,
        "experiment": "reviewer_oracle_objective_revision",
        "phase": "gaussian_replay",
        "claim_tier": "reproduction_variant",
        "variant": str(variant["name"]),
        "seed": int(seed),
        "status": "completed",
        "requested_rounds": int(config["budget"]["rounds"]),
        "capture_rounds": [int(value) for value in capture_rounds],
        "captured_round_metrics": captured_rows,
        "objective_note": "Replay omits per-round oracle F(B_bar); runner state is unaffected and captured states are validated against the retained oracle trajectory.",
        "started_at": started_at,
        "completed_at": _utc_now(),
    }
    _atomic_json(replay_manifest_path, manifest)
    return (
        {round_number: np.load(path) for round_number, path in capture_paths.items()},
        {int(row["round_number"]): row for row in captured_rows},
        mixing,
    )


def run_gaussian_seed(config_path: Path, output_root: Path, seed: int) -> dict[str, Any]:
    revision = _load_revision_config(config_path)
    gaussian_cfg = dict(revision["gaussian"])
    execution = dict(revision["execution"])
    evaluation = dict(revision["evaluation"])
    seeds = [int(value) for value in gaussian_cfg["seeds"]]
    if int(seed) not in seeds:
        raise ValueError(f"seed {seed} is not declared")
    seed_dir = output_root / "gaussian" / f"seed_{int(seed)}"
    job_manifest_path = seed_dir / "job_manifest.json"
    if job_manifest_path.is_file():
        existing = json.loads(job_manifest_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            return existing
    seed_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(
        job_manifest_path,
        {
            "schema_version": 1,
            "dataset": "gaussian",
            "seed": int(seed),
            "status": "running",
            "started_at": _utc_now(),
        },
    )

    theory_path = _resolve_path(gaussian_cfg["theory_config"])
    theory, base_config, _base_path = _load_theory_config(theory_path)
    variants = {
        str(item["name"]): item for item in _variant_specs(theory, base_config)
    }
    selected_variants = [str(value) for value in gaussian_cfg["variants"]]
    missing = set(selected_variants) - set(variants)
    if missing:
        raise ValueError(f"unknown Gaussian variants: {sorted(missing)}")

    seed_config = _resolve_config(_seed_config(base_config, int(seed)))
    dataset = _build_kroshnin_dataset(seed_config)
    train_supports, train_weights = _discrete_arrays(dataset.train_measures)
    eval_supports, eval_weights = _discrete_arrays(dataset.eval_measures)
    dataset_dir = seed_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    np.save(dataset_dir / "train_measure_supports.npy", train_supports)
    np.save(dataset_dir / "train_measure_weights.npy", train_weights)
    np.save(dataset_dir / "eval_measure_supports.npy", eval_supports)
    np.save(dataset_dir / "eval_measure_weights.npy", eval_weights)

    domain = dataset.metadata["domain"]
    fixed_support = regular_grid_support(domain, tuple(seed_config["fixed_support"]["grid_shape"]))
    graph_cfg = seed_config["graph"]
    adjacency = build_graph_topology(
        int(dataset.metadata["num_agents"]),
        str(graph_cfg["topology"]),
        grid_shape=graph_cfg.get("grid_shape"),
        edge_prob=graph_cfg.get("edge_prob"),
        geometric_radius=graph_cfg.get("geometric_radius"),
        seed=int(graph_cfg["seed"]),
    )
    mixing = build_mixing_matrix(adjacency, method=str(graph_cfg["mixing_method"]))
    np.save(dataset_dir / "adjacency.npy", adjacency)
    np.save(dataset_dir / "mixing_matrix.npy", mixing)
    mixing_diagnostics = check_mixing_matrix(mixing, adjacency=adjacency)
    capture_rounds = [int(value) for value in gaussian_cfg["capture_rounds"]]
    reference_root = _resolve_path(gaussian_cfg["reference_output"])
    stable_round = int(dict(gaussian_cfg["stable_round_by_seed"])[int(seed)])
    reference_tolerance = float(evaluation["reference_tolerance"])
    num_workers = int(execution["num_workers_per_job"])
    progress_every = int(execution["progress_every_nodes"])
    summaries: list[dict[str, Any]] = []

    for variant_name in selected_variants:
        variant_dir = seed_dir / variant_name
        captured, replay_rows, variant_mixing = _replay_gaussian_variant(
            variant=variants[variant_name],
            seed=int(seed),
            base_config=base_config,
            dataset=dataset,
            fixed_support=fixed_support,
            mixing=mixing,
            run_dir=variant_dir / "replay",
            capture_rounds=capture_rounds,
            resume_every=int(execution["replay_resume_every_rounds"]),
        )
        if variant_name == "fixed_s3":
            state_specs = [
                ("stable_original", stable_round, captured[stable_round], 0),
                ("terminal_original", 500, captured[500], 0),
            ]
            final_steps = int(gaussian_cfg["final_consensus_steps"])
            state_specs.extend(
                [
                    (
                        "stable_final_consensus",
                        stable_round,
                        apply_final_consensus(captured[stable_round], variant_mixing, steps=final_steps),
                        final_steps,
                    ),
                    (
                        "terminal_final_consensus",
                        500,
                        apply_final_consensus(captured[500], variant_mixing, steps=final_steps),
                        final_steps,
                    ),
                ]
            )
        else:
            state_specs = [("terminal_original", 500, captured[500], 0)]
        weights = np.full(
            state_specs[0][2].shape[1], 1.0 / float(state_specs[0][2].shape[1]), dtype=np.float64
        )
        original_oracle: dict[int, float] = {}
        for state_name, round_number, state_supports, final_steps in state_specs:
            reference = _reference_round(reference_root, variant_name, int(seed), int(round_number))
            base_bytes = int(reference["communication_bytes"])
            final_comm = final_consensus_communication(
                variant_mixing,
                steps=int(final_steps),
                payload_dim=int(state_supports.shape[1] * state_supports.shape[2]),
            )
            communication = {
                "checkpoint_round": int(round_number),
                "algorithm_communication_bytes": base_bytes,
                "final_consensus_steps": int(final_steps),
                "final_consensus_communication_bytes": int(final_comm["communication_bytes"]),
                "total_deployment_communication_bytes": int(
                    base_bytes + final_comm["communication_bytes"]
                ),
                "final_consensus": final_comm,
            }
            reference_objective = float(reference["oracle_objective"])
            if final_steps and round_number in original_oracle:
                reference_objective = original_oracle[round_number]
            summary = _evaluate_state(
                state_dir=variant_dir / "states" / state_name,
                dataset="gaussian",
                state_name=f"{variant_name}:{state_name}:seed_{int(seed)}",
                supports=state_supports,
                weights=weights,
                eval_measures=dataset.eval_measures,
                eval_measure_array_paths=(
                    dataset_dir / "eval_measure_supports.npy",
                    dataset_dir / "eval_measure_weights.npy",
                ),
                communication=communication,
                metadata={
                    "variant": variant_name,
                    "seed": int(seed),
                    "checkpoint_round": int(round_number),
                    "stable_round": stable_round,
                    "final_consensus_target_normalized_disagreement": gaussian_cfg[
                        "final_consensus_target_normalized_disagreement"
                    ],
                    "mixing": mixing_diagnostics,
                    "reference_raw_consensus_error_rms": reference[
                        "raw_consensus_error_rms"
                    ],
                    "replay_round_metrics": replay_rows[int(round_number)],
                },
                num_workers=num_workers,
                progress_every=progress_every,
                reference_objective=reference_objective,
                reference_tolerance=reference_tolerance,
            )
            if not final_steps:
                original_oracle[round_number] = float(summary["oracle_average_support_objective"])
            summaries.append(summary)
    manifest = {
        "schema_version": 1,
        "experiment": "reviewer_oracle_objective_revision",
        "claim_tier": "reproduction_variant",
        "dataset": "gaussian",
        "seed": int(seed),
        "status": "completed",
        "states": [summary["state"] for summary in summaries],
        "state_summaries": [summary["artifacts"] for summary in summaries],
        "completed_at": _utc_now(),
    }
    _atomic_json(job_manifest_path, manifest)
    return manifest


def run_mnist(config_path: Path, output_root: Path) -> dict[str, Any]:
    revision = _load_revision_config(config_path)
    mnist_cfg = dict(revision["mnist"])
    execution = dict(revision["execution"])
    evaluation = dict(revision["evaluation"])
    output_dir = output_root / "mnist"
    manifest_path = output_dir / "job_manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            return existing
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(
        manifest_path,
        {
            "schema_version": 1,
            "dataset": "mnist",
            "status": "running",
            "started_at": _utc_now(),
        },
    )
    source_root = _resolve_path(mnist_cfg["source_output"])
    round_data = source_root / "round_data"
    source_manifest = json.loads((round_data / "manifest.json").read_text(encoding="utf-8"))
    checkpoint_map = {
        int(key): int(value)
        for key, value in source_manifest["free_support"]["checkpoint_round_to_index"].items()
    }
    supports_all = np.load(round_data / source_manifest["free_support"]["checkpoint_node_supports"])
    weights = np.load(round_data / source_manifest["free_support"]["weights"])
    eval_supports = np.load(round_data / source_manifest["local_measures"]["supports"], mmap_mode="r")
    eval_weights = np.load(round_data / source_manifest["local_measures"]["weights"], mmap_mode="r")
    eval_measures = _measures_from_arrays(eval_supports, eval_weights)
    mixing = np.load(round_data / source_manifest["files"]["mixing_matrix"])
    source_metrics = json.loads((source_root / "metrics.json").read_text(encoding="utf-8"))
    communication_contract = source_metrics["methods"]["free_support"]["communication"]
    directed_per_step = int(communication_contract["num_directed_messages"])
    gossip_steps = int(communication_contract["gossip_steps"])
    payload_dim = int(communication_contract["payload_dim"])
    checkpoints = [int(value) for value in mnist_cfg["checkpoints"]]
    summaries: list[dict[str, Any]] = []
    original_oracle: dict[int, float] = {}
    for round_number in checkpoints:
        index = checkpoint_map[round_number]
        state_supports = np.asarray(supports_all[index], dtype=np.float64)
        base_bytes = int(directed_per_step * gossip_steps * round_number * payload_dim * 8)
        reference_objective = (
            float(source_metrics["methods"]["free_support"]["final_emd_objective"])
            if round_number == 100
            else None
        )
        summary = _evaluate_state(
            state_dir=output_dir / "states" / f"round_{round_number}_original",
            dataset="mnist",
            state_name=f"free_support:round_{round_number}_original",
            supports=state_supports,
            weights=weights,
            eval_measures=eval_measures,
            eval_measure_array_paths=(
                round_data / source_manifest["local_measures"]["supports"],
                round_data / source_manifest["local_measures"]["weights"],
            ),
            communication={
                "checkpoint_round": round_number,
                "algorithm_communication_bytes": base_bytes,
                "final_consensus_steps": 0,
                "final_consensus_communication_bytes": 0,
                "total_deployment_communication_bytes": base_bytes,
            },
            metadata={
                "source_output": _relative(source_root),
                "checkpoint_index": index,
                "paper_checkpoint": int(mnist_cfg["paper_checkpoint"]),
            },
            num_workers=int(execution["num_workers_per_job"]),
            progress_every=int(execution["progress_every_nodes"]),
            reference_objective=reference_objective,
            reference_tolerance=float(evaluation["reference_tolerance"]),
        )
        original_oracle[round_number] = float(summary["oracle_average_support_objective"])
        summaries.append(summary)

    paper_round = int(mnist_cfg["paper_checkpoint"])
    paper_supports = np.asarray(supports_all[checkpoint_map[paper_round]], dtype=np.float64)
    final_steps = int(mnist_cfg["final_consensus_steps"])
    consensus_supports = apply_final_consensus(paper_supports, mixing, steps=final_steps)
    final_comm = final_consensus_communication(
        mixing, steps=final_steps, payload_dim=payload_dim
    )
    base_bytes = int(directed_per_step * gossip_steps * paper_round * payload_dim * 8)
    summaries.append(
        _evaluate_state(
            state_dir=output_dir / "states" / f"round_{paper_round}_final_consensus",
            dataset="mnist",
            state_name=f"free_support:round_{paper_round}_final_consensus",
            supports=consensus_supports,
            weights=weights,
            eval_measures=eval_measures,
            eval_measure_array_paths=(
                round_data / source_manifest["local_measures"]["supports"],
                round_data / source_manifest["local_measures"]["weights"],
            ),
            communication={
                "checkpoint_round": paper_round,
                "algorithm_communication_bytes": base_bytes,
                "final_consensus_steps": final_steps,
                "final_consensus_communication_bytes": int(final_comm["communication_bytes"]),
                "total_deployment_communication_bytes": int(
                    base_bytes + final_comm["communication_bytes"]
                ),
                "final_consensus": final_comm,
            },
            metadata={
                "source_output": _relative(source_root),
                "checkpoint_index": checkpoint_map[paper_round],
                "paper_checkpoint": paper_round,
                "final_consensus_target_normalized_disagreement": mnist_cfg[
                    "final_consensus_target_normalized_disagreement"
                ],
            },
            num_workers=int(execution["num_workers_per_job"]),
            progress_every=int(execution["progress_every_nodes"]),
            reference_objective=original_oracle[paper_round],
            reference_tolerance=float(evaluation["reference_tolerance"]),
        )
    )
    manifest = {
        "schema_version": 1,
        "experiment": "reviewer_oracle_objective_revision",
        "claim_tier": "reproduction_variant",
        "dataset": "mnist",
        "status": "completed",
        "states": [summary["state"] for summary in summaries],
        "completed_at": _utc_now(),
    }
    _atomic_json(manifest_path, manifest)
    return manifest


def _flatten_summary(path: Path) -> dict[str, Any]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    objective = summary["nodewise_global_objective"]
    disagreement = summary["support_disagreement"]
    communication = summary["communication"]
    metadata = summary["metadata"]
    return {
        "dataset": summary["dataset"],
        "state": summary["state"],
        "variant": metadata.get("variant", "free_support"),
        "seed": metadata.get("seed", 3407),
        "checkpoint_round": communication["checkpoint_round"],
        "oracle_F_bar": summary["oracle_average_support_objective"],
        "node_F_mean": objective["mean"],
        "node_F_std_population": objective["std_population"],
        "node_F_median": objective["median"],
        "node_F_p95": objective["p95"],
        "node_F_max": objective["max"],
        "node_F_min": objective["min"],
        "normalized_disagreement_rms": disagreement["normalized_consensus_error_rms"],
        "normalized_disagreement_median": disagreement["median"],
        "normalized_disagreement_p95": disagreement["p95"],
        "normalized_disagreement_max": disagreement["max"],
        "algorithm_communication_bytes": communication["algorithm_communication_bytes"],
        "final_consensus_steps": communication["final_consensus_steps"],
        "final_consensus_communication_bytes": communication[
            "final_consensus_communication_bytes"
        ],
        "total_deployment_communication_bytes": communication[
            "total_deployment_communication_bytes"
        ],
        "reference_status": summary["reference"]["status"],
        "summary_path": _relative(path),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(config_path: Path, output_root: Path) -> dict[str, Any]:
    revision = _load_revision_config(config_path)
    gaussian_cfg = dict(revision["gaussian"])
    summary_paths: list[Path] = []
    for seed in gaussian_cfg["seeds"]:
        summary_paths.extend(
            sorted((output_root / "gaussian" / f"seed_{int(seed)}").glob("*/states/*/summary.json"))
        )
    summary_paths.extend(sorted((output_root / "mnist" / "states").glob("*/summary.json")))
    rows = [_flatten_summary(path) for path in summary_paths]
    expected_gaussian = len(gaussian_cfg["seeds"]) * 5
    expected_mnist = len(revision["mnist"]["checkpoints"]) + 1
    if sum(row["dataset"] == "gaussian" for row in rows) != expected_gaussian:
        raise RuntimeError("Gaussian summary matrix is incomplete")
    if sum(row["dataset"] == "mnist" for row in rows) != expected_mnist:
        raise RuntimeError("MNIST summary matrix is incomplete")
    if any(row["reference_status"] == "failed" for row in rows):
        raise RuntimeError("at least one reference validation failed")
    table_dir = output_root / "tables"
    _write_csv(table_dir / "all_state_rows.csv", rows)
    gaussian_rows = [row for row in rows if row["dataset"] == "gaussian"]
    mnist_rows = [row for row in rows if row["dataset"] == "mnist"]
    _write_csv(table_dir / "gaussian_seed_level.csv", gaussian_rows)
    _write_csv(table_dir / "mnist_checkpoint_level.csv", mnist_rows)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in gaussian_rows:
        state_suffix = str(row["state"]).split(":", 1)[1].rsplit(":seed_", 1)[0]
        grouped.setdefault((str(row["variant"]), state_suffix), []).append(row)
    aggregate_rows: list[dict[str, Any]] = []
    numeric_fields = [
        "oracle_F_bar",
        "node_F_mean",
        "node_F_median",
        "node_F_p95",
        "node_F_max",
        "normalized_disagreement_rms",
        "normalized_disagreement_max",
        "algorithm_communication_bytes",
        "final_consensus_communication_bytes",
        "total_deployment_communication_bytes",
    ]
    for (variant, state), group in sorted(grouped.items()):
        item: dict[str, Any] = {
            "dataset": "gaussian",
            "variant": variant,
            "state": state,
            "num_seeds": len(group),
            "checkpoint_round_mean": float(np.mean([row["checkpoint_round"] for row in group])),
            "final_consensus_steps": int(group[0]["final_consensus_steps"]),
        }
        for field in numeric_fields:
            values = np.asarray([float(row[field]) for row in group], dtype=np.float64)
            item[f"{field}_mean"] = float(np.mean(values))
            item[f"{field}_std_sample"] = float(np.std(values, ddof=1))
        aggregate_rows.append(item)
    _write_csv(table_dir / "gaussian_aggregate.csv", aggregate_rows)

    main_rows = [
        row
        for row in rows
        if (
            row["dataset"] == "gaussian"
            and (
                "fixed_s3:stable_original" in row["state"]
                or "fixed_s3:terminal_original" in row["state"]
                or "fixed_s3:stable_final_consensus" in row["state"]
                or "increasing_log_squared:terminal_original" in row["state"]
            )
        )
        or (
            row["dataset"] == "mnist"
            and ("round_5_original" in row["state"] or "round_5_final_consensus" in row["state"])
        )
    ]
    _write_csv(table_dir / "paper_revision_rows.csv", main_rows)

    manifest = {
        "schema_version": 1,
        "experiment": "reviewer_oracle_objective_revision",
        "claim_tier": "reproduction_variant",
        "status": "completed",
        "gaussian_seed_rows": len(gaussian_rows),
        "gaussian_aggregate_rows": len(aggregate_rows),
        "mnist_checkpoint_rows": len(mnist_rows),
        "paper_revision_rows": len(main_rows),
        "reference_validation": "passed",
        "metric_contract": {
            "oracle_F_bar": "F(mean_i B_i) on the complete evaluation-measure collection",
            "node_F": "F(B_i) on the same complete evaluation-measure collection",
            "normalized_disagreement": "sqrt(mean_i ||B_i-B_bar||_F^2 / m)",
            "worst_node": "max_i F(B_i)",
        },
        "tables": {
            "all_state_rows": _relative(table_dir / "all_state_rows.csv"),
            "gaussian_seed_level": _relative(table_dir / "gaussian_seed_level.csv"),
            "gaussian_aggregate": _relative(table_dir / "gaussian_aggregate.csv"),
            "mnist_checkpoint_level": _relative(table_dir / "mnist_checkpoint_level.csv"),
            "paper_revision_rows": _relative(table_dir / "paper_revision_rows.csv"),
        },
        "completed_at": _utc_now(),
    }
    _atomic_json(output_root / "manifest.json", manifest)
    return manifest


def preflight(config_path: Path, output_root: Path) -> dict[str, Any]:
    revision = _load_revision_config(config_path)
    execution = dict(revision["execution"])
    gaussian_cfg = dict(revision["gaussian"])
    mnist_root = _resolve_path(revision["mnist"]["source_output"])
    required = [
        _resolve_path(gaussian_cfg["theory_config"]),
        _resolve_path(gaussian_cfg["reference_output"]) / "manifest.json",
        mnist_root / "metrics.json",
        mnist_root / "round_data" / "manifest.json",
        mnist_root / "round_data" / "free_checkpoint_node_supports.npy",
        mnist_root / "round_data" / "local_measure_supports.npy",
        mnist_root / "round_data" / "local_measure_weights.npy",
    ]
    missing = [_relative(path) for path in required if not path.is_file()]
    workers = int(execution["concurrent_jobs"]) * int(execution["num_workers_per_job"])
    available = int(os.cpu_count() or 1)
    errors: list[str] = []
    if missing:
        errors.append(f"missing required inputs: {missing}")
    if workers > available:
        errors.append(f"declared worker threads {workers} exceed available CPUs {available}")
    if str(revision["evaluation"]["solver"]).lower() != "emd":
        errors.append("formal nodewise evaluation must use exact EMD")
    stable = {int(key): int(value) for key, value in gaussian_cfg["stable_round_by_seed"].items()}
    if set(stable) != {int(value) for value in gaussian_cfg["seeds"]}:
        errors.append("stable-round mapping must cover exactly the Gaussian seeds")
    result = {
        "schema_version": 1,
        "experiment": revision["experiment"],
        "status": "passed" if not errors else "failed",
        "claim_tier": revision["claim_tier"],
        "output_root": _relative(output_root),
        "available_cpus": available,
        "declared_parallel_worker_threads": workers,
        "gpu_required": False,
        "required_inputs": [_relative(path) for path in required],
        "errors": errors,
        "checked_at": _utc_now(),
    }
    if errors:
        raise RuntimeError("; ".join(errors))
    return result


def _gaussian_worker(config: str, output_root: str, seed: int) -> dict[str, Any]:
    return run_gaussian_seed(Path(config), Path(output_root), int(seed))


def _mnist_worker(config: str, output_root: str) -> dict[str, Any]:
    return run_mnist(Path(config), Path(output_root))


def run_all(config_path: Path, output_root: Path) -> dict[str, Any]:
    revision = _load_revision_config(config_path)
    output_root.mkdir(parents=True, exist_ok=True)
    _write_yaml(output_root / "resolved_config.yaml", revision)
    preflight_result = preflight(config_path, output_root)
    _atomic_json(output_root / "preflight.json", preflight_result)
    manifest_path = output_root / "run_manifest.json"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "experiment": revision["experiment"],
        "claim_tier": revision["claim_tier"],
        "status": "running",
        "pid": int(os.getpid()),
        "started_at": _utc_now(),
        "jobs": [],
        "failed_jobs": [],
    }
    _atomic_json(manifest_path, manifest)
    seeds = [int(value) for value in revision["gaussian"]["seeds"]]
    max_workers = int(revision["execution"]["concurrent_jobs"])
    context = multiprocessing.get_context("spawn")
    futures: dict[Any, str] = {}
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=context) as pool:
        for seed in seeds:
            future = pool.submit(_gaussian_worker, str(config_path), str(output_root), int(seed))
            futures[future] = f"gaussian_seed_{seed}"
        futures[pool.submit(_mnist_worker, str(config_path), str(output_root))] = "mnist"
        for future in as_completed(futures):
            job_name = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                failure = {"job": job_name, "error": f"{type(exc).__name__}: {exc}"}
                manifest["failed_jobs"].append(failure)
                print(json.dumps(failure, sort_keys=True), flush=True)
            else:
                manifest["jobs"].append({"job": job_name, "status": "completed", "result": result})
                print(json.dumps({"job": job_name, "status": "completed"}, sort_keys=True), flush=True)
            manifest["updated_at"] = _utc_now()
            _atomic_json(manifest_path, manifest)
    if manifest["failed_jobs"]:
        manifest["status"] = "failed"
        manifest["completed_at"] = _utc_now()
        _atomic_json(manifest_path, manifest)
        raise RuntimeError(f"revision audit failed jobs: {manifest['failed_jobs']}")
    aggregate_result = aggregate(config_path, output_root)
    manifest["status"] = "completed"
    manifest["aggregate"] = aggregate_result
    manifest["completed_at"] = _utc_now()
    _atomic_json(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "oracle_objective_revision_1024.yaml",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight")
    gaussian_parser = subparsers.add_parser("gaussian-seed")
    gaussian_parser.add_argument("--seed", type=int, required=True)
    subparsers.add_parser("mnist")
    subparsers.add_parser("aggregate")
    subparsers.add_parser("all")
    args = parser.parse_args()
    revision = _load_revision_config(args.config)
    output_root = (
        _resolve_path(args.output_dir)
        if args.output_dir is not None
        else _resolve_path(revision["output_dir"])
    )
    if args.command == "preflight":
        result = preflight(args.config, output_root)
    elif args.command == "gaussian-seed":
        result = run_gaussian_seed(args.config, output_root, int(args.seed))
    elif args.command == "mnist":
        result = run_mnist(args.config, output_root)
    elif args.command == "aggregate":
        result = aggregate(args.config, output_root)
    elif args.command == "all":
        result = run_all(args.config, output_root)
    else:
        raise AssertionError(args.command)
    print(json.dumps(jsonable(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
