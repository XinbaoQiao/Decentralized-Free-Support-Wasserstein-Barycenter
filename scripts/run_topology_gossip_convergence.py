from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.experiment_artifacts import (  # noqa: E402
    METHOD_FREE_SUPPORT_ITG,
    apply_override,
    benchmark_provenance_payload,
    build_sharp_feature_dataset,
    communication_payload,
    domain_for_grid,
    initial_free_support,
    jsonable,
    line_quality_payload,
    mixing_diagnostics_payload,
    normalize_initialization,
    objective_payload,
    optional_grid_shape,
    resolve_common_sharp_config,
    simplex_normalize,
)
from decentralized_wb.graph import build_graph_topology  # noqa: E402
from decentralized_wb.figure7_bar import draw_figure7_style_bar_axis  # noqa: E402
from decentralized_wb.metrics import estimated_consensus_barycenter_objective  # noqa: E402
from decentralized_wb.mixing import build_mixing_matrix  # noqa: E402
from decentralized_wb.runner import InterpolateThenGossipRunner  # noqa: E402


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("config must be a YAML mapping")
    return payload


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(jsonable(payload), sort_keys=False), encoding="utf-8")


def _topology_display_label(name: str) -> str:
    if str(name).lower().strip().replace("-", "_").replace("ő", "o").replace("é", "e") == "erdos_renyi":
        return "Erdős-Rényi"
    return str(name).replace("_", " ").capitalize()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _adjacency_artifact_relative_path(
    *,
    replicate_index: int,
    topology_index: int,
    topology_seed: int,
) -> Path:
    return (
        Path("graph_artifacts")
        / f"replicate_{int(replicate_index):03d}"
        / f"topology_{int(topology_index):02d}_seed_{int(topology_seed)}_adjacency.npz"
    )


def _graph_payload(
    adjacency: np.ndarray,
    *,
    output_dir: Path,
    replicate_index: int,
    topology_index: int,
    topology_cfg: dict[str, Any],
) -> dict[str, Any]:
    adjacency_array = np.asarray(adjacency, dtype=np.float64)
    payload: dict[str, Any] = {
        "num_agents": int(adjacency_array.shape[0]),
        "num_undirected_edges": int(np.count_nonzero(adjacency_array) // 2),
    }
    if adjacency_array.shape[0] < 128:
        payload["adjacency"] = adjacency_array.astype(float).tolist()
        return payload

    relative_path = _adjacency_artifact_relative_path(
        replicate_index=replicate_index,
        topology_index=topology_index,
        topology_seed=int(topology_cfg["seed"]),
    )
    artifact_path = output_dir / relative_path
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = artifact_path.with_suffix(".npz.tmp")
    with temporary_path.open("wb") as handle:
        np.savez_compressed(handle, adjacency=adjacency_array)
    temporary_path.replace(artifact_path)

    payload["adjacency_artifact"] = {
        "path": relative_path.as_posix(),
        "path_relative_to": "output_dir",
        "storage_format": "numpy_npz_compressed",
        "array_key": "adjacency",
        "shape": [int(value) for value in adjacency_array.shape],
        "dtype": str(adjacency_array.dtype),
        "sha256": _sha256_file(artifact_path),
        "sha256_scope": "artifact_file_bytes",
        "replicate_index": int(replicate_index),
        "topology_index": int(topology_index),
        "topology": {
            "name": str(topology_cfg["name"]),
            "builder": str(topology_cfg["topology"]),
            "seed": int(topology_cfg["seed"]),
            "grid_shape": topology_cfg.get("grid_shape"),
            "edge_prob": topology_cfg.get("edge_prob"),
            "geometric_radius": topology_cfg.get("geometric_radius"),
        },
    }
    return payload


def _resolve_output_dir(value: Any) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _resolve_config(raw_config: dict[str, Any]) -> dict[str, Any]:
    config = resolve_common_sharp_config(
        raw_config,
        default_output_dir="outputs/topology_gossip_convergence",
        default_experiment_name="topology_gossip_convergence",
    )
    seed = int(config["seed"])

    default_topologies = [
        {"name": "ring", "topology": "ring", "grid_shape": None, "edge_prob": None, "seed": seed + 10},
        {"name": "star", "topology": "star", "grid_shape": None, "edge_prob": None, "seed": seed + 11},
        {
            "name": "fully_connected",
            "topology": "fully_connected",
            "grid_shape": None,
            "edge_prob": None,
            "seed": seed + 12,
        },
        {"name": "grid", "topology": "grid", "grid_shape": None, "edge_prob": None, "seed": seed + 13},
        {
            "name": "erdos_renyi",
            "topology": "erdos_renyi",
            "grid_shape": None,
            "edge_prob": 0.5,
            "seed": seed + 14,
        },
        {"name": "exponential", "topology": "exponential", "grid_shape": None, "edge_prob": None, "seed": seed + 15},
    ]
    topologies = config.get("topologies", default_topologies)
    if not isinstance(topologies, list) or not topologies:
        raise ValueError("topologies must be a non-empty list")
    normalized_topologies = []
    for index, item in enumerate(topologies):
        if isinstance(item, str):
            entry = {"name": item, "topology": item}
        elif isinstance(item, dict):
            entry = dict(item)
        else:
            raise ValueError("each topology entry must be a string or mapping")
        entry.setdefault("name", str(entry.get("topology", f"topology_{index}")))
        entry.setdefault("topology", str(entry["name"]))
        entry.setdefault("grid_shape", None)
        entry.setdefault("edge_prob", None)
        entry.setdefault("geometric_radius", None)
        entry.setdefault("seed", seed + 10 + index)
        normalized_topologies.append(entry)
    config["topologies"] = normalized_topologies

    seed_sweep = dict(config.get("seed_sweep", {}))
    seed_sweep.setdefault("count", 1)
    seed_sweep.setdefault("base_seed", seed)
    seed_sweep.setdefault("stride", 100)
    if int(seed_sweep["count"]) <= 0:
        raise ValueError("seed_sweep.count must be positive")
    if int(seed_sweep["stride"]) <= 0:
        raise ValueError("seed_sweep.stride must be positive")
    seed_sweep["count"] = int(seed_sweep["count"])
    seed_sweep["base_seed"] = int(seed_sweep["base_seed"])
    seed_sweep["stride"] = int(seed_sweep["stride"])
    config["seed_sweep"] = seed_sweep

    mixing = dict(config.get("mixing", {}))
    mixing.setdefault("method", "metropolis")
    mixing.setdefault("gossip_steps", 1)
    config["mixing"] = mixing

    evaluation = dict(config.get("evaluation", {}))
    evaluation.setdefault("objective_source", "train_diagnostic")
    evaluation.setdefault("every_n_rounds", 0)
    objective_source = str(evaluation["objective_source"])
    if objective_source not in {"train_diagnostic", "eval_emd"}:
        raise ValueError("evaluation.objective_source must be train_diagnostic or eval_emd")
    if int(evaluation["every_n_rounds"]) < 0:
        raise ValueError("evaluation.every_n_rounds must be nonnegative")
    if objective_source == "eval_emd" and int(evaluation["every_n_rounds"]) <= 0:
        raise ValueError("evaluation.every_n_rounds must be positive when objective_source is eval_emd")
    evaluation["every_n_rounds"] = int(evaluation["every_n_rounds"])
    config["evaluation"] = evaluation

    free = dict(config.get("free", {}))
    free.setdefault("rounds", 10)
    free.setdefault("num_atoms", 64)
    free.setdefault("eta", 0.8)
    free.setdefault("solver", "emd")
    free.setdefault("sinkhorn_reg", 0.05)
    free.setdefault("algorithm_variant", "interpolate_then_gossip")
    free["initialization"] = normalize_initialization(free.get("initialization"), seed=seed + 4)
    config["free"] = free

    visualization = dict(config.get("visualization", {}))
    visualization.setdefault("objective_label", "Runner diagnostic objective")
    visualization.setdefault("residual_label", "Consensus residual")
    config["visualization"] = visualization

    execution = dict(config.get("execution", {}))
    execution.setdefault("num_workers", 1)
    execution.setdefault("ot_num_threads", 1)
    execution.setdefault("ordered_agent_reduction", True)
    execution.setdefault("compute_gossip_equivalence", True)
    execution["num_workers"] = int(execution["num_workers"])
    execution["ot_num_threads"] = int(execution["ot_num_threads"])
    execution["ordered_agent_reduction"] = bool(execution["ordered_agent_reduction"])
    execution["compute_gossip_equivalence"] = bool(execution["compute_gossip_equivalence"])
    if execution["num_workers"] <= 0 or execution["ot_num_threads"] <= 0:
        raise ValueError("execution worker and OT thread counts must be positive")
    if not execution["ordered_agent_reduction"]:
        raise ValueError("execution.ordered_agent_reduction must be true")
    config["execution"] = execution
    return config


def _replicate_config(config: dict[str, Any], replicate_index: int) -> dict[str, Any]:
    replicate = deepcopy(config)
    sweep = replicate["seed_sweep"]
    base_seed = int(sweep["base_seed"]) + int(replicate_index) * int(sweep["stride"])
    replicate["seed"] = base_seed
    replicate["line"]["data_seed"] = base_seed
    replicate["line"]["train_sample_seed"] = base_seed + 1
    replicate["line"]["eval_sample_seed"] = base_seed + 2
    replicate["free"]["initialization"]["seed"] = base_seed + 4
    for topology_index, topology_cfg in enumerate(replicate["topologies"]):
        topology_cfg["seed"] = base_seed + 10 + int(topology_index)
    return replicate


def _seed_payload(config: dict[str, Any]) -> dict[str, int]:
    return {
        "base": int(config["seed"]),
        "data": int(config["line"]["data_seed"]),
        "train_sample": int(config["line"]["train_sample_seed"]),
        "eval_sample": int(config["line"]["eval_sample_seed"]),
        "free_initialization": int(config["free"]["initialization"]["seed"]),
    }


def _centralized_summary(replicates: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray(
        [float(item["centralized_reference"]["objective"]["eval_emd"]) for item in replicates],
        dtype=np.float64,
    )
    first = replicates[0]["centralized_reference"]
    return {
        "method": str(first["method"]),
        "support_count": int(first["support_count"]),
        "payload_dim": int(first["payload_dim"]),
        "objective_source": "eval_emd",
        "objective": {
            "eval_emd_mean": float(np.mean(values)),
            "eval_emd_std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
            "eval_emd_values": values.astype(float).tolist(),
            "eval_emd_gap_to_centralized_mean": 0.0,
            "eval_emd_gap_to_centralized_std": 0.0,
            "eval_emd_gap_to_centralized_values": np.zeros_like(values).astype(float).tolist(),
            "num_seeds": int(values.size),
        },
    }


def _topology_summaries(replicates: list[dict[str, Any]], topology_order: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    centralized_values = np.asarray(
        [float(item["centralized_reference"]["objective"]["eval_emd"]) for item in replicates],
        dtype=np.float64,
    )
    for topology_cfg in topology_order:
        topology_name = str(topology_cfg["name"])
        per_seed = [
            next(item for item in replicate["topology_results"] if str(item["topology"]) == topology_name)
            for replicate in replicates
        ]
        values = np.asarray([float(item["objective"]["eval_emd"]) for item in per_seed], dtype=np.float64)
        gaps = values - centralized_values
        first = per_seed[0]
        summaries.append(
            {
                "method": METHOD_FREE_SUPPORT_ITG,
                "topology": topology_name,
                "topology_builder": str(first["topology_builder"]),
                "support_count": int(first["support_count"]),
                "payload_dim": int(first["payload_dim"]),
                "objective_source": str(first["objective_source"]),
                "objective": {
                    "eval_emd_mean": float(np.mean(values)),
                    "eval_emd_std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                    "eval_emd_values": values.astype(float).tolist(),
                    "eval_emd_gap_to_centralized_mean": float(np.mean(gaps)),
                    "eval_emd_gap_to_centralized_std": float(np.std(gaps, ddof=1)) if gaps.size > 1 else 0.0,
                    "eval_emd_gap_to_centralized_values": gaps.astype(float).tolist(),
                    "num_seeds": int(values.size),
                },
                "communication": first["communication"],
                "mixing": first["mixing"],
                "graph": {
                    "topology_model": first["graph"].get("topology_model"),
                    "edge_prob": first["graph"].get("edge_prob"),
                    "connected_conditioning": first["graph"].get("connected_conditioning"),
                },
            }
        )
    return summaries


def _trajectory_payload(
    history: list[Any],
    *,
    weights: np.ndarray,
    dataset: Any,
    objective_source: str,
    eval_every_n_rounds: int,
    num_workers: int = 1,
) -> dict[str, Any]:
    rounds = [int(item.round_idx) + 1 for item in history]
    runner_diagnostic = [float(item.metrics["estimated_global_barycenter_objective"]) for item in history]
    eval_rounds: list[int] = []
    eval_emd: list[float] = []
    if int(eval_every_n_rounds) > 0:
        for item, round_number in zip(history, rounds, strict=True):
            if round_number % int(eval_every_n_rounds) != 0 and round_number != len(history):
                continue
            support = np.asarray(item.next_supports, dtype=np.float64).mean(axis=0)
            value = estimated_consensus_barycenter_objective(
                support,
                weights,
                dataset.eval_measures,
                solver="emd",
                num_workers=int(num_workers),
            )
            eval_rounds.append(round_number)
            eval_emd.append(float(value))
    if objective_source == "train_diagnostic":
        objective_rounds = rounds
        objective_values = runner_diagnostic
    else:
        objective_rounds = eval_rounds
        objective_values = eval_emd
    return {
        "rounds": rounds,
        "objective_source": str(objective_source),
        "objective_rounds": objective_rounds,
        "objective_values": objective_values,
        "runner_diagnostic_objective": runner_diagnostic,
        "eval_emd_rounds": eval_rounds,
        "eval_emd": eval_emd,
        "consensus_residual": [float(item.metrics["consensus_residual"]) for item in history],
        "estimated_global_barycenter_objective": runner_diagnostic,
        "gossip_equivalence_error": [float(item.metrics["gossip_equivalence_error"]) for item in history],
        "successive_update_residual": [float(item.metrics["successive_update_residual"]) for item in history],
        "local_interpolation_residual": [float(item.metrics["local_interpolation_residual"]) for item in history],
    }


def _run_topology(
    config: dict[str, Any],
    topology_cfg: dict[str, Any],
    dataset: Any,
    domain: dict[str, Any],
    *,
    output_dir: Path,
    replicate_index: int,
    topology_index: int,
) -> dict[str, Any]:
    graph_start = time.perf_counter()
    adjacency = build_graph_topology(
        int(dataset.metadata["num_agents"]),
        str(topology_cfg["topology"]),
        grid_shape=optional_grid_shape(topology_cfg.get("grid_shape"), name=f"topologies.{topology_cfg['name']}.grid_shape"),
        edge_prob=topology_cfg.get("edge_prob"),
        geometric_radius=topology_cfg.get("geometric_radius"),
        seed=int(topology_cfg["seed"]),
    )
    mixing = build_mixing_matrix(adjacency, method=str(config["mixing"]["method"]))
    graph_seconds = time.perf_counter() - graph_start

    free_cfg = config["free"]
    support = initial_free_support(config, domain)
    run_start = time.perf_counter()
    runner = InterpolateThenGossipRunner(
        measures=dataset.train_measures,
        initial_support=support,
        mixing_matrix=mixing,
        gossip_steps=int(config["mixing"]["gossip_steps"]),
        rounds=int(free_cfg["rounds"]),
        eta=float(free_cfg["eta"]),
        solver=str(free_cfg["solver"]),
        sinkhorn_reg=float(free_cfg["sinkhorn_reg"]),
        algorithm_variant=str(free_cfg["algorithm_variant"]),
        num_workers=int(config["execution"]["num_workers"]),
        compute_gossip_equivalence=bool(config["execution"]["compute_gossip_equivalence"]),
    )
    result = runner.run()
    run_seconds = time.perf_counter() - run_start

    final_support = np.asarray(result.final_state.supports, dtype=np.float64).mean(axis=0)
    weights = simplex_normalize(result.final_state.weights)
    payload_dim = int(final_support.shape[0] * final_support.shape[1])
    objective = objective_payload(
        support=final_support,
        weights=weights,
        dataset=dataset,
        sinkhorn_reg=float(config["evaluation"]["sinkhorn_reg"]),
        compute_sinkhorn=bool(config["evaluation"]["compute_sinkhorn_objective"]),
        num_workers=int(config["execution"]["num_workers"]),
    )
    graph_payload = _graph_payload(
        adjacency,
        output_dir=output_dir,
        replicate_index=replicate_index,
        topology_index=topology_index,
        topology_cfg=topology_cfg,
    )
    topology_key = str(topology_cfg["topology"]).lower().strip().replace("-", "_").replace("ő", "o").replace("é", "e")
    if topology_key == "erdos_renyi":
        edge_prob = 0.35 if topology_cfg.get("edge_prob") is None else float(topology_cfg["edge_prob"])
        graph_payload.update(
            {
                "topology_model": "Erdős-Rényi G(n,p)",
                "edge_prob": edge_prob,
                "connected_conditioning": True,
                "connectivity_policy": "reject disconnected G(n,p) samples",
            }
        )
    return {
        "method": METHOD_FREE_SUPPORT_ITG,
        "topology": str(topology_cfg["name"]),
        "topology_builder": str(topology_cfg["topology"]),
        "support_count": int(final_support.shape[0]),
        "payload_dim": int(payload_dim),
        "objective_source": str(config["evaluation"]["objective_source"]),
        "objective": objective,
        "trajectory": _trajectory_payload(
            result.history,
            weights=weights,
            dataset=dataset,
            objective_source=str(config["evaluation"]["objective_source"]),
            eval_every_n_rounds=int(config["evaluation"]["every_n_rounds"]),
            num_workers=int(config["execution"]["num_workers"]),
        ),
        "communication": communication_payload(
            mixing,
            gossip_steps=int(config["mixing"]["gossip_steps"]),
            rounds=int(free_cfg["rounds"]),
            payload_dim=payload_dim,
        ),
        "quality": line_quality_payload(support=final_support, weights=weights, dataset=dataset),
        "graph": graph_payload,
        "mixing": {
            "method": str(config["mixing"]["method"]),
            "gossip_steps": int(config["mixing"]["gossip_steps"]),
            "diagnostics": mixing_diagnostics_payload(
                mixing,
                adjacency=adjacency,
                gossip_steps=int(config["mixing"]["gossip_steps"]),
            ),
        },
        "runtime": {
            "graph_setup_seconds": float(graph_seconds),
            "runner_seconds": float(run_seconds),
        },
    }


def _centralized_reference(config: dict[str, Any], dataset: Any, domain: dict[str, Any]) -> dict[str, Any]:
    start = time.perf_counter()
    initial_support = initial_free_support(config, domain)
    weights = np.full(initial_support.shape[0], 1.0 / float(initial_support.shape[0]), dtype=np.float64)
    measure_weights = np.full(len(dataset.train_measures), 1.0 / float(len(dataset.train_measures)), dtype=np.float64)
    support = np.asarray(
        ot.lp.free_support_barycenter(
            [measure.support for measure in dataset.train_measures],
            [measure.weights for measure in dataset.train_measures],
            initial_support,
            b=weights,
            weights=measure_weights,
            numItermax=int(config["free"]["rounds"]),
            stopThr=0.0,
            verbose=False,
            log=False,
            numThreads=1,
        ),
        dtype=np.float64,
    )
    objective = objective_payload(
        support=support,
        weights=weights,
        dataset=dataset,
        sinkhorn_reg=float(config["evaluation"]["sinkhorn_reg"]),
        compute_sinkhorn=bool(config["evaluation"]["compute_sinkhorn_objective"]),
        num_workers=int(config["execution"]["num_workers"]),
    )
    return {
        "method": "Centralized free-support WB",
        "same_setting_as_topology_runs": True,
        "training_data": "all local train measures",
        "support_count": int(support.shape[0]),
        "payload_dim": int(support.shape[0] * support.shape[1]),
        "iterations": int(config["free"]["rounds"]),
        "matched_decentralized_rounds": int(config["free"]["rounds"]),
        "optimization_solver": "POT ot.lp.free_support_barycenter",
        "evaluation_solver": "emd",
        "evaluation_sinkhorn_reg": float(config["evaluation"]["sinkhorn_reg"]),
        "initialization": dict(config["free"]["initialization"]),
        "objective_source": "eval_emd",
        "objective": objective,
        "quality": line_quality_payload(support=support, weights=weights, dataset=dataset),
        "runtime": {"runner_seconds": float(time.perf_counter() - start)},
    }


def _save_figure(output_dir: Path, metrics: dict[str, Any], config: dict[str, Any]) -> Path:
    figure_path = output_dir / "topology_gossip_convergence.png"
    pdf_path = output_dir / "topology_gossip_convergence.pdf"
    results = sorted(
        metrics["topology_summary"],
        key=lambda item: float(item["objective"]["eval_emd_gap_to_centralized_mean"]),
    )
    plot_items = [metrics["centralized_summary"], *results]
    labels = ["Centralized", *[_topology_display_label(str(item["topology"])) for item in results]]
    objective_values = np.asarray(
        [float(item["objective"]["eval_emd_gap_to_centralized_mean"]) for item in plot_items],
        dtype=np.float64,
    )
    objective_std = np.asarray(
        [float(item["objective"]["eval_emd_gap_to_centralized_std"]) for item in plot_items],
        dtype=np.float64,
    )
    fig = plt.figure(figsize=(3.35, 2.55), dpi=220, facecolor="white")
    ax = fig.add_axes([0.20, 0.34, 0.78, 0.63])
    draw_figure7_style_bar_axis(
        ax,
        labels=labels,
        values=objective_values,
        errors=objective_std,
        ylabel="WB Objective Gap",
    )
    fig.savefig(figure_path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return figure_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run topology gossip convergence experiment.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "topology_gossip_convergence_quick.yaml")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--override", action="append", default=[], help="Override config value with dotted key=value.")
    args = parser.parse_args()

    total_start = time.perf_counter()
    raw_config = _load_config(args.config)
    for override in args.override:
        apply_override(raw_config, override)
    if args.output_dir is not None:
        raw_config["output_dir"] = str(args.output_dir)
    config = _resolve_config(raw_config)
    output_dir = _resolve_output_dir(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_config_path = output_dir / "resolved_config.yaml"
    _write_yaml(resolved_config_path, config)

    replicate_records: list[dict[str, Any]] = []
    dataset_seconds = 0.0
    first_dataset = None
    for replicate_index in range(int(config["seed_sweep"]["count"])):
        replicate_config = _replicate_config(config, replicate_index)
        dataset_start = time.perf_counter()
        dataset = build_sharp_feature_dataset(replicate_config)
        dataset_seconds += time.perf_counter() - dataset_start
        if first_dataset is None:
            first_dataset = dataset
        domain = domain_for_grid(replicate_config, dataset)
        topology_results = [
            _run_topology(
                replicate_config,
                topology_cfg,
                dataset,
                domain,
                output_dir=output_dir,
                replicate_index=replicate_index,
                topology_index=topology_index,
            )
            for topology_index, topology_cfg in enumerate(replicate_config["topologies"])
        ]
        centralized_reference = _centralized_reference(replicate_config, dataset, domain)
        replicate_records.append(
            {
                "replicate_index": int(replicate_index),
                "seeds": _seed_payload(replicate_config),
                "centralized_reference": centralized_reference,
                "topology_results": topology_results,
            }
        )

    if first_dataset is None:
        raise RuntimeError("seed_sweep.count must produce at least one replicate")
    topology_results = replicate_records[0]["topology_results"]
    centralized_reference = replicate_records[0]["centralized_reference"]
    topology_summary = _topology_summaries(replicate_records, config["topologies"])
    centralized_summary = _centralized_summary(replicate_records)
    metrics: dict[str, Any] = {
        "experiment": "topology_gossip_convergence",
        **benchmark_provenance_payload(),
        "objective_source": str(config["evaluation"]["objective_source"]),
        "evaluation_every_n_rounds": int(config["evaluation"]["every_n_rounds"]),
        "seeds": replicate_records[0]["seeds"],
        "seed_sweep": dict(config["seed_sweep"]),
        "seed_replicates": [item["seeds"] for item in replicate_records],
        "execution": dict(config["execution"]),
        "line": {
            "mode": str(config["line"]["mode"]),
            "metadata": first_dataset.metadata,
            "local_support_size_train": int(first_dataset.metadata["local_support_size_train"]),
            "local_support_size_eval": int(first_dataset.metadata["local_support_size_eval"]),
        },
        "centralized_reference": centralized_reference,
        "centralized_summary": centralized_summary,
        "topology_results": topology_results,
        "topology_summary": topology_summary,
        "topology_replicates": replicate_records,
        "runtime": {
            "dataset_seconds": float(dataset_seconds),
        },
        "resolved_config": config,
    }
    figure_start = time.perf_counter()
    figure_path = _save_figure(output_dir, metrics, config)
    metrics["runtime"]["rendering_seconds"] = float(time.perf_counter() - figure_start)
    metrics["runtime"]["total_seconds"] = float(time.perf_counter() - total_start)

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(jsonable(metrics), indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "figure": str(figure_path),
                "figure_pdf": str(output_dir / "topology_gossip_convergence.pdf"),
                "metrics": str(metrics_path),
                "resolved_config": str(resolved_config_path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
