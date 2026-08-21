from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.distributions import DiscreteMeasure  # noqa: E402
from decentralized_wb.interpolate import interpolate_support  # noqa: E402
from decentralized_wb.metrics import (  # noqa: E402
    consensus_residual,
    estimated_consensus_barycenter_objective,
    estimated_global_barycenter_objective,
)
from decentralized_wb.mixing import build_mixing_matrix, check_mixing_matrix  # noqa: E402
from decentralized_wb.runner import InterpolateThenGossipRunner  # noqa: E402


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "appendix_supplement_staging" / "ablations" / "er_network_scale"
SEED = 3407
DEFAULT_NUM_SEEDS = 5
DIMENSION = 2
LOCAL_SUPPORT_SIZE_TRAIN = 5
LOCAL_SUPPORT_SIZE_EVAL = 7
OBJECTIVE_AGENT_SAMPLE_SIZE = 16
OBJECTIVE_MEASURE_SAMPLE_SIZE = 16
CENTRALIZED_REFERENCE_ROUNDS = 12
LINE_LENGTH = 1.0
ROUNDS = 6
DEFAULT_M = 4
DEFAULT_L = 1
DEFAULT_ETA = 0.5
DEFAULT_SOLVER = "emd"
DEFAULT_TAU = 0.05

SCALES = [
    {
        "key": "small",
        "title": "Small ER graph",
        "reported_agents": 8,
        "reported_edges": 16,
        "active_agents": 8,
        "active_edges": 16,
        "proxy": False,
        "density_edges": [8, 16, 24],
        "line_slope": 0.20,
        "line_separation": 0.10,
        "line_noise_std": 0.003,
        "sample_seed_offset": 0,
    },
    {
        "key": "medium",
        "title": "Medium ER graph",
        "reported_agents": 256,
        "reported_edges": 2048,
        "active_agents": 256,
        "active_edges": 2048,
        "proxy": False,
        "density_edges": [1024, 2048, 4096],
        "line_slope": 0.35,
        "line_separation": 0.18,
        "line_noise_std": 0.005,
        "sample_seed_offset": 1000,
    },
    {
        "key": "large",
        "title": "Large-scale ER graph",
        "reported_agents": 1_024,
        "reported_edges": 8_192,
        "active_agents": 1_024,
        "active_edges": 8_192,
        "proxy": False,
        "density_edges": [4096, 8192, 16384],
        "line_slope": 0.60,
        "line_separation": 0.28,
        "line_noise_std": 0.008,
        "sample_seed_offset": 2000,
    },
]

ABLATION_GROUPS = {
    "m": [5, 50, 500, 5000],
    "L": [1, 2, 4],
    "scale": ["small", "medium", "large"],
    "sinkhorn_tau": [1.0, 0.1, 0.01],
    "topology_density": ["star", "ring", "grid", "erdos_renyi", "exponential", "fully_connected"],
    "initialization": ["coarse_grid", "jittered_grid", "random"],
}

PANEL_ORDER = ["m", "L", "scale", "sinkhorn_tau", "topology_density", "initialization"]
PANEL_TITLES = {
    "m": r"A  Support $m$",
    "L": r"B  Gossip $S$",
    "scale": "C  Network size",
    "sinkhorn_tau": r"D  Sinkhorn $\tau$",
    "topology_density": "E  Topology",
    "initialization": "F  Initialization",
}

STYLE_COLORS = ["#ef3b2c", "#9e9e9e", "#e6863b", "#e9b72f", "#5470c6", "#6aa84f"]
STYLE_MARKERS = ["^", "s", "D", "o", "^", "d"]
TOPOLOGY_LINESTYLES = ["-", "--", "-.", ":", (0, (5, 2, 1, 2)), (0, (1, 1))]


def _format_int(value: int) -> str:
    return f"{int(value):,}"


def _make_line_measures(
    num_agents: int,
    support_size: int,
    *,
    sample_seed: int,
    line_slope: float,
    line_separation: float,
    line_noise_std: float,
) -> list[DiscreteMeasure]:
    rng_sample = np.random.default_rng(int(sample_seed))
    direction = np.array([1.0, float(line_slope)], dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    offsets = np.linspace(-float(line_separation), float(line_separation), int(num_agents), dtype=np.float64)
    if int(num_agents) == 1:
        offsets = np.array([0.0], dtype=np.float64)
    measures: list[DiscreteMeasure] = []
    for offset in offsets:
        center = np.array([0.5, 0.5], dtype=np.float64) + float(offset) * normal
        line_positions = rng_sample.uniform(-0.5 * LINE_LENGTH, 0.5 * LINE_LENGTH, size=(int(support_size), 1))
        support = center[None, :] + line_positions * direction[None, :]
        support += float(line_noise_std) * rng_sample.normal(size=support.shape)
        support = np.clip(support, 0.0, 1.0)
        weights = np.full((int(support_size),), 1.0 / float(support_size), dtype=np.float64)
        measures.append(DiscreteMeasure(support=support, weights=weights))
    return measures


def _local_objective_values(
    supports: np.ndarray,
    weights: np.ndarray,
    measures: list[DiscreteMeasure],
) -> list[float]:
    values: list[float] = []
    for support, measure in zip(np.asarray(supports, dtype=np.float64), measures, strict=True):
        values.append(
            estimated_global_barycenter_objective(
                support[None, :, :],
                weights,
                [measure],
                solver=DEFAULT_SOLVER,
                sinkhorn_reg=DEFAULT_TAU,
            )
        )
    return values


def _sample_indices(num_items: int, sample_size: int, *, seed: int) -> np.ndarray:
    n = int(num_items)
    size = int(sample_size)
    if size <= 0 or n <= size:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(n, size=size, replace=False)).astype(np.int64)


def _nodewise_global_objective(
    supports: np.ndarray,
    weights: np.ndarray,
    measures: list[DiscreteMeasure],
    *,
    agent_indices: np.ndarray,
    measure_indices: np.ndarray,
) -> float:
    values = np.asarray(supports, dtype=np.float64)
    selected_measures = [measures[int(idx)] for idx in np.asarray(measure_indices, dtype=np.int64)]
    costs = [
        estimated_consensus_barycenter_objective(
            values[int(agent_idx)],
            weights,
            selected_measures,
            solver=DEFAULT_SOLVER,
            sinkhorn_reg=DEFAULT_TAU,
        )
        for agent_idx in np.asarray(agent_indices, dtype=np.int64)
    ]
    return float(np.mean(costs)) if costs else 0.0


def _centralized_reference_support(
    initial_support: np.ndarray,
    weights: np.ndarray,
    measures: list[DiscreteMeasure],
) -> np.ndarray:
    support = np.asarray(initial_support, dtype=np.float64).copy()
    for _ in range(CENTRALIZED_REFERENCE_ROUNDS):
        projected = [
            interpolate_support(
                support,
                measure,
                weights,
                eta=1.0,
                solver=DEFAULT_SOLVER,
                sinkhorn_reg=DEFAULT_TAU,
            ).projected_support
            for measure in measures
        ]
        mean_projected = np.mean(np.stack(projected, axis=0), axis=0)
        support = (1.0 - DEFAULT_ETA) * support + DEFAULT_ETA * mean_projected
    return support


def _objective_snapshot(
    supports: np.ndarray,
    weights: np.ndarray,
    measures: list[DiscreteMeasure],
    *,
    reference_objective: float,
    agent_indices: np.ndarray,
    measure_indices: np.ndarray,
) -> tuple[float, float, float, float]:
    local_values = np.asarray(_local_objective_values(supports, weights, measures), dtype=np.float64)
    consensus_support = np.asarray(supports, dtype=np.float64).mean(axis=0)
    consensus_objective = estimated_consensus_barycenter_objective(
        consensus_support,
        weights,
        measures,
        solver=DEFAULT_SOLVER,
        sinkhorn_reg=DEFAULT_TAU,
    )
    nodewise_objective = _nodewise_global_objective(
        supports,
        weights,
        measures,
        agent_indices=agent_indices,
        measure_indices=measure_indices,
    )
    return (
        float(local_values.mean()),
        float(local_values.std()),
        float(consensus_objective),
        float(nodewise_objective - reference_objective),
    )


def _connected_random_graph(num_nodes: int, target_edges: int, *, seed: int) -> np.ndarray:
    n = int(num_nodes)
    target = int(target_edges)
    possible = n * (n - 1) // 2
    if target < n - 1 or target > possible:
        raise ValueError(f"invalid connected simple graph edge count: n={n}, edges={target}")
    rng = np.random.default_rng(int(seed))
    adjacency = np.zeros((n, n), dtype=np.float64)
    for node in range(1, n):
        parent = int(rng.integers(0, node))
        adjacency[node, parent] = 1.0
        adjacency[parent, node] = 1.0
    candidates = [(i, j) for i in range(n) for j in range(i + 1, n) if adjacency[i, j] == 0.0]
    rng.shuffle(candidates)
    for i, j in candidates[: target - (n - 1)]:
        adjacency[i, j] = 1.0
        adjacency[j, i] = 1.0
    return adjacency


def _grid_shape(num_nodes: int) -> tuple[int, int]:
    n = int(num_nodes)
    rows = int(math.isqrt(n))
    while rows > 1 and n % rows != 0:
        rows -= 1
    return rows, n // rows


def _grid_edge_count(num_nodes: int) -> int:
    rows, cols = _grid_shape(num_nodes)
    return rows * (cols - 1) + (rows - 1) * cols


def _exponential_edge_count(num_nodes: int) -> int:
    n = int(num_nodes)
    edges = 0
    offset = 1
    while offset * 2 < n:
        edges += n
        offset *= 2
    if offset * 2 == n:
        edges += n // 2
    return edges


def _reported_topology_edges(topology: str, num_nodes: int, er_edges: int) -> int:
    n = int(num_nodes)
    if topology == "star":
        return n - 1
    if topology == "ring":
        return n if n > 2 else max(0, n - 1)
    if topology == "grid":
        return _grid_edge_count(n)
    if topology == "erdos_renyi":
        return int(er_edges)
    if topology == "exponential":
        return _exponential_edge_count(n)
    if topology == "fully_connected":
        return n * (n - 1) // 2
    raise ValueError(f"unknown topology: {topology}")


def _build_topology_graph(num_nodes: int, topology: str, *, er_edges: int, seed: int) -> np.ndarray:
    n = int(num_nodes)
    adjacency = np.zeros((n, n), dtype=np.float64)
    if topology == "erdos_renyi":
        return _connected_random_graph(n, int(er_edges), seed=seed)
    if topology == "star":
        adjacency[0, 1:] = 1.0
        adjacency[1:, 0] = 1.0
        return adjacency
    if topology == "ring":
        for i in range(n):
            adjacency[i, (i - 1) % n] = 1.0
            adjacency[i, (i + 1) % n] = 1.0
        np.fill_diagonal(adjacency, 0.0)
        return adjacency
    if topology == "grid":
        rows, cols = _grid_shape(n)
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                if r > 0:
                    adjacency[idx, (r - 1) * cols + c] = 1.0
                if r + 1 < rows:
                    adjacency[idx, (r + 1) * cols + c] = 1.0
                if c > 0:
                    adjacency[idx, r * cols + c - 1] = 1.0
                if c + 1 < cols:
                    adjacency[idx, r * cols + c + 1] = 1.0
        return adjacency
    if topology == "exponential":
        offset = 1
        while offset * 2 < n:
            for i in range(n):
                j = (i + offset) % n
                adjacency[i, j] = 1.0
                adjacency[j, i] = 1.0
            offset *= 2
        if offset * 2 == n:
            for i in range(n // 2):
                j = i + offset
                adjacency[i, j] = 1.0
                adjacency[j, i] = 1.0
        return adjacency
    if topology == "fully_connected":
        adjacency[:] = 1.0
        np.fill_diagonal(adjacency, 0.0)
        return adjacency
    raise ValueError(f"unknown topology: {topology}")


def _initial_support(method: str, m: int, *, seed: int) -> np.ndarray:
    method = str(method)
    if method == "random":
        rng = np.random.default_rng(int(seed))
        return rng.normal(loc=0.0, scale=1.0, size=(int(m), DIMENSION)).astype(np.float64)
    side = math.ceil(math.sqrt(int(m)))
    xs = np.linspace(0.08, 0.92, side)
    grid = np.array([(x, y) for x in xs for y in xs], dtype=np.float64)[: int(m)]
    if method == "coarse_grid":
        return grid
    if method == "jittered_grid":
        rng = np.random.default_rng(int(seed))
        return np.clip(grid + rng.normal(scale=0.015, size=grid.shape), 0.0, 1.0)
    raise ValueError(f"unknown initialization: {method}")


def _run_config(scale: dict[str, Any], group: str, value: Any, random_seed: int, seed_index: int) -> dict[str, Any]:
    m = DEFAULT_M
    L = DEFAULT_L
    eta = DEFAULT_ETA
    solver = DEFAULT_SOLVER
    tau = DEFAULT_TAU
    init = "coarse_grid"
    topology = "erdos_renyi"
    active_edges = int(scale["active_edges"])
    reported_edges = int(scale["reported_edges"])

    if group == "m":
        m = int(value)
    elif group == "L":
        L = int(value)
    elif group == "scale":
        pass
    elif group == "sinkhorn_tau":
        solver = "sinkhorn"
        tau = float(value)
    elif group == "topology_density":
        topology = str(value)
        active_edges = _reported_topology_edges(topology, int(scale["active_agents"]), int(scale["active_edges"]))
        reported_edges = _reported_topology_edges(topology, int(scale["reported_agents"]), int(scale["reported_edges"]))
    elif group == "initialization":
        init = str(value)
    else:
        raise ValueError(f"unknown ablation group: {group}")

    active_agents = int(scale["active_agents"])
    seed_offset = int(scale.get("sample_seed_offset", 0)) + int(seed_index) * 100_000
    line_family = {
        "line_slope": float(scale["line_slope"]),
        "line_separation": float(scale["line_separation"]),
        "line_noise_std": float(scale["line_noise_std"]),
        "sample_seed_offset": seed_offset,
    }
    train_measures = _make_line_measures(
        active_agents,
        LOCAL_SUPPORT_SIZE_TRAIN,
        sample_seed=int(random_seed) + 1 + seed_offset,
        line_slope=line_family["line_slope"],
        line_separation=line_family["line_separation"],
        line_noise_std=line_family["line_noise_std"],
    )
    eval_measures = _make_line_measures(
        active_agents,
        LOCAL_SUPPORT_SIZE_EVAL,
        sample_seed=int(random_seed) + 2 + seed_offset,
        line_slope=line_family["line_slope"],
        line_separation=line_family["line_separation"],
        line_noise_std=line_family["line_noise_std"],
    )
    value_seed = sum(ord(char) for char in f"{scale['key']}::{group}::{value}")
    default_graph_seed = int(random_seed) + 16 + sum(ord(char) for char in f"{scale['key']}::default_er")
    topology_graph_seed = int(random_seed) + 16 + sum(ord(char) for char in f"{scale['key']}::topology::{topology}")
    graph_seed = topology_graph_seed if group == "topology_density" else default_graph_seed
    adjacency = _build_topology_graph(active_agents, topology, er_edges=active_edges, seed=graph_seed)
    mixing = build_mixing_matrix(adjacency, method="metropolis")
    init_seed_offset = sum(ord(char) for char in f"init::{init}") if group == "initialization" else 0
    support_seed = int(random_seed) + 4 + int(m) * 17 + init_seed_offset
    support = _initial_support(init, m, seed=support_seed)
    runner = InterpolateThenGossipRunner(
        measures=train_measures,
        initial_support=support,
        mixing_matrix=mixing,
        gossip_steps=L,
        rounds=ROUNDS,
        eta=eta,
        solver=solver,
        sinkhorn_reg=tau,
        algorithm_variant="interpolate_then_gossip",
    )
    weights = runner.state.weights
    objective_sample_seed = int(random_seed) + 1009 + sum(ord(char) for char in f"{scale['key']}::objective_sample")
    objective_agent_indices = _sample_indices(
        active_agents,
        OBJECTIVE_AGENT_SAMPLE_SIZE,
        seed=objective_sample_seed,
    )
    objective_measure_indices = _sample_indices(
        active_agents,
        OBJECTIVE_MEASURE_SAMPLE_SIZE,
        seed=objective_sample_seed + 17,
    )
    reference_support = _centralized_reference_support(support, weights, train_measures)
    reference_objective = estimated_consensus_barycenter_objective(
        reference_support,
        weights,
        [eval_measures[int(idx)] for idx in objective_measure_indices],
        solver=DEFAULT_SOLVER,
        sinkhorn_reg=DEFAULT_TAU,
    )
    initial_objective, initial_std, initial_consensus_objective, initial_nodewise_gap = _objective_snapshot(
        runner.state.supports,
        weights,
        eval_measures,
        reference_objective=reference_objective,
        agent_indices=objective_agent_indices,
        measure_indices=objective_measure_indices,
    )
    objective = [initial_objective]
    objective_std = [initial_std]
    consensus_objective = [initial_consensus_objective]
    nodewise_gap = [initial_nodewise_gap]
    consensus = [consensus_residual(runner.state.supports)]
    for round_result in runner.run().history:
        next_objective, next_std, next_consensus_objective, next_nodewise_gap = _objective_snapshot(
            round_result.next_supports,
            weights,
            eval_measures,
            reference_objective=reference_objective,
            agent_indices=objective_agent_indices,
            measure_indices=objective_measure_indices,
        )
        objective.append(next_objective)
        objective_std.append(next_std)
        consensus_objective.append(next_consensus_objective)
        nodewise_gap.append(next_nodewise_gap)
        consensus.append(consensus_residual(round_result.next_supports))
    graph_diag = check_mixing_matrix(mixing, adjacency=adjacency)
    possible_reported = int(scale["reported_agents"]) * (int(scale["reported_agents"]) - 1) // 2
    return {
        "scale": scale["key"],
        "ablation_group": group,
        "changed_parameter": group,
        "changed_value": value,
        "random_seed": int(random_seed),
        "seed_index": int(seed_index),
        "reported_agents": int(scale["reported_agents"]),
        "reported_edges": int(reported_edges),
        "reported_density": float(reported_edges) / float(possible_reported),
        "active_agents": active_agents,
        "active_edges": int(np.count_nonzero(np.triu(adjacency > 0.0, k=1))),
        "is_proxy": bool(scale["proxy"]),
        "num_atoms": int(m),
        "gossip_steps": int(L),
        "eta": float(eta),
        "line_family": line_family,
        "solver_settings": {"solver": solver, "sinkhorn_tau": tau if solver == "sinkhorn" else None},
        "initialization": init,
        "topology": topology,
        "graph_seed": int(graph_seed),
        "support_seed": int(support_seed),
        "reference_objective": float(reference_objective),
        "reference_method": "centralized_interpolation_reference",
        "reference_rounds": int(CENTRALIZED_REFERENCE_ROUNDS),
        "objective_agent_indices": [int(idx) for idx in objective_agent_indices],
        "objective_measure_indices": [int(idx) for idx in objective_measure_indices],
        "objective_estimator": "nodewise_global_wb_objective_gap",
        "objective_agent_sample_size": int(len(objective_agent_indices)),
        "objective_measure_sample_size": int(len(objective_measure_indices)),
        "spectral_gap": float(graph_diag["spectral_gap"]),
        "rho": float(graph_diag["slem"]),
        "rho_power_L": float(graph_diag["slem"]) ** int(L),
        "trajectory": {
            "rounds": list(range(ROUNDS + 1)),
            "objective_value_trajectory": nodewise_gap,
            "nodewise_objective_gap_trajectory": nodewise_gap,
            "nodewise_local_objective_trajectory": objective,
            "objective_std_trajectory": objective_std,
            "consensus_objective_trajectory": consensus_objective,
            "distance_to_consensus_trajectory": consensus,
            "objective_error_band": "single_seed_no_error_band",
            "objective_source": "sampled_nodewise_supports_against_sampled_global_eval_measures_minus_centralized_reference",
            "objective_metric": "nodewise_wb_objective_gap",
        },
        "nodewise_local_objective_trajectory": objective,
        "nodewise_objective_gap_trajectory": nodewise_gap,
        "objective_trajectory": nodewise_gap,
        "consensus_trajectory": consensus,
        "consensus_objective_trajectory": consensus_objective,
        "final_emd_objective": nodewise_gap[-1],
        "final_objective": nodewise_gap[-1],
        "final_nodewise_objective_gap": nodewise_gap[-1],
        "final_consensus_objective": consensus_objective[-1],
        "final_consensus_residual": consensus[-1],
    }


def _task(args: tuple[dict[str, Any], str, Any, int, int]) -> dict[str, Any]:
    return _run_config(*args)


def _aggregate_seed_runs(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not seed_runs:
        raise ValueError("cannot aggregate an empty seed run list")
    ordered = sorted(seed_runs, key=lambda item: int(item["seed_index"]))
    first = ordered[0]
    trajectories = np.asarray(
        [item["trajectory"]["objective_value_trajectory"] for item in ordered],
        dtype=np.float64,
    )
    consensus = np.asarray([item["trajectory"]["distance_to_consensus_trajectory"] for item in ordered], dtype=np.float64)
    local_objectives = np.asarray([item["trajectory"]["nodewise_local_objective_trajectory"] for item in ordered], dtype=np.float64)
    consensus_objectives = np.asarray([item["trajectory"]["consensus_objective_trajectory"] for item in ordered], dtype=np.float64)
    reference_objectives = np.asarray([item["reference_objective"] for item in ordered], dtype=np.float64)
    ddof = 1 if len(ordered) > 1 else 0
    aggregated = {
        key: value
        for key, value in first.items()
        if key
        not in {
            "trajectory",
            "nodewise_objective_trajectory",
            "nodewise_local_objective_trajectory",
            "nodewise_objective_gap_trajectory",
            "objective_trajectory",
            "objective_std_trajectory",
            "consensus_trajectory",
            "consensus_std_trajectory",
            "consensus_objective_trajectory",
            "final_emd_objective",
            "final_objective",
            "final_objective_std",
            "final_nodewise_objective_gap",
            "final_consensus_objective",
            "final_consensus_residual",
            "final_consensus_residual_std",
            "random_seed",
            "seed_index",
            "spectral_gap",
            "rho",
            "rho_power_L",
        }
    }
    aggregated["random_seeds"] = [int(item["random_seed"]) for item in ordered]
    aggregated["num_seeds"] = len(ordered)
    aggregated["spectral_gap"] = float(np.mean([item["spectral_gap"] for item in ordered]))
    aggregated["spectral_gap_std"] = float(np.std([item["spectral_gap"] for item in ordered], ddof=ddof))
    aggregated["rho"] = float(np.mean([item["rho"] for item in ordered]))
    aggregated["rho_std"] = float(np.std([item["rho"] for item in ordered], ddof=ddof))
    aggregated["rho_power_L"] = float(np.mean([item["rho_power_L"] for item in ordered]))
    aggregated["rho_power_L_std"] = float(np.std([item["rho_power_L"] for item in ordered], ddof=ddof))
    mean_objective = trajectories.mean(axis=0)
    std_objective = trajectories.std(axis=0, ddof=ddof)
    mean_consensus = consensus.mean(axis=0)
    std_consensus = consensus.std(axis=0, ddof=ddof)
    mean_local = local_objectives.mean(axis=0)
    std_local = local_objectives.std(axis=0, ddof=ddof)
    mean_consensus_objective = consensus_objectives.mean(axis=0)
    std_consensus_objective = consensus_objectives.std(axis=0, ddof=ddof)
    aggregated["reference_objective"] = float(reference_objectives.mean())
    aggregated["reference_objective_std"] = float(reference_objectives.std(ddof=ddof))
    aggregated["trajectory"] = {
        "rounds": list(first["trajectory"]["rounds"]),
        "objective_value_trajectory": mean_objective.tolist(),
        "objective_std_trajectory": std_objective.tolist(),
        "nodewise_objective_gap_trajectory": mean_objective.tolist(),
        "nodewise_objective_gap_std_trajectory": std_objective.tolist(),
        "nodewise_local_objective_trajectory": mean_local.tolist(),
        "nodewise_local_objective_std_trajectory": std_local.tolist(),
        "consensus_objective_trajectory": mean_consensus_objective.tolist(),
        "consensus_objective_std_trajectory": std_consensus_objective.tolist(),
        "distance_to_consensus_trajectory": mean_consensus.tolist(),
        "distance_to_consensus_std_trajectory": std_consensus.tolist(),
        "objective_error_band": "seed_standard_deviation",
        "objective_source": "sampled_nodewise_supports_against_sampled_global_eval_measures_minus_centralized_reference",
        "objective_metric": "nodewise_wb_objective_gap",
    }
    aggregated["nodewise_local_objective_trajectory"] = mean_local.tolist()
    aggregated["nodewise_local_objective_std_trajectory"] = std_local.tolist()
    aggregated["nodewise_objective_gap_trajectory"] = mean_objective.tolist()
    aggregated["nodewise_objective_gap_std_trajectory"] = std_objective.tolist()
    aggregated["objective_trajectory"] = mean_objective.tolist()
    aggregated["objective_std_trajectory"] = std_objective.tolist()
    aggregated["consensus_trajectory"] = mean_consensus.tolist()
    aggregated["consensus_std_trajectory"] = std_consensus.tolist()
    aggregated["consensus_objective_trajectory"] = mean_consensus_objective.tolist()
    aggregated["consensus_objective_std_trajectory"] = std_consensus_objective.tolist()
    aggregated["final_emd_objective"] = float(mean_objective[-1])
    aggregated["final_objective"] = float(mean_objective[-1])
    aggregated["final_objective_std"] = float(std_objective[-1])
    aggregated["final_nodewise_objective_gap"] = float(mean_objective[-1])
    aggregated["final_consensus_objective"] = float(mean_consensus_objective[-1])
    aggregated["final_consensus_objective_std"] = float(std_consensus_objective[-1])
    aggregated["final_consensus_residual"] = float(mean_consensus[-1])
    aggregated["final_consensus_residual_std"] = float(std_consensus[-1])
    aggregated["seed_runs"] = ordered
    return aggregated


def _ordered_group_runs(runs: list[dict[str, Any]], group: str) -> list[dict[str, Any]]:
    order = ABLATION_GROUPS[group]
    return sorted(runs, key=lambda item: order.index(item["changed_value"]))


def _legend_label(item: dict[str, Any]) -> str:
    group = str(item["ablation_group"])
    value = item["changed_value"]
    if group == "m":
        return f"m={int(value)}"
    if group == "L":
        return f"S={int(value)}"
    if group == "scale":
        agents = int(item["reported_agents"])
        return f"{_format_int(agents)} agents"
    if group == "sinkhorn_tau":
        return rf"$\tau={float(value):g}$"
    if group == "topology_density":
        return str(value).replace("_", " ")
    if group == "initialization":
        return str(value).replace("_", " ")
    return str(value)


def _add_zoom_inset(ax: plt.Axes, group_runs: list[dict[str, Any]], group: str) -> None:
    if group not in {"m", "L", "scale", "initialization"}:
        return
    x_min, x_max = 3.0, float(ROUNDS)
    inset = inset_axes(
        ax,
        width="54%",
        height="48%",
        loc="center right",
        bbox_to_anchor=(-0.01, -0.02, 0.99, 0.99),
        bbox_transform=ax.transAxes,
        borderpad=0.0,
    )
    zoom_values: list[float] = []
    for idx, item in enumerate(group_runs):
        x = np.asarray(item["trajectory"]["rounds"], dtype=np.float64)
        y = np.asarray(item["trajectory"]["objective_value_trajectory"], dtype=np.float64)
        y_std = np.asarray(item["trajectory"].get("objective_std_trajectory", np.zeros_like(y)), dtype=np.float64)
        mask = (x >= x_min) & (x <= x_max)
        zoom_values.extend((y[mask] - y_std[mask]).tolist())
        zoom_values.extend((y[mask] + y_std[mask]).tolist())
        color = STYLE_COLORS[idx % len(STYLE_COLORS)]
        marker = STYLE_MARKERS[idx % len(STYLE_MARKERS)]
        inset.plot(
            x,
            y,
            color=color,
            marker=marker,
            linestyle="-",
            linewidth=2.7,
            markersize=6.2,
            solid_capstyle="round",
        )
        inset.fill_between(x, y - y_std, y + y_std, color=color, alpha=0.15, linewidth=0)
    ymin = float(np.nanmin(zoom_values))
    ymax = float(np.nanmax(zoom_values))
    margin = max(1e-4, 0.10 * (ymax - ymin))
    inset.set_xlim(x_min, x_max)
    inset.set_ylim(ymin - margin, ymax + margin)
    inset.grid(True, color="#d7d7d7", linewidth=0.8, alpha=0.8)
    inset.tick_params(axis="both", labelsize=18, colors="#5f5f5f", width=1.05, length=3.4, pad=1.5)
    inset.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    inset.yaxis.get_offset_text().set_size(16)
    inset.yaxis.get_offset_text().set_color("#5f5f5f")
    for spine in inset.spines.values():
        spine.set_edgecolor("#9e9e9e")
        spine.set_linewidth(1.15)
    for connector in mark_inset(ax, inset, loc1=2, loc2=4, fc="none", ec="#8f8f8f", lw=1.15):
        connector.set_linestyle("--")


def _plot_ablation(runs: list[dict[str, Any]], output_dir: Path) -> tuple[Path, Path]:
    rc = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "mathtext.fontset": "dejavuserif",
        "axes.edgecolor": "#cfcfcf",
        "axes.linewidth": 1.5,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 3, figsize=(20.2, 11.1), constrained_layout=False)
        plt.subplots_adjust(left=0.09, right=0.985, bottom=0.12, top=0.95, wspace=0.22, hspace=0.36)
        for ax, group in zip(axes.ravel(), PANEL_ORDER, strict=True):
            group_runs = _ordered_group_runs([item for item in runs if item["ablation_group"] == group], group)
            for idx, item in enumerate(group_runs):
                x = item["trajectory"]["rounds"]
                y = np.asarray(item["trajectory"]["objective_value_trajectory"], dtype=np.float64)
                color = STYLE_COLORS[idx % len(STYLE_COLORS)]
                marker = STYLE_MARKERS[idx % len(STYLE_MARKERS)]
                linestyle = TOPOLOGY_LINESTYLES[idx % len(TOPOLOGY_LINESTYLES)] if group == "topology_density" else "-"
                y_std = np.asarray(item["trajectory"].get("objective_std_trajectory", np.zeros_like(y)), dtype=np.float64)
                ax.plot(
                    x,
                    y,
                    color=color,
                    marker=marker,
                    linestyle=linestyle,
                    linewidth=3.2,
                    markersize=9.0,
                    label=_legend_label(item),
                    solid_capstyle="round",
                    alpha=0.88 if group == "topology_density" else 1.0,
                )
                ax.fill_between(x, y - y_std, y + y_std, color=color, alpha=0.14, linewidth=0)
            ax.set_title(PANEL_TITLES[group], loc="left", fontsize=27, fontweight="bold", pad=8)
            ax.grid(True, color="#c9c9c9", linewidth=1.35, alpha=0.82)
            ax.tick_params(axis="both", labelsize=22, colors="#6f6f6f", width=1.2)
            ax.set_xlim(0, ROUNDS + 0.3)
            _add_zoom_inset(ax, group_runs, group)
            ax.legend(
                loc="upper right",
                fontsize=19,
                frameon=True,
                fancybox=True,
                framealpha=0.72,
                borderpad=0.25,
                labelspacing=0.18,
                handlelength=1.6,
                handletextpad=0.4,
            )
        fig.text(0.52, 0.045, "Round", ha="center", va="center", fontsize=42, fontweight="bold")
        fig.text(0.026, 0.52, "WB Gap ↓", ha="center", va="center", rotation="vertical", fontsize=40)
        png_path = output_dir / "hyperparameter_sensitivity_ablation.png"
        pdf_path = output_dir / "hyperparameter_sensitivity_ablation.pdf"
        fig.savefig(png_path, dpi=300)
        fig.savefig(pdf_path)
        plt.close(fig)
    return png_path, pdf_path


def _write_table(output_dir: Path) -> Path:
    path = output_dir / "er_network_scale_hyperparameters.tex"
    path.write_text(
        r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.15}
\caption{\textbf{Network-size hyperparameter-sensitivity configuration.}
All non-size ablations use the large Erd\H{o}s--R\'enyi graph by default; panel C varies the number of agents across small, medium, and large graphs.}
\label{tab:app_er_network_scale_hyperparams}
\begin{tabularx}{\textwidth}{@{}p{0.20\textwidth} c p{0.15\textwidth} p{0.24\textwidth} X@{}}
\toprule
\textbf{Parameter} & \textbf{Symbol} & \textbf{Default} & \textbf{Variation values} & \textbf{Description} \\
\midrule
Dataset & -- & Synthetic lines & Fixed & Two-dimensional line-measure benchmark. \\
\rowcolor{gray!8}
Number of agents & $n$ & $1{,}024$ & $8,256,1{,}024$ & Network-size panel; every listed agent participates in the OT/gossip computation. \\
Active agents & -- & $1{,}024$ & $8,256,1{,}024$ & Agents evaluated by the current OT runner; no sampled proxy is used. \\
\rowcolor{gray!8}
Scale-dependent line family & -- & \makecell[l]{slope 0.60, sep. 0.28,\\noise 0.008} & \makecell[l]{small: 0.20/0.10/0.003,\\medium: 0.35/0.18/0.005,\\large: 0.60/0.28/0.008} & Slope, cross-line separation, and sampling noise vary with graph scale in panel C; other panels use the large-graph family. \\
\rowcolor{gray!8}
Default topology & -- & ER random graph & Fixed outside topology panel & Default communication graph for support-size, gossip-step, interpolation, Sinkhorn, and initialization panels. \\
Topology panel & -- & ER random graph & star, ring, grid, ER, exponential, fully connected & Original topology ablation restored under each scale condition. \\
\rowcolor{gray!8}
Ambient dimension & $d$ & 2 & Fixed & Local measures lie in $[0,1]^2$. \\
Training support size & $N_i^{\mathrm{train}}$ & 5 & Fixed & Support points per local training measure. \\
\rowcolor{gray!8}
Evaluation support size & $N_i^{\mathrm{eval}}$ & 7 & Fixed & Support points per local evaluation measure. \\
\rowcolor{gray!8}
Number of random seeds & -- & 5 & Fixed & Independent seeds used for local samples, random graph construction, and random initialization; curves show the seed mean and shaded bands show one seed standard deviation. \\
\rowcolor{gray!8}
Objective estimator & -- & \makecell[l]{16 agents,\\16 measures} & Fixed & Node-wise global WB objective is estimated from sampled agent supports and sampled evaluation measures for medium/large graphs; the small graph uses all 8 agents. \\
Free support size & $m$ & 4 & $5,50,500,5{,}000$ & Shared atom budget varied in the support-size panel. \\
\rowcolor{gray!8}
Optimization rounds & $R$ & 6 & Fixed & Communication-round horizon for every run. \\
Zoom inset window & -- & rounds $3$--$6$ & Panels A--C and F & Visual magnification only; the insets use the same WB Gap curves as the main axes. \\
\rowcolor{gray!8}
Gossip steps & $L$ & 1 & $1,2,4$ & Number of graph gossip steps per optimization round. \\
Interpolation parameter & $\eta$ & 0.5 & Fixed & Step size of the local interpolation update. \\
\rowcolor{gray!8}
Sinkhorn regularization & $\tau$ & 0.05 & $1.0,0.1,0.01$ & Sinkhorn panel uses Sinkhorn solver; other panels use EMD. \\
Initialization & -- & coarse grid & coarse grid, jittered grid, random & Shared initial support initializer. \\
\rowcolor{gray!8}
Reported metric & -- & WB Gap & Fixed & Average objective of node-local barycenter estimates against global evaluation measures minus a centralized interpolation reference; lower is better. \\
\bottomrule
\end{tabularx}
\end{table}
""",
        encoding="utf-8",
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ER-graph hyperparameter sensitivity with network size as one panel.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--num-seeds", type=int, default=DEFAULT_NUM_SEEDS)
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures/table from an existing metrics JSON.")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "er_network_scale_hyperparameter_ablation_metrics.json"
    run_started_at = datetime.now(timezone.utc).isoformat()
    previous_run_metadata: dict[str, Any] | None = None
    if args.plot_only:
        manifest = json.loads(metrics_path.read_text(encoding="utf-8"))
        previous_run_metadata = manifest.get("run_metadata")
        runs = list(manifest["runs"])
        seed_runs = list(manifest.get("individual_seed_runs", []))
    else:
        random_seeds = [SEED + seed_index for seed_index in range(max(1, int(args.num_seeds)))]
        default_scale = next(scale for scale in SCALES if scale["key"] == "large")
        tasks: list[tuple[dict[str, Any], str, Any, int, int]] = []
        for group in PANEL_ORDER:
            if group == "scale":
                for scale in SCALES:
                    for seed_index, random_seed in enumerate(random_seeds):
                        tasks.append((scale, group, scale["key"], random_seed, seed_index))
            else:
                for value in ABLATION_GROUPS[group]:
                    for seed_index, random_seed in enumerate(random_seeds):
                        tasks.append((default_scale, group, value, random_seed, seed_index))
        seed_runs: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            futures = [pool.submit(_task, task) for task in tasks]
            for future in as_completed(futures):
                seed_runs.append(future.result())
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for item in seed_runs:
            key = (str(item["scale"]), str(item["ablation_group"]), str(item["changed_value"]))
            grouped.setdefault(key, []).append(item)
        runs = [_aggregate_seed_runs(items) for items in grouped.values()]
        runs.sort(key=lambda item: (str(item["scale"]), PANEL_ORDER.index(str(item["ablation_group"])), str(item["changed_value"])))
        seed_runs.sort(
            key=lambda item: (
                str(item["scale"]),
                PANEL_ORDER.index(str(item["ablation_group"])),
                str(item["changed_value"]),
                int(item["seed_index"]),
            )
        )

    outputs: dict[str, str] = {}
    png_path, pdf_path = _plot_ablation(runs, output_dir)
    outputs["figure_png"] = str(png_path.relative_to(PROJECT_ROOT))
    outputs["figure_pdf"] = str(pdf_path.relative_to(PROJECT_ROOT))
    table_path = _write_table(output_dir)
    outputs["hyperparameter_table"] = str(table_path.relative_to(PROJECT_ROOT))

    manifest = {
        "experiment": "er_network_size_panel_hyperparameter_sensitivity_ablation",
        "ablation_groups": ABLATION_GROUPS,
        "scales": SCALES,
        "runs": runs,
        "individual_seed_runs": seed_runs,
        "outputs": outputs,
        "notes": {
            "scale_role": "Network size is varied only in panel C; the other ablation panels use the large 1,024-agent ER graph by default.",
            "large_scale_execution": "large scale is run as a full 1,024-agent graph with every listed agent carrying data and participating in gossip; no sampled proxy is used.",
            "topology_panel": "The topology panel compares graph families on the large 1,024-agent setting; non-topology panels use the ER default graph.",
            "error_bands": "Curves show the mean over independent random seeds; shaded bands show one standard deviation across seeds.",
        },
        "run_metadata": previous_run_metadata if args.plot_only and previous_run_metadata is not None else {
            "started_at_utc": run_started_at,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "plot_only": bool(args.plot_only),
            "workers": int(args.workers),
            "num_seeds": max(1, int(args.num_seeds)),
            "random_seeds": [SEED + seed_index for seed_index in range(max(1, int(args.num_seeds)))],
        },
    }
    metrics_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"metrics": str(metrics_path.relative_to(PROJECT_ROOT)), "outputs": outputs}, indent=2))


if __name__ == "__main__":
    main()
