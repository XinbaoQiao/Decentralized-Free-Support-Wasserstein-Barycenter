from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.continuous import ContinuousMeasure, Exponential1D, Gaussian1D, Uniform1D  # noqa: E402
from decentralized_wb.distributions import DiscreteMeasure  # noqa: E402
from decentralized_wb.graph import build_graph_topology  # noqa: E402
from decentralized_wb.mixing import build_mixing_matrix, check_mixing_matrix  # noqa: E402
from decentralized_wb.runner import (  # noqa: E402
    InterpolateThenGossipRunner,
    build_gossip_steps_schedule,
)


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError("config must be a YAML mapping")
    return payload


def _grid_shape(value: Any) -> tuple[int, int] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("graph.grid_shape must be null or a two-item sequence")
    return int(value[0]), int(value[1])


def _measure_family(measure_cfg: dict[str, Any]) -> str:
    family = str(measure_cfg.get("family", "discrete_synthetic")).strip().lower().replace("-", "_")
    if family == "discrete":
        return "discrete_synthetic"
    return family


def _graph_diagnostics(adjacency: np.ndarray) -> dict[str, int | float]:
    graph = np.asarray(adjacency, dtype=np.float64)
    if graph.ndim != 2 or graph.shape[0] != graph.shape[1]:
        raise ValueError(f"adjacency must be square, got {graph.shape}")
    n = int(graph.shape[0])
    degrees = np.sum(graph > 0.0, axis=1)
    edge_count = int(np.count_nonzero(np.triu(graph > 0.0, k=1)))
    possible_edges = n * (n - 1) // 2
    density = 0.0 if possible_edges == 0 else float(edge_count) / float(possible_edges)
    return {
        "num_edges": edge_count,
        "min_degree": int(degrees.min()) if n else 0,
        "mean_degree": float(degrees.mean()) if n else 0.0,
        "max_degree": int(degrees.max()) if n else 0,
        "density": density,
    }


def _make_synthetic_measures(
    *,
    seed: int,
    num_nodes: int,
    local_measure_size: int,
    dimension: int,
    measure_cfg: dict[str, Any] | None = None,
) -> list[DiscreteMeasure | ContinuousMeasure]:
    measure_cfg = dict(measure_cfg or {})
    family = _measure_family(measure_cfg)
    if family != "discrete_synthetic":
        if int(dimension) != 1:
            raise ValueError(f"continuous measure family {family!r} requires dimension: 1")
        location_step = float(measure_cfg.get("location_step", 0.75))
        centers = [
            (float(node_id) - 0.5 * float(int(num_nodes) - 1)) * location_step
            for node_id in range(int(num_nodes))
        ]
        if family == "uniform_1d":
            width = float(measure_cfg.get("width", 1.0))
            if not width > 0.0:
                raise ValueError("measure.width must be positive for uniform_1d")
            return [Uniform1D(center - 0.5 * width, center + 0.5 * width) for center in centers]
        if family == "gaussian_1d":
            std = float(measure_cfg.get("std", 0.5))
            return [Gaussian1D(mean=center, std=std) for center in centers]
        if family == "exponential_1d":
            rate = float(measure_cfg.get("rate", 1.0))
            return [Exponential1D(loc=center, rate=rate) for center in centers]
        raise ValueError(f"unsupported measure.family: {family}")

    rng = np.random.default_rng(int(seed) + 17)
    measures: list[DiscreteMeasure] = []
    for node_id in range(int(num_nodes)):
        direction = rng.normal(size=(int(dimension),))
        direction = direction / (np.linalg.norm(direction) + 1e-12)
        center = float(node_id) * 0.75 * direction
        support = center + 0.25 * rng.normal(size=(int(local_measure_size), int(dimension)))
        weights = np.full((int(local_measure_size),), 1.0 / float(local_measure_size))
        measures.append(DiscreteMeasure(support=support, weights=weights))
    return measures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a synchronous decentralized barycenter variant on synthetic measures.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "interpolate_then_gossip.yaml",
    )
    args = parser.parse_args()
    config = _load_config(args.config)

    seed = int(config["seed"])
    num_nodes = int(config["num_nodes"])
    dimension = int(config["dimension"])
    num_support = int(config["num_support"])
    local_measure_size = int(config["local_measure_size"])
    rounds = int(config["rounds"])
    graph_cfg = dict(config.get("graph", {}))
    mixing_cfg = dict(config.get("mixing", {}))
    eta_cfg = dict(config.get("eta", {}))
    init_cfg = dict(config.get("support_init", {}))
    ot_cfg = dict(config.get("ot", {}))
    algorithm_cfg = dict(config.get("algorithm", {}))
    measure_cfg = dict(config.get("measure", {}))
    measure_family = _measure_family(measure_cfg)
    algorithm_variant = str(algorithm_cfg.get("variant", "interpolate_then_gossip"))
    ot_solver = str(ot_cfg.get("solver", "emd"))
    sinkhorn_reg = float(ot_cfg.get("sinkhorn_reg", 5e-2))
    gossip_steps = int(mixing_cfg.get("gossip_steps", 3))
    gossip_schedule_cfg = mixing_cfg.get("gossip_schedule", {})
    if isinstance(gossip_schedule_cfg, str):
        gossip_schedule_name = gossip_schedule_cfg
    else:
        gossip_schedule_name = str(dict(gossip_schedule_cfg).get("name", "constant"))
    gossip_steps_schedule = build_gossip_steps_schedule(
        gossip_schedule_name,
        fixed_steps=gossip_steps,
    )

    measures = _make_synthetic_measures(
        seed=seed,
        num_nodes=num_nodes,
        local_measure_size=local_measure_size,
        dimension=dimension,
        measure_cfg=measure_cfg,
    )
    adjacency = build_graph_topology(
        num_nodes,
        str(graph_cfg.get("topology", "ring")),
        grid_shape=_grid_shape(graph_cfg.get("grid_shape")),
        edge_prob=graph_cfg.get("edge_prob"),
        seed=seed,
    )
    mixing = build_mixing_matrix(adjacency, method=str(mixing_cfg.get("method", "metropolis")))
    runner = InterpolateThenGossipRunner.from_config(
        measures=measures,
        num_support=num_support,
        dimension=dimension,
        seed=seed,
        topology=str(graph_cfg.get("topology", "ring")),
        grid_shape=_grid_shape(graph_cfg.get("grid_shape")),
        edge_prob=graph_cfg.get("edge_prob"),
        gossip_steps=gossip_steps,
        rounds=rounds,
        gossip_steps_schedule=gossip_steps_schedule,
        eta=float(eta_cfg.get("value", 0.9)),
        mixing_method=str(mixing_cfg.get("method", "metropolis")),
        solver=ot_solver,
        sinkhorn_reg=sinkhorn_reg,
        support_init_method=str(init_cfg.get("method", "random")),
        algorithm_variant=algorithm_variant,
    )
    result = runner.run()
    payload = {
        "config": {
            "seed": seed,
            "algorithm_variant": runner.algorithm_variant,
            "num_nodes": num_nodes,
            "dimension": dimension,
            "measure_family": measure_family,
            "num_support": num_support,
            "rounds": rounds,
            "eta_schedule": str(eta_cfg.get("schedule", "constant")),
            "eta": float(eta_cfg.get("value", 0.9)),
            "topology": str(graph_cfg.get("topology", "ring")),
            "gossip_steps": gossip_steps,
            "gossip_schedule": gossip_schedule_name,
            "ot_solver": ot_solver,
            "sinkhorn_reg": sinkhorn_reg,
        },
        "mixing_diagnostics": check_mixing_matrix(mixing, adjacency=adjacency),
        "graph_diagnostics": _graph_diagnostics(adjacency),
        "round_metrics": [
            {
                "round": item.round_idx,
                "algorithm_variant": item.algorithm_variant,
                "eta": item.eta,
                "gossip_steps": item.gossip_steps,
                **item.metrics,
            }
            for item in result.history
        ],
        "final_round": result.final_state.round_idx,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
