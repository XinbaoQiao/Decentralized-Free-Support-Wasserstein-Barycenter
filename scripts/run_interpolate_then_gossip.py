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

from decentralized_wb.distributions import DiscreteMeasure  # noqa: E402
from decentralized_wb.graph import build_graph_topology  # noqa: E402
from decentralized_wb.mixing import build_mixing_matrix, check_mixing_matrix  # noqa: E402
from decentralized_wb.runner import InterpolateThenGossipRunner  # noqa: E402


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


def _make_synthetic_measures(
    *,
    seed: int,
    num_nodes: int,
    local_measure_size: int,
    dimension: int,
) -> list[DiscreteMeasure]:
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
    algorithm_variant = str(algorithm_cfg.get("variant", "interpolate_then_gossip"))

    measures = _make_synthetic_measures(
        seed=seed,
        num_nodes=num_nodes,
        local_measure_size=local_measure_size,
        dimension=dimension,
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
        gossip_steps=int(mixing_cfg.get("gossip_steps", 1)),
        rounds=rounds,
        eta=float(eta_cfg.get("value", 0.5)),
        mixing_method=str(mixing_cfg.get("method", "metropolis")),
        solver=str(ot_cfg.get("solver", "emd")),
        sinkhorn_reg=float(ot_cfg.get("sinkhorn_reg", 1e-2)),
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
            "num_support": num_support,
            "rounds": rounds,
            "eta_schedule": str(eta_cfg.get("schedule", "constant")),
            "eta": float(eta_cfg.get("value", 0.5)),
            "topology": str(graph_cfg.get("topology", "ring")),
            "gossip_steps": int(mixing_cfg.get("gossip_steps", 1)),
            "ot_solver": str(ot_cfg.get("solver", "emd")),
        },
        "mixing_diagnostics": check_mixing_matrix(mixing, adjacency=adjacency),
        "round_metrics": [
            {"round": item.round_idx, "algorithm_variant": item.algorithm_variant, "eta": item.eta, **item.metrics}
            for item in result.history
        ],
        "final_round": result.final_state.round_idx,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
