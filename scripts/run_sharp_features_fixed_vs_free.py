from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import ot
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.distributions import DiscreteMeasure, normalize_weights  # noqa: E402
from decentralized_wb.agent_parallel import ordered_agent_map  # noqa: E402
from decentralized_wb.fixed_support import FixedSupportDecentralizedWBRunner  # noqa: E402
from decentralized_wb.graph import build_graph_topology  # noqa: E402
from decentralized_wb.metrics import consensus_residual as support_consensus_residual  # noqa: E402
from decentralized_wb.mixing import build_mixing_matrix, check_mixing_matrix  # noqa: E402
from decentralized_wb.runner import InterpolateThenGossipRunner  # noqa: E402
from decentralized_wb.synthetic_sharp_features import (  # noqa: E402
    SharpFeatureDataset,
    communication_metrics as sharp_communication_metrics,
    computation_metrics as sharp_computation_metrics,
    controlled_parallel_line_metrics,
    effective_support_metrics,
    fitted_line_metrics,
    make_claici_random_lines_dataset,
    make_controlled_parallel_lines_dataset,
    make_paper_style_random_ellipses_dataset,
    mobility_metrics,
    pca_metrics,
)


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("config must be a YAML mapping")
    return payload


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(_jsonable(payload), sort_keys=False), encoding="utf-8")


def _apply_override(config: dict[str, Any], override: str) -> None:
    if "=" not in override:
        raise ValueError(f"override must have form key=value, got {override!r}")
    key, value_text = override.split("=", 1)
    parts = [part for part in key.strip().split(".") if part]
    if not parts:
        raise ValueError(f"override key is empty in {override!r}")
    value = yaml.safe_load(value_text)
    cursor: dict[str, Any] = config
    for part in parts[:-1]:
        current = cursor.get(part)
        if current is None:
            current = {}
            cursor[part] = current
        if not isinstance(current, dict):
            raise ValueError(f"override path {key!r} crosses non-mapping key {part!r}")
        cursor = current
    cursor[parts[-1]] = value


def _grid_shape(value: Any, *, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a two-item sequence")
    rows, cols = int(value[0]), int(value[1])
    if rows <= 0 or cols <= 0:
        raise ValueError(f"{name} entries must be positive")
    return rows, cols


def _optional_grid_shape(value: Any, *, name: str) -> tuple[int, int] | None:
    if value is None:
        return None
    return _grid_shape(value, name=name)


def _domain_bounds(value: Any, *, dimension: int = 2) -> tuple[np.ndarray, np.ndarray, dict[str, list[float]]]:
    if isinstance(value, dict):
        low = np.asarray(value.get("low"), dtype=np.float64)
        high = np.asarray(value.get("high"), dtype=np.float64)
    else:
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (2, int(dimension)):
            raise ValueError(f"domain must have shape [2, {dimension}], got {array.shape}")
        low = array[0]
        high = array[1]
    if low.shape != (int(dimension),) or high.shape != (int(dimension),):
        raise ValueError(f"domain low/high must have dimension {dimension}")
    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
        raise ValueError("domain bounds must be finite")
    if np.any(high <= low):
        raise ValueError("domain high bounds must be strictly greater than low bounds")
    metadata = {"low": low.astype(float).tolist(), "high": high.astype(float).tolist()}
    return low, high, metadata


def _regular_grid_support(domain: dict[str, Any], grid_shape: tuple[int, int]) -> np.ndarray:
    low, high, _ = _domain_bounds(domain, dimension=2)
    rows, cols = grid_shape
    xs = np.linspace(float(low[0]), float(high[0]), int(cols), dtype=np.float64)
    ys = np.linspace(float(low[1]), float(high[1]), int(rows), dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float64, copy=False)


def _coarse_grid_support(num_atoms: int, domain: dict[str, Any]) -> np.ndarray:
    count = int(num_atoms)
    if count <= 0:
        raise ValueError("free.num_atoms must be positive")
    low, high, _ = _domain_bounds(domain, dimension=2)
    side = int(np.ceil(np.sqrt(float(count))))
    xs = np.linspace(float(low[0]), float(high[0]), side, dtype=np.float64)
    ys = np.linspace(float(low[1]), float(high[1]), side, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    center = 0.5 * (low + high)
    order = np.argsort(np.sum(np.square(points - center[None, :]), axis=1))
    return points[order[:count]].astype(np.float64, copy=True)


def _random_support(num_atoms: int, domain: dict[str, Any], *, seed: int) -> np.ndarray:
    low, high, _ = _domain_bounds(domain, dimension=2)
    rng = np.random.default_rng(int(seed))
    return rng.uniform(low, high, size=(int(num_atoms), 2)).astype(np.float64, copy=False)


def _initial_free_support(config: dict[str, Any], domain: dict[str, Any]) -> np.ndarray:
    free_cfg = config["free"]
    return _initial_support_from_method(
        num_atoms=int(free_cfg["num_atoms"]),
        domain=domain,
        init_cfg=free_cfg["initialization"],
    )


def _initial_support_from_method(
    *,
    num_atoms: int,
    domain: dict[str, Any],
    init_cfg: dict[str, Any],
) -> np.ndarray:
    method = str(init_cfg.get("method", "coarse_grid")).lower().strip()
    if method == "coarse_grid":
        support = _coarse_grid_support(num_atoms, domain)
    elif method == "random":
        support = _random_support(num_atoms, domain, seed=int(init_cfg["seed"]))
    else:
        raise ValueError("initialization.method must be coarse_grid or random")
    jitter = float(init_cfg.get("jitter", 0.0))
    if jitter > 0.0:
        low, high, _ = _domain_bounds(domain, dimension=2)
        rng = np.random.default_rng(int(init_cfg["seed"]))
        support = support + rng.normal(0.0, jitter, size=support.shape)
        support = np.clip(support, low[None, :], high[None, :])
    return support


def _normalize_initialization(value: Any, *, seed: int) -> dict[str, Any]:
    if isinstance(value, str):
        init = {"method": value}
    elif isinstance(value, dict):
        init = dict(value)
    elif value is None:
        init = {}
    else:
        raise ValueError("free.initialization must be a mapping or method string")
    init.setdefault("method", "coarse_grid")
    init.setdefault("seed", int(seed))
    init.setdefault("jitter", 0.0)
    return init


def _centralized_mixing(num_agents: int, *, mixing_method: str) -> tuple[np.ndarray, np.ndarray]:
    adjacency = build_graph_topology(int(num_agents), "complete")
    mixing = build_mixing_matrix(adjacency, method=str(mixing_method))
    return adjacency, mixing


_FIXED_STAGE_INITIALIZATIONS = frozenset({"uniform", "previous_consensus", "previous_node"})


def _resolve_fixed_optimization_stages(
    value: Any,
    *,
    total_rounds: int,
    default_step_size: float,
) -> list[dict[str, Any]]:
    if value is None:
        value = [
            {
                "rounds": int(total_rounds),
                "step_size": float(default_step_size),
                "initial_weights_source": "uniform",
            }
        ]
    if not isinstance(value, list) or not value:
        raise ValueError("fixed.optimization_stages must be a non-empty list")

    resolved: list[dict[str, Any]] = []
    resolved_rounds = 0
    for stage_idx, raw_stage in enumerate(value):
        if not isinstance(raw_stage, dict):
            raise ValueError(f"fixed.optimization_stages[{stage_idx}] must be a mapping")
        rounds = int(raw_stage.get("rounds", 0))
        step_size = float(raw_stage.get("step_size", default_step_size))
        source = str(raw_stage.get("initial_weights_source", "uniform")).strip().lower()
        if rounds <= 0:
            raise ValueError(f"fixed.optimization_stages[{stage_idx}].rounds must be positive")
        if not np.isfinite(step_size) or step_size <= 0.0:
            raise ValueError(f"fixed.optimization_stages[{stage_idx}].step_size must be positive and finite")
        if source not in _FIXED_STAGE_INITIALIZATIONS:
            allowed = ", ".join(sorted(_FIXED_STAGE_INITIALIZATIONS))
            raise ValueError(
                f"fixed.optimization_stages[{stage_idx}].initial_weights_source must be one of: {allowed}"
            )
        if stage_idx == 0 and source != "uniform":
            raise ValueError("fixed.optimization_stages[0] must start from uniform weights")
        resolved.append(
            {
                "rounds": rounds,
                "step_size": step_size,
                "initial_weights_source": source,
            }
        )
        resolved_rounds += rounds

    if resolved_rounds != int(total_rounds):
        raise ValueError(
            "sum(fixed.optimization_stages[*].rounds) must equal fixed.rounds "
            f"({resolved_rounds} != {int(total_rounds)})"
        )
    return resolved


def _resolve_config(raw_config: dict[str, Any]) -> dict[str, Any]:
    config = deepcopy(raw_config)
    seed = int(config.get("seed", 3407))
    config["seed"] = seed
    config.setdefault("output_dir", "outputs/sharp_features_fixed_vs_free")
    config.setdefault("claim_tier", "proxy_diagnostic")

    line = dict(config.get("line", {}))
    line.setdefault("mode", "claici_random_lines")
    line.setdefault("num_agents", 4)
    line.setdefault("dimension", 2)
    line.setdefault("local_support_size_train", 32)
    line.setdefault("local_support_size_eval", 128)
    line.setdefault("data_seed", seed)
    line.setdefault("train_sample_seed", seed + 1)
    line.setdefault("eval_sample_seed", seed + 2)
    line.setdefault("experiment_name", "sharp_features_fixed_vs_free")
    line.setdefault("domain", [[0.0, 0.0], [1.0, 1.0]])
    line.setdefault("endpoint_min_separation", 1e-9)
    line.setdefault("endpoint_sampler", "independent_uniform")
    line.setdefault("direction_alignment_min", None)
    line.setdefault("max_endpoint_resampling_attempts", 1)
    line.setdefault("line_length", 1.0)
    line.setdefault("line_separation", 0.18)
    line.setdefault("noise_std", 0.005)
    config["line"] = line

    ellipse = dict(config.get("ellipse", {}))
    ellipse.setdefault("enabled", False)
    ellipse.setdefault("axis_fraction_range", [0.08, 0.22])
    ellipse.setdefault("center_margin_fraction", 0.25)
    config["ellipse"] = ellipse

    graph = dict(config.get("graph", {}))
    graph.setdefault("topology", "ring")
    graph.setdefault("grid_shape", None)
    graph.setdefault("edge_prob", None)
    graph.setdefault("seed", seed + 3)
    config["graph"] = graph

    mixing = dict(config.get("mixing", {}))
    mixing.setdefault("method", "metropolis")
    mixing.setdefault("gossip_steps", 1)
    config["mixing"] = mixing

    fixed = dict(config.get("fixed", {}))
    fixed.setdefault("grid_shape", [64, 64])
    fixed.setdefault("rounds", 10)
    fixed.setdefault("optimizer", "exponentiated_gradient")
    fixed.setdefault("step_size", 0.05)
    fixed.setdefault("require_emd_dual", True)
    fixed.setdefault("allow_debug_fallback", False)
    fixed.setdefault("min_weight", 1e-300)
    fixed.setdefault("emd_num_iter_max", 1_000_000)
    fixed.setdefault("emd_num_threads", 1)
    fixed["optimization_stages"] = _resolve_fixed_optimization_stages(
        fixed.get("optimization_stages"),
        total_rounds=int(fixed["rounds"]),
        default_step_size=float(fixed["step_size"]),
    )
    config["fixed"] = fixed

    free = dict(config.get("free", {}))
    free.setdefault("rounds", 10)
    free.setdefault("num_atoms", 64)
    free.setdefault("eta", 0.8)
    free.setdefault("solver", "emd")
    free.setdefault("sinkhorn_reg", 0.05)
    free.setdefault("algorithm_variant", "interpolate_then_gossip")
    free["initialization"] = _normalize_initialization(free.get("initialization"), seed=seed + 4)
    config["free"] = free

    centralized = dict(config.get("centralized", {}))
    centralized.setdefault("enabled", True)
    centralized.setdefault("rounds", int(free["rounds"]))
    centralized.setdefault("num_atoms", int(free["num_atoms"]))
    centralized.setdefault("eta", float(free["eta"]))
    centralized.setdefault("solver", str(free["solver"]))
    centralized.setdefault("sinkhorn_reg", float(free["sinkhorn_reg"]))
    centralized.setdefault("algorithm_variant", str(free["algorithm_variant"]))
    centralized.setdefault("gossip_steps", 1)
    centralized.setdefault("mixing_method", str(config.get("mixing", {}).get("method", "metropolis")))
    centralized["initialization"] = _normalize_initialization(
        centralized.get("initialization", free["initialization"]),
        seed=seed + 5,
    )
    config["centralized"] = centralized

    evaluation = dict(config.get("evaluation", {}))
    evaluation.setdefault("objective_solver", "emd2")
    evaluation.setdefault("sinkhorn_reg", free["sinkhorn_reg"])
    evaluation.setdefault("compute_sinkhorn_objective", False)
    evaluation.setdefault("emd_num_iter_max", 1_000_000)
    evaluation.setdefault("emd_num_threads", 1)
    evaluation.setdefault("marginal_tol", 1e-6)
    config["evaluation"] = evaluation

    execution = dict(config.get("execution", {}))
    execution.setdefault("num_workers", 1)
    execution.setdefault("ot_num_threads", int(fixed["emd_num_threads"]))
    execution.setdefault("compute_gossip_equivalence", True)
    execution["num_workers"] = int(execution["num_workers"])
    execution["ot_num_threads"] = int(execution["ot_num_threads"])
    execution["compute_gossip_equivalence"] = bool(execution["compute_gossip_equivalence"])
    if execution["num_workers"] <= 0:
        raise ValueError("execution.num_workers must be positive")
    if execution["ot_num_threads"] <= 0:
        raise ValueError("execution.ot_num_threads must be positive")
    if execution["num_workers"] > 1 and execution["ot_num_threads"] != 1:
        raise ValueError("parallel agent-local OT requires execution.ot_num_threads=1")
    fixed["emd_num_threads"] = int(execution["ot_num_threads"])
    evaluation["emd_num_threads"] = int(execution["ot_num_threads"])
    config["execution"] = execution

    visualization = dict(config.get("visualization", {}))
    visualization.setdefault("overlay_mass", 0.95)
    visualization.setdefault("cmap", "Reds")
    visualization.setdefault("result_color", "#ff1f1f")
    visualization.setdefault("source_line_color", "#111827")
    visualization.setdefault("source_line_max_count", 10)
    visualization["source_line_max_count"] = int(visualization["source_line_max_count"])
    if visualization["source_line_max_count"] <= 0:
        raise ValueError("visualization.source_line_max_count must be positive")
    visualization.setdefault("source_line_selection", "first")
    visualization["source_line_selection"] = str(visualization["source_line_selection"]).strip().lower()
    if visualization["source_line_selection"] != "first":
        raise ValueError("visualization.source_line_selection must be first")
    visualization.setdefault("atom_size", 20)
    visualization.setdefault("fixed_density_floor_percentile", 80.0)
    fixed_overlay = dict(visualization.get("fixed_overlay", {}))
    fixed_overlay.setdefault("enabled", False)
    fixed_overlay.setdefault("max_points", 400)
    fixed_overlay.setdefault("alpha", 0.45)
    visualization["fixed_overlay"] = fixed_overlay
    visualization.setdefault("arrows", {"enabled": True, "max_atoms": 80})
    arrows = dict(visualization.get("arrows", {}))
    arrows.setdefault("enabled", True)
    arrows.setdefault("max_atoms", 80)
    visualization["arrows"] = arrows
    display_rounds = dict(visualization.get("display_rounds", {}))
    display_rounds.setdefault("fixed", int(fixed["rounds"]))
    display_rounds.setdefault("free", int(free["rounds"]))
    display_rounds.setdefault("centralized", int(centralized["rounds"]))
    for method, total_rounds in (
        ("fixed", int(fixed["rounds"])),
        ("free", int(free["rounds"])),
        ("centralized", int(centralized["rounds"])),
    ):
        display_rounds[method] = int(display_rounds[method])
        if not 0 <= display_rounds[method] <= total_rounds:
            raise ValueError(f"visualization.display_rounds.{method} must be between 0 and {total_rounds}")
    if display_rounds["fixed"] != int(fixed["rounds"]):
        raise ValueError("fixed-support rendering currently requires visualization.display_rounds.fixed=fixed.rounds")
    visualization["display_rounds"] = display_rounds
    config["visualization"] = visualization
    return config


def _build_dataset(config: dict[str, Any]) -> SharpFeatureDataset:
    line = config["line"]
    common = {
        "num_agents": int(line["num_agents"]),
        "dimension": int(line["dimension"]),
        "local_support_size_train": int(line["local_support_size_train"]),
        "local_support_size_eval": int(line["local_support_size_eval"]),
        "data_seed": int(line["data_seed"]),
        "train_sample_seed": int(line["train_sample_seed"]),
        "eval_sample_seed": int(line["eval_sample_seed"]),
        "experiment_name": str(line["experiment_name"]),
    }
    mode = str(line["mode"]).lower().strip()
    if bool(config.get("ellipse", {}).get("enabled", False)) or mode == "paper_style_random_ellipses":
        ellipse = config["ellipse"]
        return make_paper_style_random_ellipses_dataset(
            **common,
            domain=line["domain"],
            axis_fraction_range=tuple(ellipse["axis_fraction_range"]),
            center_margin_fraction=float(ellipse["center_margin_fraction"]),
        )
    if mode == "claici_random_lines":
        return make_claici_random_lines_dataset(
            **common,
            domain=line["domain"],
            endpoint_min_separation=float(line["endpoint_min_separation"]),
            endpoint_sampler=str(line["endpoint_sampler"]),
            direction_alignment_min=line["direction_alignment_min"],
            max_endpoint_resampling_attempts=int(line["max_endpoint_resampling_attempts"]),
        )
    if mode == "controlled_parallel_lines":
        return make_controlled_parallel_lines_dataset(
            **common,
            mode=mode,
            line_length=float(line["line_length"]),
            line_separation=float(line["line_separation"]),
            noise_std=float(line["noise_std"]),
        )
    raise ValueError("line.mode must be claici_random_lines, controlled_parallel_lines, or paper_style_random_ellipses")


def _domain_for_grid(config: dict[str, Any], dataset: SharpFeatureDataset) -> dict[str, list[float]]:
    domain_source = config.get("fixed", {}).get("domain", config["line"].get("domain", dataset.metadata["domain"]))
    _, _, domain = _domain_bounds(domain_source, dimension=2)
    return domain


def _directed_message_count(mixing_matrix: np.ndarray) -> int:
    mixing = np.asarray(mixing_matrix, dtype=np.float64)
    off_diagonal = (mixing > 0.0) & ~np.eye(mixing.shape[0], dtype=bool)
    return int(np.count_nonzero(off_diagonal))


def _communication_payload(
    mixing_matrix: np.ndarray,
    *,
    gossip_steps: int,
    rounds: int,
    payload_dim: int,
) -> dict[str, int]:
    directed_per_gossip = _directed_message_count(mixing_matrix)
    total_directed = int(directed_per_gossip * int(gossip_steps) * int(rounds))
    payload = sharp_communication_metrics(payload_dim=int(payload_dim), directed_messages=total_directed)
    payload.update(
        {
            "num_directed_messages_per_gossip": int(directed_per_gossip),
            "num_undirected_edges": int(directed_per_gossip // 2),
            "gossip_steps": int(gossip_steps),
            "rounds": int(rounds),
        }
    )
    return payload


def _computation_payload(
    *,
    barycenter_support_size: int,
    local_support_size: int,
    num_agents: int,
    rounds: int,
    eval_support_size: int,
) -> dict[str, int]:
    optimization = sharp_computation_metrics(
        barycenter_support_size=int(barycenter_support_size),
        local_support_size=int(local_support_size),
        emd_call_count=int(num_agents) * int(rounds),
    )
    eval_entries = int(barycenter_support_size) * int(eval_support_size) * int(num_agents)
    return {
        **optimization,
        "eval_ot_cost_matrix_entries": int(eval_entries),
        "total_recorded_ot_cost_matrix_entries": int(optimization["ot_cost_matrix_entries"] + eval_entries),
    }


def _weight_consensus_residual(weights: np.ndarray) -> float:
    values = np.asarray(weights, dtype=np.float64)
    mean = values.mean(axis=0, keepdims=True)
    return float(np.mean(np.sum(np.square(values - mean), axis=1)))


def _simplex_normalize(weights: np.ndarray) -> np.ndarray:
    values = np.clip(np.nan_to_num(np.asarray(weights, dtype=np.float64), nan=0.0), 0.0, None)
    total = float(values.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.full_like(values, 1.0 / float(values.shape[0]))
    return values / total


def _cost_matrix(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    cost = ot.dist(np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64), metric="sqeuclidean")
    return np.ascontiguousarray(np.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=0.0), dtype=np.float64)


def _emd2_cost(
    source_support: np.ndarray,
    source_weights: np.ndarray,
    measure: DiscreteMeasure,
    *,
    num_iter_max: int,
    num_threads: int | str,
) -> float:
    weights = normalize_weights(source_weights, source_support.shape[0], name="barycenter_weights")
    cost = _cost_matrix(source_support, measure.support)
    returned = ot.emd2(
        weights,
        measure.weights,
        cost,
        numItermax=int(num_iter_max),
        log=True,
        return_matrix=False,
        numThreads=num_threads,
        check_marginals=True,
    )
    if not isinstance(returned, (list, tuple)) or len(returned) != 2:
        raise FloatingPointError("POT EMD2 did not return a (cost, log) pair")
    value, log = returned
    warning = log.get("warning") if isinstance(log, dict) else None
    if warning:
        raise FloatingPointError(f"POT EMD2 did not converge cleanly: {warning}")
    cost_value = float(value)
    if not np.isfinite(cost_value) or cost_value < -1e-12:
        raise FloatingPointError("POT EMD2 returned an invalid objective value")
    return max(0.0, cost_value)


def _sinkhorn_cost(
    source_support: np.ndarray,
    source_weights: np.ndarray,
    measure: DiscreteMeasure,
    *,
    sinkhorn_reg: float,
) -> float:
    weights = normalize_weights(source_weights, source_support.shape[0], name="barycenter_weights")
    cost = _cost_matrix(source_support, measure.support)
    value = ot.sinkhorn2(weights, measure.weights, cost, reg=float(sinkhorn_reg))
    cost_value = float(np.asarray(value, dtype=np.float64))
    if not np.isfinite(cost_value) or cost_value < -1e-12:
        raise FloatingPointError("POT Sinkhorn returned an invalid objective value")
    return max(0.0, cost_value)


def _objective_entries(support_size: int, measures: list[DiscreteMeasure]) -> int:
    return int(sum(int(support_size) * int(measure.size) for measure in measures))


def _objective_memory_policy(
    support_size: int,
    measures: list[DiscreteMeasure],
    *,
    num_workers: int,
) -> dict[str, Any]:
    max_local_support = max((int(measure.size) for measure in measures), default=0)
    peak_entries = int(support_size) * int(max_local_support)
    return {
        "cost_matrix_policy": "per_agent_ordered_parallel_not_cached",
        "plan_matrix_policy": "not_returned_for_objective_emd2",
        "num_workers": int(num_workers),
        "estimated_peak_cost_matrix_entries": int(peak_entries),
        "estimated_peak_cost_matrix_bytes": int(peak_entries * 8),
        "estimated_peak_cost_plus_plan_bytes": int(peak_entries * 8),
    }


def _average_emd2_objective(
    *,
    support: np.ndarray,
    weights: np.ndarray,
    measures: list[DiscreteMeasure],
    num_iter_max: int,
    num_threads: int | str,
    num_workers: int = 1,
) -> float:
    if not measures:
        return 0.0
    def evaluate(measure: DiscreteMeasure) -> float:
        return _emd2_cost(
            support,
            weights,
            measure,
            num_iter_max=int(num_iter_max),
            num_threads=num_threads,
        )

    costs = ordered_agent_map(evaluate, measures, num_workers=int(num_workers))
    return float(np.mean(costs))


def _average_sinkhorn_objective(
    *,
    support: np.ndarray,
    weights: np.ndarray,
    measures: list[DiscreteMeasure],
    sinkhorn_reg: float,
    num_workers: int = 1,
) -> float:
    if not measures:
        return 0.0
    def evaluate(measure: DiscreteMeasure) -> float:
        return _sinkhorn_cost(
            support,
            weights,
            measure,
            sinkhorn_reg=float(sinkhorn_reg),
        )

    costs = ordered_agent_map(evaluate, measures, num_workers=int(num_workers))
    return float(np.mean(costs))


def _objective_payload(
    *,
    support: np.ndarray,
    weights: np.ndarray,
    dataset: SharpFeatureDataset,
    sinkhorn_reg: float,
    compute_sinkhorn: bool,
    emd_num_iter_max: int,
    emd_num_threads: int | str,
    marginal_tol: float,
    num_workers: int = 1,
) -> dict[str, Any]:
    train_emd = _average_emd2_objective(
        support=support,
        weights=weights,
        measures=dataset.train_measures,
        num_iter_max=int(emd_num_iter_max),
        num_threads=emd_num_threads,
        num_workers=int(num_workers),
    )
    eval_emd = _average_emd2_objective(
        support=support,
        weights=weights,
        measures=dataset.eval_measures,
        num_iter_max=int(emd_num_iter_max),
        num_threads=emd_num_threads,
        num_workers=int(num_workers),
    )
    eval_sinkhorn = None
    if compute_sinkhorn:
        eval_sinkhorn = _average_sinkhorn_objective(
            support=support,
            weights=weights,
            measures=dataset.eval_measures,
            sinkhorn_reg=float(sinkhorn_reg),
            num_workers=int(num_workers),
        )
    support_size = int(np.asarray(support).shape[0])
    return {
        "train_emd": float(train_emd),
        "eval_emd": float(eval_emd),
        "eval_sinkhorn": None if eval_sinkhorn is None else float(eval_sinkhorn),
        "evaluator": {
            "objective_solver": "emd2",
            "exact_discrete_measures": True,
            "rendering_used": False,
            "emd_num_iter_max": int(emd_num_iter_max),
            "emd_num_threads": emd_num_threads,
            "marginal_tol": float(marginal_tol),
            "sinkhorn_reg": float(sinkhorn_reg),
            "compute_sinkhorn_objective": bool(compute_sinkhorn),
        },
        "train_emd_call_count": int(len(dataset.train_measures)),
        "eval_emd_call_count": int(len(dataset.eval_measures)),
        "train_ot_cost_matrix_entries": _objective_entries(support_size, dataset.train_measures),
        "eval_ot_cost_matrix_entries": _objective_entries(support_size, dataset.eval_measures),
        "memory_policy": _objective_memory_policy(
            support_size,
            dataset.eval_measures,
            num_workers=int(num_workers),
        ),
    }


def _line_quality_payload(
    *,
    support: np.ndarray,
    weights: np.ndarray,
    dataset: SharpFeatureDataset,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "pca": pca_metrics(support, weights),
        "fitted_line": fitted_line_metrics(support, weights),
        "effective_support": effective_support_metrics(weights, threshold=0.95),
    }
    parameters = dataset.metadata.get("parameters", {})
    if "shared_direction" in parameters and "known_lines" in parameters:
        centers = [np.asarray(item["center"], dtype=np.float64) for item in parameters["known_lines"]]
        payload["controlled_parallel_line"] = controlled_parallel_line_metrics(
            support,
            known_line_center=np.mean(np.stack(centers, axis=0), axis=0),
            known_line_direction=np.asarray(parameters["shared_direction"], dtype=np.float64),
            weights=weights,
        )
    return payload


def _mass_overlay_points(
    support: np.ndarray,
    weights: np.ndarray,
    *,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    mass = _simplex_normalize(weights)
    order = np.argsort(mass)[::-1]
    cumulative = np.cumsum(mass[order])
    count = int(np.searchsorted(cumulative, float(threshold), side="left") + 1)
    chosen = order[: max(1, min(count, order.shape[0]))]
    return support[chosen], mass[chosen]


def _save_figure(
    *,
    output_dir: Path,
    dataset: SharpFeatureDataset,
    domain: dict[str, Any],
    fixed_grid_shape: tuple[int, int],
    fixed_support: np.ndarray,
    fixed_weights: np.ndarray,
    free_initial_support: np.ndarray,
    free_support: np.ndarray,
    free_weights: np.ndarray,
    centralized_initial_support: np.ndarray | None = None,
    centralized_support: np.ndarray | None = None,
    centralized_weights: np.ndarray | None = None,
    config: dict[str, Any],
    metrics: dict[str, Any],
) -> Path:
    low, high, _ = _domain_bounds(domain, dimension=2)
    rows, cols = fixed_grid_shape
    heatmap = _simplex_normalize(fixed_weights).reshape((rows, cols))
    visualization = config["visualization"]
    line_endpoints = _display_line_endpoints(
        dataset,
        max_count=int(visualization["source_line_max_count"]),
        selection=str(visualization["source_line_selection"]),
    )
    source_line_width, source_line_alpha = _source_line_display_style(
        0 if line_endpoints is None else int(line_endpoints.shape[0])
    )
    source_line_color = str(visualization["source_line_color"])
    result_color = str(visualization["result_color"])
    has_centralized = (
        centralized_support is not None
        and centralized_weights is not None
        and "centralized" in metrics.get("methods", {})
    )
    xlim, ylim = _figure_view_limits(
        domain_low=low,
        domain_high=high,
        line_endpoints=line_endpoints,
        free_support=free_support,
        centralized_support=centralized_support if has_centralized else None,
    )

    figure_path = output_dir / "sharp_features_fixed_vs_free.png"
    pdf_path = output_dir / "sharp_features_fixed_vs_free.pdf"
    ncols = 3 if has_centralized else 2
    fig_width = 7.75 if has_centralized else 5.65
    fig, axes = plt.subplots(1, ncols, figsize=(fig_width, 3.10), dpi=240, facecolor="white")
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.001, right=0.999, top=0.745, bottom=0.070, wspace=0.045)
    if has_centralized:
        centralized_ax, free_ax, fixed_ax = axes
    else:
        free_ax, fixed_ax = axes

    if has_centralized:
        assert centralized_support is not None
        assert centralized_weights is not None
        centralized_sizes = float(config["visualization"]["atom_size"]) * (
            0.5 + 2.0 * centralized_weights / max(float(np.max(centralized_weights)), 1e-12)
        )
        if line_endpoints is not None:
            _draw_line_segments(
                centralized_ax,
                line_endpoints,
                color=source_line_color,
                linewidth=source_line_width,
                alpha=source_line_alpha,
            )
        centralized_ax.scatter(
            centralized_support[:, 0],
            centralized_support[:, 1],
            s=centralized_sizes,
            c=result_color,
            edgecolors="none",
            linewidths=0.0,
            alpha=0.95,
            zorder=3,
        )
        _draw_metric_line(centralized_ax, metrics["methods"]["centralized"])

    floor_percentile = float(config["visualization"]["fixed_density_floor_percentile"])
    if not (0.0 <= floor_percentile < 100.0):
        raise ValueError("visualization.fixed_density_floor_percentile must be in [0, 100)")
    density_floor = float(np.percentile(heatmap, floor_percentile))
    display_heatmap = np.maximum(heatmap - density_floor, 0.0)
    positive_heat = display_heatmap[display_heatmap > 0.0]
    vmax = float(np.percentile(positive_heat, 99.5)) if positive_heat.size else 1.0
    vmax = max(vmax, 1e-18)
    fixed_cmap = matplotlib.colormaps.get_cmap(str(config["visualization"]["cmap"])).copy()
    fixed_cmap.set_bad("white", alpha=1.0)
    masked_heatmap = np.ma.masked_less_equal(display_heatmap, 0.0)
    fixed_ax.set_facecolor("white")
    fixed_ax.imshow(
        masked_heatmap,
        origin="lower",
        extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
        cmap=fixed_cmap,
        interpolation="bilinear",
        norm=PowerNorm(gamma=0.35, vmin=0.0, vmax=vmax, clip=True),
    )
    if line_endpoints is not None:
        _draw_line_segments(
            fixed_ax,
            line_endpoints,
            color=source_line_color,
            linewidth=source_line_width,
            alpha=source_line_alpha,
        )
    fixed_overlay_cfg = config["visualization"]["fixed_overlay"]
    if bool(fixed_overlay_cfg["enabled"]):
        overlay_support, overlay_weights = _mass_overlay_points(
            fixed_support,
            fixed_weights,
            threshold=float(config["visualization"]["overlay_mass"]),
        )
        max_points = int(fixed_overlay_cfg["max_points"])
        if overlay_support.shape[0] > max_points:
            overlay_support = overlay_support[:max_points]
            overlay_weights = overlay_weights[:max_points]
        fixed_sizes = 4.0 + 28.0 * overlay_weights / max(float(np.max(overlay_weights)), 1e-12)
        fixed_ax.scatter(
            overlay_support[:, 0],
            overlay_support[:, 1],
            s=fixed_sizes,
            c=result_color,
            linewidths=0.0,
            alpha=float(fixed_overlay_cfg["alpha"]),
        )
    _draw_metric_line(fixed_ax, metrics["methods"]["fixed"])

    free_sizes = float(config["visualization"]["atom_size"]) * (
        0.5 + 2.0 * free_weights / max(float(np.max(free_weights)), 1e-12)
    )
    if line_endpoints is not None:
        _draw_line_segments(
            free_ax,
            line_endpoints,
            color=source_line_color,
            linewidth=source_line_width,
            alpha=source_line_alpha,
        )
    free_ax.scatter(
        free_support[:, 0],
        free_support[:, 1],
        s=free_sizes,
        c=result_color,
        edgecolors="none",
        linewidths=0.0,
        alpha=0.95,
        zorder=3,
    )
    arrow_cfg = config["visualization"]["arrows"]
    show_arrows = bool(arrow_cfg["enabled"]) and int(free_support.shape[0]) <= int(arrow_cfg["max_atoms"])
    if show_arrows:
        delta = free_support - free_initial_support
        free_ax.quiver(
            free_initial_support[:, 0],
            free_initial_support[:, 1],
            delta[:, 0],
            delta[:, 1],
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.003,
            color="#64748b",
            alpha=0.55,
            zorder=1,
        )
    _draw_metric_line(free_ax, metrics["methods"]["free"])

    for ax in axes:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_box_aspect(1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.canvas.draw()
    if has_centralized:
        _draw_group_title(fig, [centralized_ax], "Centralized WB", y=0.925)
        _draw_group_title(fig, [free_ax, fixed_ax], "Decentralized WB", y=0.925)
        _draw_panel_heading(fig, centralized_ax, "Free support", y=0.835)
    _draw_panel_heading(fig, free_ax, "Free support", y=0.835)
    _draw_panel_heading(fig, fixed_ax, "Fixed support", y=0.835)

    fig.savefig(figure_path, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    _write_latex_overlay_snippet(output_dir)
    return figure_path


def _draw_group_title(fig: plt.Figure, axes: list[plt.Axes], title: str, *, y: float) -> None:
    boxes = [ax.get_position() for ax in axes]
    left = min(box.x0 for box in boxes)
    right = max(box.x1 for box in boxes)
    fig.text(
        0.5 * (left + right),
        y,
        title,
        ha="center",
        va="bottom",
        fontsize=14.5,
        fontweight="bold",
        color="#111827",
    )


def _draw_panel_heading(fig: plt.Figure, ax: plt.Axes, title: str, *, y: float) -> None:
    box = ax.get_position()
    center_x = 0.5 * (box.x0 + box.x1)
    fig.text(
        center_x,
        y,
        title,
        ha="center",
        va="bottom",
        fontsize=13.5,
        fontweight="bold",
        color="black",
        clip_on=False,
    )


def _write_latex_overlay_snippet(output_dir: Path) -> None:
    snippet = r"""% Requires:
% \usepackage{graphicx,xcolor,tikz,hyperref,cleveref}
% \usetikzlibrary{calc}
\definecolor{SharpFeatureRefBlue}{HTML}{1F45D8}
\newsavebox{\SharpFeatureFigureBox}
\newlength{\SharpFeatureFigureW}
\newlength{\SharpFeatureFigureH}
\newcommand{\SharpFeatureRefFont}{\fontsize{8.2pt}{9.2pt}\selectfont\bfseries}
\newcommand{\SharpFeatureLinkedFigure}[2][\linewidth]{%
  \sbox{\SharpFeatureFigureBox}{\includegraphics[width=#1]{#2}}%
  \setlength{\SharpFeatureFigureW}{\wd\SharpFeatureFigureBox}%
  \setlength{\SharpFeatureFigureH}{\ht\SharpFeatureFigureBox}%
  \begin{tikzpicture}
    \node[anchor=south west, inner sep=0pt, outer sep=0pt] (SharpFeatureImage) at (0,0)
      {\usebox{\SharpFeatureFigureBox}};%
    \node[anchor=center, inner sep=0pt, outer sep=0pt,
          text=SharpFeatureRefBlue, font=\SharpFeatureRefFont]
      at ($(SharpFeatureImage.south west)+(0.154\SharpFeatureFigureW,0.810\SharpFeatureFigureH)$)
      {\textcolor{SharpFeatureRefBlue}{\cite{pmlr-v32-cuturi14}}};%
    \node[anchor=center, inner sep=0pt, outer sep=0pt,
          text=SharpFeatureRefBlue, font=\SharpFeatureRefFont]
      at ($(SharpFeatureImage.south west)+(0.496\SharpFeatureFigureW,0.810\SharpFeatureFigureH)$)
      {\textcolor{SharpFeatureRefBlue}{(\cref{alg:interpolation_then_gossip})}};%
    \node[anchor=center, inner sep=0pt, outer sep=0pt,
          text=SharpFeatureRefBlue, font=\SharpFeatureRefFont]
      at ($(SharpFeatureImage.south west)+(0.846\SharpFeatureFigureW,0.810\SharpFeatureFigureH)$)
      {\textcolor{SharpFeatureRefBlue}{\cite{NEURIPS2018_161882dd}}};%
  \end{tikzpicture}%
}

% Example:
% \begin{figure}[t]
%   \centering
%   \SharpFeatureLinkedFigure[0.98\linewidth]{Figures/sharp_features_fixed_vs_free.pdf}
%   \caption{Sharp-feature fixed-support and free-support Wasserstein barycenters.}
%   \label{fig:sharp_features_fixed_vs_free}
% \end{figure}
"""
    (output_dir / "sharp_features_fixed_vs_free_linked_figure.tex").write_text(snippet, encoding="utf-8")


def _figure_view_limits(
    *,
    domain_low: np.ndarray,
    domain_high: np.ndarray,
    line_endpoints: np.ndarray | None,
    free_support: np.ndarray,
    centralized_support: np.ndarray | None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    arrays: list[np.ndarray] = [np.asarray(free_support, dtype=np.float64)]
    if centralized_support is not None:
        arrays.append(np.asarray(centralized_support, dtype=np.float64))
    if line_endpoints is not None:
        arrays.append(np.asarray(line_endpoints, dtype=np.float64).reshape(-1, 2))
    points = np.concatenate(arrays, axis=0)
    finite = points[np.all(np.isfinite(points), axis=1)]
    if finite.size == 0:
        return (float(domain_low[0]), float(domain_high[0])), (float(domain_low[1]), float(domain_high[1]))

    domain_low = np.asarray(domain_low, dtype=np.float64)
    domain_high = np.asarray(domain_high, dtype=np.float64)
    low = np.maximum(finite.min(axis=0), domain_low)
    high = np.minimum(finite.max(axis=0), domain_high)
    span = np.maximum(high - low, 1e-9)
    margin = np.maximum(0.055 * span, 0.08)
    low = np.maximum(low - margin, domain_low)
    high = np.minimum(high + margin, domain_high)

    center = 0.5 * (low + high)
    side = float(np.max(high - low))
    low = center - 0.5 * side
    high = center + 0.5 * side
    below = np.maximum(domain_low - low, 0.0)
    above = np.maximum(high - domain_high, 0.0)
    shift = below - above
    low = np.maximum(low + shift, domain_low)
    high = np.minimum(high + shift, domain_high)
    return (float(low[0]), float(high[0])), (float(low[1]), float(high[1]))


def _draw_metric_line(ax: plt.Axes, method_metrics: dict[str, Any]) -> None:
    rounds = int(method_metrics.get("display_round", method_metrics.get("params", {}).get("rounds", 0)))
    ax.text(
        0.5,
        -0.055,
        f"Round {rounds}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=12.0,
        fontweight="bold",
        color="#111827",
    )


def _dataset_line_endpoints(dataset: SharpFeatureDataset) -> np.ndarray | None:
    parameters = dataset.metadata.get("parameters", {})
    if dataset.metadata.get("kind") != "line" or "endpoints" not in parameters:
        return None
    endpoints = np.asarray(parameters["endpoints"], dtype=np.float64)
    if endpoints.ndim != 3 or endpoints.shape[1:] != (2, 2):
        return None
    return endpoints


def _display_line_endpoints(
    dataset: SharpFeatureDataset,
    *,
    max_count: int,
    selection: str,
) -> np.ndarray | None:
    endpoints = _dataset_line_endpoints(dataset)
    if endpoints is None:
        return None
    count = int(max_count)
    if count <= 0:
        raise ValueError("max_count must be positive")
    if str(selection).strip().lower() != "first":
        raise ValueError("selection must be first")
    return endpoints[: min(count, endpoints.shape[0])].copy()


def _draw_line_segments(
    ax: plt.Axes,
    endpoints: np.ndarray,
    *,
    color: str,
    linewidth: float,
    alpha: float,
) -> None:
    for segment in np.asarray(endpoints, dtype=np.float64):
        ax.plot(
            segment[:, 0],
            segment[:, 1],
            color=color,
            linewidth=float(linewidth),
            alpha=float(alpha),
            solid_capstyle="round",
            zorder=2,
        )


def _source_line_display_style(num_segments: int) -> tuple[float, float]:
    """Keep the 10-line paper style while making dense 1024-line overlays legible."""
    count = int(num_segments)
    if count <= 0:
        return 0.82, 0.78
    density_scale = min(1.0, float(np.sqrt(10.0 / count)))
    linewidth = max(0.18, 0.82 * density_scale)
    alpha = max(0.035, 0.78 * density_scale)
    return linewidth, alpha


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _resolve_output_dir(value: Any) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _run_fixed_support_stages(
    *,
    measures: list[DiscreteMeasure],
    fixed_support: np.ndarray,
    mixing_matrix: np.ndarray,
    gossip_steps: int,
    fixed_config: dict[str, Any],
    execution_config: dict[str, Any],
) -> dict[str, Any]:
    node_weights: np.ndarray | None = None
    consensus_weights: np.ndarray | None = None
    total_round_seconds = 0.0
    max_support_fixed_error = 0.0
    last_metrics: dict[str, float] = {}
    stage_metrics: list[dict[str, Any]] = []
    completed_rounds = 0

    for stage_idx, stage in enumerate(fixed_config["optimization_stages"]):
        source = str(stage["initial_weights_source"])
        if source == "uniform":
            initial_weights = None
        elif source == "previous_consensus":
            if consensus_weights is None:
                raise RuntimeError("previous_consensus requires a completed fixed-support stage")
            initial_weights = consensus_weights
        elif source == "previous_node":
            if node_weights is None:
                raise RuntimeError("previous_node requires a completed fixed-support stage")
            initial_weights = node_weights
        else:
            raise AssertionError(f"unhandled fixed stage initialization: {source}")

        runner = FixedSupportDecentralizedWBRunner(
            measures=measures,
            fixed_support=fixed_support,
            mixing_matrix=mixing_matrix,
            gossip_steps=int(gossip_steps),
            rounds=int(stage["rounds"]),
            step_size=float(stage["step_size"]),
            optimizer=str(fixed_config["optimizer"]),
            initial_weights=initial_weights,
            require_emd_dual=bool(fixed_config["require_emd_dual"]),
            allow_debug_fallback=bool(fixed_config["allow_debug_fallback"]),
            min_weight=float(fixed_config["min_weight"]),
            emd_num_iter_max=int(fixed_config["emd_num_iter_max"]),
            emd_num_threads=int(execution_config["ot_num_threads"]),
            num_workers=int(execution_config["num_workers"]),
        )
        # Each stage is a fresh runner so explicitly carry the global iteration index.
        runner.state.round_idx = int(completed_rounds)
        stage_start = time.perf_counter()
        stage_round_seconds = 0.0
        stage_support_fixed_error = 0.0
        stage_gradient_sources: set[str] = set()
        stage_last_metrics: dict[str, float] = {}
        for _ in range(int(stage["rounds"])):
            round_result = runner.step()
            stage_last_metrics = dict(round_result.metrics)
            stage_round_seconds += float(round_result.metrics.get("round_seconds", 0.0))
            stage_support_fixed_error = max(
                stage_support_fixed_error,
                float(round_result.metrics.get("support_fixed_error", 0.0)),
            )
            stage_gradient_sources.update(str(item) for item in round_result.gradient_sources)
        del round_result

        stage_seconds = time.perf_counter() - stage_start
        completed_rounds += int(stage["rounds"])
        if int(runner.state.round_idx) != completed_rounds:
            raise RuntimeError("fixed-support stage lost the global round index")
        node_weights = np.asarray(runner.state.weights, dtype=np.float64)
        consensus_weights = _simplex_normalize(node_weights.mean(axis=0))
        last_metrics = stage_last_metrics
        total_round_seconds += stage_round_seconds
        max_support_fixed_error = max(max_support_fixed_error, stage_support_fixed_error)
        stage_metrics.append(
            {
                "stage_index": int(stage_idx),
                "round_idx_start": int(completed_rounds - int(stage["rounds"])),
                "round_idx_end_exclusive": int(completed_rounds),
                "round_number_start": int(completed_rounds - int(stage["rounds"]) + 1),
                "round_number_end": int(completed_rounds),
                "rounds": int(stage["rounds"]),
                "step_size": float(stage["step_size"]),
                "initial_weights_source": source,
                "initial_weights_shape": (
                    None if initial_weights is None else [int(item) for item in np.asarray(initial_weights).shape]
                ),
                "runtime_seconds": float(stage_seconds),
                "round_seconds": float(stage_round_seconds),
                "last_metrics": stage_last_metrics,
                "gradient_sources": sorted(stage_gradient_sources),
                "round_results_retained": 0,
            }
        )

    if node_weights is None or consensus_weights is None:
        raise RuntimeError("fixed-support optimization produced no final state")
    return {
        "final_node_weights": node_weights,
        "consensus_weights": consensus_weights,
        "final_round_idx": int(completed_rounds),
        "last_metrics": last_metrics,
        "optimization_stages": stage_metrics,
        "round_seconds": float(total_round_seconds),
        "fixed_support_fixed_error": float(max_support_fixed_error),
        "round_results_retained": 0,
    }


def _run_free_support_with_snapshot(
    runner: InterpolateThenGossipRunner,
    *,
    display_round: int,
) -> dict[str, Any]:
    target_round = int(display_round)
    display_support: np.ndarray | None = None
    display_weights: np.ndarray | None = None
    if target_round == 0:
        display_support = np.asarray(runner.state.supports, dtype=np.float64).mean(axis=0).copy()
        display_weights = _simplex_normalize(runner.state.weights).copy()

    last_metrics: dict[str, float] = {}
    run_start = time.perf_counter()
    for _ in range(int(runner.rounds)):
        round_result = runner.step()
        last_metrics = dict(round_result.metrics)
        if int(runner.state.round_idx) == target_round:
            display_support = np.asarray(runner.state.supports, dtype=np.float64).mean(axis=0).copy()
            display_weights = _simplex_normalize(runner.state.weights).copy()
    runtime_seconds = time.perf_counter() - run_start

    if display_support is None or display_weights is None:
        raise RuntimeError(f"free-support display round {target_round} was not reached")
    final_node_supports = np.asarray(runner.state.supports, dtype=np.float64)
    return {
        "final_node_supports": final_node_supports,
        "final_support": final_node_supports.mean(axis=0),
        "final_weights": _simplex_normalize(runner.state.weights),
        "final_round_idx": int(runner.state.round_idx),
        "display_support": display_support,
        "display_weights": display_weights,
        "display_round": target_round,
        "last_metrics": last_metrics,
        "runtime_seconds": float(runtime_seconds),
        "round_results_retained": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sharp-feature fixed-support vs free-support WB experiment.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "sharp_features_fixed_vs_free_quick.yaml")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--override", action="append", default=[], help="Override config value with dotted key=value.")
    args = parser.parse_args()

    total_start = time.perf_counter()
    raw_config = _load_config(args.config)
    for override in args.override:
        _apply_override(raw_config, override)
    if args.output_dir is not None:
        raw_config["output_dir"] = str(args.output_dir)
    config = _resolve_config(raw_config)

    output_dir = _resolve_output_dir(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_config_path = output_dir / "resolved_config.yaml"
    _write_yaml(resolved_config_path, config)

    dataset_start = time.perf_counter()
    dataset = _build_dataset(config)
    dataset_seconds = time.perf_counter() - dataset_start
    train_measures = dataset.train_measures
    eval_measures = dataset.eval_measures
    num_agents = len(train_measures)
    local_train_size = int(dataset.metadata["local_support_size_train"])
    local_eval_size = int(dataset.metadata["local_support_size_eval"])
    domain = _domain_for_grid(config, dataset)

    graph_start = time.perf_counter()
    graph_cfg = config["graph"]
    adjacency = build_graph_topology(
        num_agents,
        str(graph_cfg["topology"]),
        grid_shape=_optional_grid_shape(graph_cfg.get("grid_shape"), name="graph.grid_shape"),
        edge_prob=graph_cfg.get("edge_prob"),
        seed=int(graph_cfg["seed"]),
    )
    mixing = build_mixing_matrix(adjacency, method=str(config["mixing"]["method"]))
    graph_seconds = time.perf_counter() - graph_start
    gossip_steps = int(config["mixing"]["gossip_steps"])
    execution_cfg = config["execution"]
    display_rounds = config["visualization"]["display_rounds"]

    fixed_cfg = config["fixed"]
    fixed_grid_shape = _grid_shape(fixed_cfg["grid_shape"], name="fixed.grid_shape")
    fixed_support = _regular_grid_support(domain, fixed_grid_shape)
    fixed_start = time.perf_counter()
    fixed_run = _run_fixed_support_stages(
        measures=train_measures,
        fixed_support=fixed_support,
        mixing_matrix=mixing,
        gossip_steps=gossip_steps,
        fixed_config=fixed_cfg,
        execution_config=execution_cfg,
    )
    fixed_seconds = time.perf_counter() - fixed_start
    fixed_weights = _simplex_normalize(fixed_run["consensus_weights"])

    free_cfg = config["free"]
    free_initial_support = _initial_free_support(config, domain)
    free_runner = InterpolateThenGossipRunner(
        measures=train_measures,
        initial_support=free_initial_support,
        mixing_matrix=mixing,
        gossip_steps=gossip_steps,
        rounds=int(free_cfg["rounds"]),
        eta=float(free_cfg["eta"]),
        solver=str(free_cfg["solver"]),
        sinkhorn_reg=float(free_cfg["sinkhorn_reg"]),
        algorithm_variant=str(free_cfg["algorithm_variant"]),
        num_workers=int(execution_cfg["num_workers"]),
        compute_gossip_equivalence=bool(execution_cfg["compute_gossip_equivalence"]),
    )
    free_run = _run_free_support_with_snapshot(
        free_runner,
        display_round=int(display_rounds["free"]),
    )
    free_seconds = float(free_run["runtime_seconds"])
    free_support = np.asarray(free_run["final_support"], dtype=np.float64)
    free_weights = _simplex_normalize(free_run["final_weights"])
    free_display_support = np.asarray(free_run["display_support"], dtype=np.float64)
    free_display_weights = _simplex_normalize(free_run["display_weights"])

    centralized_cfg = config["centralized"]
    centralized_enabled = bool(centralized_cfg["enabled"])
    centralized_initial_support: np.ndarray | None = None
    centralized_support: np.ndarray | None = None
    centralized_weights: np.ndarray | None = None
    centralized_display_support: np.ndarray | None = None
    centralized_display_weights: np.ndarray | None = None
    centralized_run: dict[str, Any] | None = None
    centralized_seconds = 0.0
    centralized_adjacency: np.ndarray | None = None
    centralized_mixing: np.ndarray | None = None
    if centralized_enabled:
        centralized_initial_support = _initial_support_from_method(
            num_atoms=int(centralized_cfg["num_atoms"]),
            domain=domain,
            init_cfg=centralized_cfg["initialization"],
        )
        centralized_adjacency, centralized_mixing = _centralized_mixing(
            num_agents,
            mixing_method=str(centralized_cfg["mixing_method"]),
        )
        centralized_runner = InterpolateThenGossipRunner(
            measures=train_measures,
            initial_support=centralized_initial_support,
            mixing_matrix=centralized_mixing,
            gossip_steps=int(centralized_cfg["gossip_steps"]),
            rounds=int(centralized_cfg["rounds"]),
            eta=float(centralized_cfg["eta"]),
            solver=str(centralized_cfg["solver"]),
            sinkhorn_reg=float(centralized_cfg["sinkhorn_reg"]),
            algorithm_variant=str(centralized_cfg["algorithm_variant"]),
            num_workers=int(execution_cfg["num_workers"]),
            compute_gossip_equivalence=bool(execution_cfg["compute_gossip_equivalence"]),
        )
        centralized_run = _run_free_support_with_snapshot(
            centralized_runner,
            display_round=int(display_rounds["centralized"]),
        )
        centralized_seconds = float(centralized_run["runtime_seconds"])
        centralized_support = np.asarray(centralized_run["final_support"], dtype=np.float64)
        centralized_weights = _simplex_normalize(centralized_run["final_weights"])
        centralized_display_support = np.asarray(centralized_run["display_support"], dtype=np.float64)
        centralized_display_weights = _simplex_normalize(centralized_run["display_weights"])

    objective_start = time.perf_counter()
    objective_kwargs = {
        "dataset": dataset,
        "sinkhorn_reg": float(config["evaluation"]["sinkhorn_reg"]),
        "compute_sinkhorn": bool(config["evaluation"]["compute_sinkhorn_objective"]),
        "emd_num_iter_max": int(config["evaluation"]["emd_num_iter_max"]),
        "emd_num_threads": config["evaluation"]["emd_num_threads"],
        "marginal_tol": float(config["evaluation"]["marginal_tol"]),
        "num_workers": int(execution_cfg["num_workers"]),
    }
    fixed_objective = _objective_payload(support=fixed_support, weights=fixed_weights, **objective_kwargs)
    free_objective = _objective_payload(support=free_support, weights=free_weights, **objective_kwargs)
    centralized_objective = None
    if centralized_support is not None and centralized_weights is not None:
        centralized_objective = _objective_payload(
            support=centralized_support,
            weights=centralized_weights,
            **objective_kwargs,
        )
    objective_seconds = time.perf_counter() - objective_start

    fixed_last_metrics = dict(fixed_run["last_metrics"])
    free_last_metrics = dict(free_run["last_metrics"])
    fixed_payload_dim = int(fixed_support.shape[0])
    free_payload_dim = int(free_support.shape[0] * free_support.shape[1])
    fixed_rounds = int(fixed_cfg["rounds"])
    free_rounds = int(free_cfg["rounds"])
    fixed_support_error = float(fixed_run["fixed_support_fixed_error"])
    centralized_method_payload = None
    if (
        centralized_run is not None
        and centralized_support is not None
        and centralized_weights is not None
        and centralized_initial_support is not None
        and centralized_mixing is not None
        and centralized_adjacency is not None
        and centralized_objective is not None
    ):
        centralized_last_metrics = dict(centralized_run["last_metrics"])
        centralized_rounds = int(centralized_cfg["rounds"])
        centralized_payload_dim = int(centralized_support.shape[0] * centralized_support.shape[1])
        centralized_method_payload = {
            "params": centralized_cfg,
            "final_round": int(centralized_run["final_round_idx"]),
            "display_round": int(centralized_run["display_round"]),
            "round_results_retained": int(centralized_run["round_results_retained"]),
            "graph": {
                "topology": "complete",
                "num_undirected_edges": int(np.count_nonzero(centralized_adjacency) // 2),
                "mixing_method": str(centralized_cfg["mixing_method"]),
                "gossip_steps": int(centralized_cfg["gossip_steps"]),
            },
            "support_count": int(centralized_support.shape[0]),
            "payload_dim": centralized_payload_dim,
            "communication": _communication_payload(
                centralized_mixing,
                gossip_steps=int(centralized_cfg["gossip_steps"]),
                rounds=centralized_rounds,
                payload_dim=centralized_payload_dim,
            ),
            "computation": _computation_payload(
                barycenter_support_size=int(centralized_support.shape[0]),
                local_support_size=local_train_size,
                num_agents=num_agents,
                rounds=centralized_rounds,
                eval_support_size=local_eval_size,
            ),
            "runtime": {"seconds": float(centralized_seconds)},
            "objective": centralized_objective,
            "consensus_residual": float(
                centralized_last_metrics.get(
                    "consensus_residual",
                    support_consensus_residual(centralized_run["final_node_supports"]),
                )
            ),
            "mobility": mobility_metrics(centralized_initial_support, centralized_support),
            "quality": _line_quality_payload(support=centralized_support, weights=centralized_weights, dataset=dataset),
        }
    metrics: dict[str, Any] = {
        "experiment": "sharp_features_fixed_vs_free",
        "claim_tier": str(config["claim_tier"]),
        "execution": config["execution"],
        "display_rounds": config["visualization"]["display_rounds"],
        "seeds": {
            "base": int(config["seed"]),
            "data": int(config["line"]["data_seed"]),
            "train_sample": int(config["line"]["train_sample_seed"]),
            "eval_sample": int(config["line"]["eval_sample_seed"]),
            "graph": int(config["graph"]["seed"]),
            "free_initialization": int(config["free"]["initialization"]["seed"]),
            "centralized_initialization": int(config["centralized"]["initialization"]["seed"]),
        },
        "line": {
            "mode": str(config["line"]["mode"]),
            "metadata": dataset.metadata,
            "local_support_size_train": local_train_size,
            "local_support_size_eval": local_eval_size,
        },
        "graph": {
            "topology": str(config["graph"]["topology"]),
            "grid_shape": config["graph"]["grid_shape"],
            "edge_prob": config["graph"]["edge_prob"],
            "num_agents": int(num_agents),
            "num_undirected_edges": int(np.count_nonzero(adjacency) // 2),
            "adjacency": adjacency.astype(float).tolist(),
        },
        "mixing": {
            "method": str(config["mixing"]["method"]),
            "gossip_steps": int(gossip_steps),
            "matrix": mixing.astype(float).tolist(),
            "diagnostics": check_mixing_matrix(mixing, adjacency=adjacency),
        },
        "evaluation": {
            **config["evaluation"],
            "objective_inputs": "discrete_train_eval_measures",
            "rendering_used_for_objective": False,
            "cost_matrix_policy": "per_agent_sequential_not_cached",
        },
        "methods": {
            "fixed": {
                "params": fixed_cfg,
                "final_round": int(fixed_run["final_round_idx"]),
                "display_round": int(display_rounds["fixed"]),
                "optimization_stages": fixed_run["optimization_stages"],
                "round_results_retained": int(fixed_run["round_results_retained"]),
                "support_count": int(fixed_support.shape[0]),
                "payload_dim": fixed_payload_dim,
                "communication": _communication_payload(
                    mixing,
                    gossip_steps=gossip_steps,
                    rounds=fixed_rounds,
                    payload_dim=fixed_payload_dim,
                ),
                "computation": _computation_payload(
                    barycenter_support_size=int(fixed_support.shape[0]),
                    local_support_size=local_train_size,
                    num_agents=num_agents,
                    rounds=fixed_rounds,
                    eval_support_size=local_eval_size,
                ),
                "runtime": {
                    "seconds": float(fixed_seconds),
                    "round_seconds": float(fixed_run["round_seconds"]),
                },
                "objective": fixed_objective,
                "consensus_residual": float(
                    fixed_last_metrics.get(
                        "weight_consensus_residual",
                        _weight_consensus_residual(fixed_run["final_node_weights"]),
                    )
                ),
                "fixed_support_fixed_error": fixed_support_error,
                "quality": _line_quality_payload(support=fixed_support, weights=fixed_weights, dataset=dataset),
            },
            "free": {
                "params": free_cfg,
                "final_round": int(free_run["final_round_idx"]),
                "display_round": int(free_run["display_round"]),
                "round_results_retained": int(free_run["round_results_retained"]),
                "support_count": int(free_support.shape[0]),
                "payload_dim": free_payload_dim,
                "communication": _communication_payload(
                    mixing,
                    gossip_steps=gossip_steps,
                    rounds=free_rounds,
                    payload_dim=free_payload_dim,
                ),
                "computation": _computation_payload(
                    barycenter_support_size=int(free_support.shape[0]),
                    local_support_size=local_train_size,
                    num_agents=num_agents,
                    rounds=free_rounds,
                    eval_support_size=local_eval_size,
                ),
                "runtime": {"seconds": float(free_seconds)},
                "objective": free_objective,
                "consensus_residual": float(
                    free_last_metrics.get(
                        "consensus_residual",
                        support_consensus_residual(free_run["final_node_supports"]),
                    )
                ),
                "mobility": mobility_metrics(free_initial_support, free_support),
                "quality": _line_quality_payload(support=free_support, weights=free_weights, dataset=dataset),
            },
        },
        "runtime": {
            "dataset_seconds": float(dataset_seconds),
            "graph_setup_seconds": float(graph_seconds),
            "centralized_seconds": float(centralized_seconds),
            "objective_seconds": float(objective_seconds),
        },
        "artifacts": {
            "state_role": "optimization_final_state",
            "fixed_weights": fixed_weights.astype(float).tolist(),
            "free_initial_support": free_initial_support.astype(float).tolist(),
            "free_support": free_support.astype(float).tolist(),
            "free_weights": free_weights.astype(float).tolist(),
        },
        "figure_artifacts": {
            "state_role": "paper_display_state",
            "fixed_round": int(display_rounds["fixed"]),
            "free_round": int(free_run["display_round"]),
            "centralized_round": (
                int(centralized_run["display_round"]) if centralized_run is not None else None
            ),
            "display_rounds": config["visualization"]["display_rounds"],
            "fixed_weights": fixed_weights.astype(float).tolist(),
            "free_initial_support": free_initial_support.astype(float).tolist(),
            "free_support": free_display_support.astype(float).tolist(),
            "free_weights": free_display_weights.astype(float).tolist(),
            f"free_support_round{int(free_run['display_round'])}": free_display_support.astype(float).tolist(),
            f"free_weights_round{int(free_run['display_round'])}": free_display_weights.astype(float).tolist(),
            "note": (
                "Figure rendering uses the configured display rounds. Method objectives, quality metrics, "
                "and artifacts use the optimization final states."
            ),
        },
        "resolved_config": config,
    }
    if centralized_method_payload is not None:
        assert centralized_initial_support is not None
        assert centralized_support is not None
        assert centralized_weights is not None
        metrics["methods"]["centralized"] = centralized_method_payload
        metrics["artifacts"].update(
            {
                "centralized_initial_support": centralized_initial_support.astype(float).tolist(),
                "centralized_support": centralized_support.astype(float).tolist(),
                "centralized_weights": centralized_weights.astype(float).tolist(),
            }
        )
        assert centralized_display_support is not None
        assert centralized_display_weights is not None
        assert centralized_run is not None
        centralized_display_round = int(centralized_run["display_round"])
        metrics["figure_artifacts"].update(
            {
                "centralized_initial_support": centralized_initial_support.astype(float).tolist(),
                "centralized_support": centralized_display_support.astype(float).tolist(),
                "centralized_weights": centralized_display_weights.astype(float).tolist(),
                f"centralized_support_round{centralized_display_round}": (
                    centralized_display_support.astype(float).tolist()
                ),
                f"centralized_weights_round{centralized_display_round}": (
                    centralized_display_weights.astype(float).tolist()
                ),
            }
        )

    figure_start = time.perf_counter()
    figure_path = _save_figure(
        output_dir=output_dir,
        dataset=dataset,
        domain=domain,
        fixed_grid_shape=fixed_grid_shape,
        fixed_support=fixed_support,
        fixed_weights=fixed_weights,
        free_initial_support=free_initial_support,
        free_support=free_display_support,
        free_weights=free_display_weights,
        centralized_initial_support=centralized_initial_support,
        centralized_support=centralized_display_support,
        centralized_weights=centralized_display_weights,
        config=config,
        metrics=metrics,
    )
    metrics["runtime"]["rendering_seconds"] = float(time.perf_counter() - figure_start)
    metrics["runtime"]["total_seconds"] = float(time.perf_counter() - total_start)

    metrics_path = output_dir / "sharp_features_fixed_vs_free_metrics.json"
    metrics_path.write_text(json.dumps(_jsonable(metrics), indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "figure": str(figure_path),
                "metrics": str(metrics_path),
                "resolved_config": str(resolved_config_path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
