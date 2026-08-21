from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.metrics import estimated_consensus_barycenter_objective
from decentralized_wb.mixing import check_mixing_matrix
from decentralized_wb.synthetic_sharp_features import (
    SharpFeatureDataset,
    communication_metrics as sharp_communication_metrics,
    controlled_parallel_line_metrics,
    effective_support_metrics,
    fitted_line_metrics,
    make_claici_random_lines_dataset,
    make_controlled_parallel_lines_dataset,
    make_paper_style_random_ellipses_dataset,
    mobility_metrics,
    pca_metrics,
)

BENCHMARK_SOURCE = "Claici et al., Stochastic Wasserstein Barycenters, ICML 2018"
BENCHMARK_REPO = "sebastian-claici/StochasticWassersteinBarycenters"
BENCHMARK_REPO_URL = "https://github.com/sebastian-claici/StochasticWassersteinBarycenters"
METHOD_FIXED_SUPPORT = "Fixed-support decentralized WB"
METHOD_FREE_SUPPORT_ITG = "Our decentralized free-support ITG"
BYTES_PER_SCALAR = 8


def benchmark_provenance_payload() -> dict[str, Any]:
    return {
        "benchmark_source": BENCHMARK_SOURCE,
        "benchmark_repo": BENCHMARK_REPO,
        "benchmark_repo_url": BENCHMARK_REPO_URL,
        "benchmark_repo_audited": True,
        "benchmark_repo_license": None,
        "benchmark_repo_license_note": "GitHub API reports license=null and /license returns 404.",
        "copied_external_code": False,
        "clean_room_implementation": True,
        "benchmark_template_notes": {
            "primary_data": "line-supported distributions",
            "appendix_data": "ellipse-supported distributions optional only",
            "comparison_style": "many fixed-grid points versus fewer movable support points",
            "repo_audit_summary": (
                "Repository contains line and ellipse sampler classes, but no complete clean Figure 4/Figure 6 "
                "configuration table with exact seeds/support counts/visualization scripts sufficient for direct reproduction."
            ),
        },
    }


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def apply_override(config: dict[str, Any], override: str) -> None:
    if "=" not in override:
        raise ValueError(f"override must have form key=value, got {override!r}")
    import yaml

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


def grid_shape(value: Any, *, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a two-item sequence")
    rows, cols = int(value[0]), int(value[1])
    if rows <= 0 or cols <= 0:
        raise ValueError(f"{name} entries must be positive")
    return rows, cols


def optional_grid_shape(value: Any, *, name: str) -> tuple[int, int] | None:
    if value is None:
        return None
    return grid_shape(value, name=name)


def domain_bounds(value: Any, *, dimension: int = 2) -> tuple[np.ndarray, np.ndarray, dict[str, list[float]]]:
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
    return low, high, {"low": low.astype(float).tolist(), "high": high.astype(float).tolist()}


def regular_grid_support(domain: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    low, high, _ = domain_bounds(domain, dimension=2)
    rows, cols = int(shape[0]), int(shape[1])
    xs = np.linspace(float(low[0]), float(high[0]), cols, dtype=np.float64)
    ys = np.linspace(float(low[1]), float(high[1]), rows, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float64, copy=False)


def grid_support_metadata(
    domain: dict[str, Any],
    shape: tuple[int, int],
    *,
    target_support_count: int | None = None,
) -> dict[str, Any]:
    low, high, bounds = domain_bounds(domain, dimension=2)
    rows, cols = int(shape[0]), int(shape[1])
    actual_count = int(rows * cols)
    spacing_x = 0.0 if cols <= 1 else float((high[0] - low[0]) / float(cols - 1))
    spacing_y = 0.0 if rows <= 1 else float((high[1] - low[1]) / float(rows - 1))
    return {
        "target_support_count": int(actual_count if target_support_count is None else target_support_count),
        "actual_grid_support_count": actual_count,
        "grid_shape": [rows, cols],
        "grid_spacing_x": spacing_x,
        "grid_spacing_y": spacing_y,
        "bounding_box": bounds,
    }


def coarse_grid_support(num_atoms: int, domain: dict[str, Any]) -> np.ndarray:
    count = int(num_atoms)
    if count <= 0:
        raise ValueError("num_atoms must be positive")
    low, high, _ = domain_bounds(domain, dimension=2)
    side = int(np.ceil(np.sqrt(float(count))))
    xs = np.linspace(float(low[0]), float(high[0]), side, dtype=np.float64)
    ys = np.linspace(float(low[1]), float(high[1]), side, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    center = 0.5 * (low + high)
    order = np.argsort(np.sum(np.square(points - center[None, :]), axis=1))
    return points[order[:count]].astype(np.float64, copy=True)


def random_support(num_atoms: int, domain: dict[str, Any], *, seed: int) -> np.ndarray:
    low, high, _ = domain_bounds(domain, dimension=2)
    rng = np.random.default_rng(int(seed))
    return rng.uniform(low, high, size=(int(num_atoms), 2)).astype(np.float64, copy=False)


def initial_free_support(config: dict[str, Any], domain: dict[str, Any]) -> np.ndarray:
    free_cfg = config["free"]
    init_cfg = free_cfg["initialization"]
    method = str(init_cfg.get("method", "coarse_grid")).lower().strip()
    num_atoms = int(free_cfg["num_atoms"])
    if method == "coarse_grid":
        support = coarse_grid_support(num_atoms, domain)
    elif method == "random":
        support = random_support(num_atoms, domain, seed=int(init_cfg["seed"]))
    else:
        raise ValueError("free.initialization.method must be coarse_grid or random")
    jitter = float(init_cfg.get("jitter", 0.0))
    if jitter > 0.0:
        low, high, _ = domain_bounds(domain, dimension=2)
        rng = np.random.default_rng(int(init_cfg["seed"]))
        support = support + rng.normal(0.0, jitter, size=support.shape)
        support = np.clip(support, low[None, :], high[None, :])
    return support


def normalize_initialization(value: Any, *, seed: int) -> dict[str, Any]:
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


def resolve_common_sharp_config(
    raw_config: dict[str, Any],
    *,
    default_output_dir: str,
    default_experiment_name: str,
) -> dict[str, Any]:
    config = deepcopy(raw_config)
    seed = int(config.get("seed", 3407))
    config["seed"] = seed
    config.setdefault("output_dir", default_output_dir)

    line = dict(config.get("line", {}))
    line.setdefault("mode", "claici_random_lines")
    line.setdefault("experiment_name", default_experiment_name)
    line.setdefault("num_agents", 4)
    line.setdefault("dimension", 2)
    line.setdefault("domain", {"low": [0.0, 0.0], "high": [1.0, 1.0]})
    line.setdefault("local_support_size_train", 32)
    line.setdefault("local_support_size_eval", 128)
    line.setdefault("data_seed", seed)
    line.setdefault("train_sample_seed", seed + 1)
    line.setdefault("eval_sample_seed", seed + 2)
    line.setdefault("endpoint_min_separation", 1e-9)
    line.setdefault("line_length", 1.0)
    line.setdefault("line_separation", 0.18)
    line.setdefault("noise_std", 0.005)
    config["line"] = line

    ellipse = dict(config.get("ellipse", {}))
    ellipse.setdefault("enabled", False)
    ellipse.setdefault("axis_fraction_range", [0.08, 0.22])
    ellipse.setdefault("center_margin_fraction", 0.25)
    config["ellipse"] = ellipse

    evaluation = dict(config.get("evaluation", {}))
    evaluation.setdefault("sinkhorn_reg", 0.05)
    evaluation.setdefault("compute_sinkhorn_objective", False)
    config["evaluation"] = evaluation
    return config


def build_sharp_feature_dataset(config: dict[str, Any]) -> SharpFeatureDataset:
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


def domain_for_grid(config: dict[str, Any], dataset: SharpFeatureDataset) -> dict[str, list[float]]:
    domain_source = config.get("domain", config["line"].get("domain", dataset.metadata["domain"]))
    _, _, domain = domain_bounds(domain_source, dimension=2)
    return domain


def simplex_normalize(weights: np.ndarray) -> np.ndarray:
    values = np.clip(np.nan_to_num(np.asarray(weights, dtype=np.float64), nan=0.0), 0.0, None)
    total = float(values.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.full_like(values, 1.0 / float(values.shape[0]))
    return values / total


def directed_message_count(mixing_matrix: np.ndarray) -> int:
    mixing = np.asarray(mixing_matrix, dtype=np.float64)
    off_diagonal = (mixing > 0.0) & ~np.eye(mixing.shape[0], dtype=bool)
    return int(np.count_nonzero(off_diagonal))


def communication_payload(
    mixing_matrix: np.ndarray,
    *,
    gossip_steps: int,
    rounds: int,
    payload_dim: int,
    bytes_per_scalar: int = BYTES_PER_SCALAR,
) -> dict[str, int]:
    directed_per_gossip = directed_message_count(mixing_matrix)
    total_directed = int(directed_per_gossip * int(gossip_steps) * int(rounds))
    payload = sharp_communication_metrics(payload_dim=int(payload_dim), directed_messages=total_directed)
    payload.update(
        {
            "num_directed_messages_per_gossip": int(directed_per_gossip),
            "num_undirected_edges": int(directed_per_gossip // 2),
            "gossip_steps": int(gossip_steps),
            "rounds": int(rounds),
            "communication_bytes": int(payload["communication_scalars"] * int(bytes_per_scalar)),
        }
    )
    return payload


def mixing_diagnostics_payload(
    mixing_matrix: np.ndarray,
    *,
    adjacency: np.ndarray | None,
    gossip_steps: int,
) -> dict[str, bool | float | int]:
    diagnostics = dict(check_mixing_matrix(mixing_matrix, adjacency=adjacency))
    rho = float(diagnostics["slem"])
    rho_power = float(rho ** int(gossip_steps))
    diagnostics.update(
        {
            "rho": rho,
            "rho^L": rho_power,
            "rho_power_L": rho_power,
            "gossip_steps_L": int(gossip_steps),
            "is_doubly_stochastic": bool(
                diagnostics["is_row_stochastic"] and diagnostics["is_column_stochastic"]
            ),
        }
    )
    return diagnostics


def objective_payload(
    *,
    support: np.ndarray,
    weights: np.ndarray,
    dataset: SharpFeatureDataset,
    sinkhorn_reg: float,
    compute_sinkhorn: bool,
    num_workers: int = 1,
) -> dict[str, float | None]:
    train_emd = estimated_consensus_barycenter_objective(
        support,
        weights,
        dataset.train_measures,
        solver="emd",
        num_workers=int(num_workers),
    )
    eval_emd = estimated_consensus_barycenter_objective(
        support,
        weights,
        dataset.eval_measures,
        solver="emd",
        num_workers=int(num_workers),
    )
    eval_sinkhorn = None
    if compute_sinkhorn:
        eval_sinkhorn = estimated_consensus_barycenter_objective(
            support,
            weights,
            dataset.eval_measures,
            solver="sinkhorn",
            sinkhorn_reg=float(sinkhorn_reg),
            num_workers=int(num_workers),
        )
    return {
        "source": "eval_emd",
        "runner_diagnostic_source": "train_diagnostic",
        "train_emd": float(train_emd),
        "eval_emd": float(eval_emd),
        "eval_sinkhorn": None if eval_sinkhorn is None else float(eval_sinkhorn),
    }


def line_quality_payload(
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


def empirical_measure_from_support(support: np.ndarray, weights: np.ndarray) -> DiscreteMeasure:
    return DiscreteMeasure(support=np.asarray(support, dtype=np.float64), weights=simplex_normalize(weights))


def mobility_payload(previous_support: np.ndarray, next_support: np.ndarray) -> dict[str, float]:
    return mobility_metrics(previous_support, next_support)
