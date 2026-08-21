from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.distributions import DiscreteMeasure  # noqa: E402
from decentralized_wb.experiment_artifacts import apply_override  # noqa: E402
from decentralized_wb.fixed_support import (  # noqa: E402
    DvurechenskiiAPDSGDFixedSupportRunner,
    FixedSupportDecentralizedWBRunner,
    communication_metrics,
)
from decentralized_wb.graph import build_graph_topology  # noqa: E402
from decentralized_wb.image_density import pixel_coordinate_grid  # noqa: E402
from decentralized_wb.metrics import estimated_consensus_barycenter_objective  # noqa: E402
from decentralized_wb.mixing import build_mixing_matrix, check_mixing_matrix  # noqa: E402
from decentralized_wb.mnist import images_to_grid_measures, load_mnist_digit_images  # noqa: E402
from decentralized_wb.runner import InterpolateThenGossipRunner  # noqa: E402
from decentralized_wb.visualization import render_support_to_image  # noqa: E402


MNIST_BARYCENTER_CMAP = LinearSegmentedColormap.from_list(
    "mnist_barycenter",
    [
        (0.00, "#020617"),
        (0.18, "#111827"),
        (0.38, "#1d4ed8"),
        (0.62, "#06b6d4"),
        (0.82, "#f6c453"),
        (1.00, "#fff7ed"),
    ],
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
        raise ValueError("grid_shape must be null or a two-item sequence")
    return int(value[0]), int(value[1])


def _synthetic_digit_images(*, num_images: int, image_shape: tuple[int, int], seed: int) -> np.ndarray:
    h, w = int(image_shape[0]), int(image_shape[1])
    yy, xx = np.mgrid[0:h, 0:w]
    images = []
    rng = np.random.default_rng(int(seed))
    for idx in range(int(num_images)):
        shift = 0.08 * np.sin(float(idx))
        top = np.exp(-0.5 * (np.square((yy - 0.23 * h) / (0.12 * h)) + np.square((xx - (0.50 + shift) * w) / (0.22 * w))))
        diagonal_center = 0.75 * w - 0.55 * yy
        diagonal = np.exp(-0.5 * np.square((xx - diagonal_center) / max(1.0, 0.10 * w)))
        bottom = np.exp(-0.5 * (np.square((yy - 0.78 * h) / (0.10 * h)) + np.square((xx - 0.48 * w) / (0.27 * w))))
        noise = 0.015 * rng.random((h, w))
        image = np.clip(top + diagonal + bottom + noise, 0.0, None)
        image = image / max(float(image.max()), 1e-12)
        images.append(image)
    return np.stack(images, axis=0)


def _load_measures(config: dict[str, Any]) -> tuple[list[DiscreteMeasure], dict[str, Any], float]:
    start = time.perf_counter()
    seed = int(config.get("seed", 0))
    dataset_cfg = dict(config.get("dataset", {}))
    source = str(dataset_cfg.get("source", "mnist")).lower().strip()
    num_agents = int(dataset_cfg.get("num_agents", 8))
    images_per_agent = int(dataset_cfg.get("images_per_agent", 1))
    image_shape = _grid_shape(dataset_cfg.get("image_shape", [28, 28]))
    if image_shape is None:
        raise ValueError("dataset.image_shape is required")
    total_images = num_agents * images_per_agent
    selected_indices: list[int]
    if source == "synthetic":
        images = _synthetic_digit_images(num_images=total_images, image_shape=image_shape, seed=seed)
        selected_indices = list(range(total_images))
    elif source == "mnist":
        selection = load_mnist_digit_images(
            data_dir=dataset_cfg.get("data_dir", PROJECT_ROOT / "data" / "MNIST" / "raw"),
            digit=int(dataset_cfg.get("digit", 2)),
            split=str(dataset_cfg.get("split", "train")),
            count=total_images,
            seed=seed,
        )
        images = selection.images
        selected_indices = [int(item) for item in selection.indices]
    else:
        raise ValueError("dataset.source must be synthetic or mnist")
    measures = images_to_grid_measures(
        images,
        images_per_agent=images_per_agent,
        prune_zero_pixels=bool(dataset_cfg.get("prune_zero_pixels", False)),
        density_floor=float(dataset_cfg.get("density_floor", 0.0)),
    )
    metadata = {
        "source": source,
        "digit": int(dataset_cfg.get("digit", 2)),
        "image_shape": [int(image_shape[0]), int(image_shape[1])],
        "num_agents": num_agents,
        "images_per_agent": images_per_agent,
        "selected_indices": selected_indices,
        "prune_zero_pixels": bool(dataset_cfg.get("prune_zero_pixels", False)),
        "local_support_sizes": [int(measure.size) for measure in measures],
        "original_pixel_count": int(image_shape[0] * image_shape[1]),
    }
    return measures, metadata, float(time.perf_counter() - start)


def _coarse_grid_support(num_atoms: int, *, dimension: int = 2) -> np.ndarray:
    if int(dimension) != 2:
        raise ValueError("coarse_grid initialization currently supports dimension 2")
    count = int(num_atoms)
    if count <= 0:
        raise ValueError("num_atoms must be positive")
    side = int(np.ceil(np.sqrt(float(count))))
    coords = np.linspace(0.08, 0.92, side, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(coords, coords)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    center_order = np.argsort(np.sum(np.square(points - 0.5), axis=1))
    return points[center_order[:count]].astype(np.float64, copy=True)


def _sum_metric(history: list[Any], name: str) -> float:
    return float(sum(float(item.metrics.get(name, 0.0)) for item in history))


def _simplex_normalize(weights: np.ndarray) -> np.ndarray:
    values = np.clip(np.nan_to_num(np.asarray(weights, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    total = float(values.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.full_like(values, 1.0 / float(values.shape[0]))
    return values / total


def _to_jsonable_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {str(key): float(value) for key, value in metrics.items()}


def _resolve_colormap(name: str):
    key = str(name).lower().strip().replace("-", "_")
    if key in {"mnist_barycenter", "paper_mnist", "barycenter"}:
        return MNIST_BARYCENTER_CMAP
    return plt.get_cmap(str(name))


def _write_jsonl_row(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, sort_keys=True) + "\n")
    handle.flush()


def _save_measure_arrays(round_data_dir: Path, measures: list[DiscreteMeasure]) -> dict[str, Any]:
    support_shapes = {tuple(measure.support.shape) for measure in measures}
    weight_shapes = {tuple(measure.weights.shape) for measure in measures}
    if len(support_shapes) == 1 and len(weight_shapes) == 1:
        supports_path = round_data_dir / "local_measure_supports.npy"
        weights_path = round_data_dir / "local_measure_weights.npy"
        np.save(supports_path, np.stack([measure.support for measure in measures], axis=0))
        np.save(weights_path, np.stack([measure.weights for measure in measures], axis=0))
        return {
            "storage": "dense_npy",
            "supports": supports_path.name,
            "weights": weights_path.name,
            "support_shape": list(next(iter(support_shapes))),
            "weight_shape": list(next(iter(weight_shapes))),
        }
    manifest = {
        "storage": "per_agent_npz",
        "agents": [],
    }
    for idx, measure in enumerate(measures):
        path = round_data_dir / f"local_measure_agent_{idx:03d}.npz"
        np.savez(path, support=measure.support, weights=measure.weights)
        manifest["agents"].append(
            {
                "agent": int(idx),
                "file": path.name,
                "support_shape": list(measure.support.shape),
                "weight_shape": list(measure.weights.shape),
            }
        )
    return manifest


def _open_memmap(path: Path, *, shape: tuple[int, ...]) -> np.ndarray:
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=shape)


def _flush_arrays(arrays: list[np.ndarray]) -> None:
    for array in arrays:
        flush = getattr(array, "flush", None)
        if callable(flush):
            flush()


def _storage_mode(run_cfg: dict[str, Any], *, save_round_data: bool) -> str:
    if not save_round_data:
        return "disabled"
    mode = str(run_cfg.get("storage_mode", "full")).lower().strip().replace("-", "_")
    if mode not in {"full", "checkpoint_only"}:
        raise ValueError("run.storage_mode must be full or checkpoint_only")
    return mode


def _retention_mode(run_cfg: dict[str, Any], name: str, *, storage_mode: str) -> str:
    default = "checkpoints" if storage_mode == "checkpoint_only" else "all"
    mode = str(run_cfg.get(name, default)).lower().strip().replace("-", "_")
    if mode not in {"all", "checkpoints"}:
        raise ValueError(f"run.{name} must be all or checkpoints")
    return mode


def _checkpoint_rounds(value: Any, *, total_rounds: int) -> tuple[int, ...]:
    total = int(total_rounds)
    if total < 0:
        raise ValueError("total_rounds must be nonnegative")
    if value is None:
        requested: list[int] = []
    elif isinstance(value, (list, tuple)):
        requested = [int(item) for item in value]
    else:
        raise ValueError("run.checkpoints entries must be lists of integer rounds")
    if any(item < 0 or item > total for item in requested):
        raise ValueError(f"checkpoint rounds must be between 0 and {total}")
    requested.extend([0, total])
    return tuple(sorted(set(requested)))


def _checkpoint_index(round_idx: int, checkpoint_rounds: tuple[int, ...]) -> int | None:
    round_value = int(round_idx) + 1
    positive_rounds = tuple(item for item in checkpoint_rounds if item > 0)
    try:
        return positive_rounds.index(round_value)
    except ValueError:
        return None


def _progress(
    *,
    output_dir: Path,
    method: str,
    round_idx: int,
    total_rounds: int,
    progress_every: int,
    start_time: float,
) -> None:
    if int(progress_every) <= 0:
        return
    current = int(round_idx) + 1
    if current != int(total_rounds) and current % int(progress_every) != 0:
        return
    elapsed = float(time.perf_counter() - start_time)
    payload = {
        "method": method,
        "round": current,
        "rounds": int(total_rounds),
        "elapsed_seconds": elapsed,
    }
    (output_dir / "progress.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, sort_keys=True), flush=True)


def _final_objectives(
    *,
    support: np.ndarray,
    weights: np.ndarray,
    measures: list[DiscreteMeasure],
    sinkhorn_reg: float,
    compute_sinkhorn: bool,
    num_workers: int = 1,
) -> dict[str, float | None]:
    emd = estimated_consensus_barycenter_objective(
        support,
        weights,
        measures,
        solver="emd",
        num_workers=int(num_workers),
    )
    sinkhorn = (
        estimated_consensus_barycenter_objective(
            support,
            weights,
            measures,
            solver="sinkhorn",
            sinkhorn_reg=float(sinkhorn_reg),
            num_workers=int(num_workers),
        )
        if compute_sinkhorn
        else None
    )
    return {
        "final_emd_objective": float(emd),
        "final_sinkhorn_objective": None if sinkhorn is None else float(sinkhorn),
    }


def _run_auxiliary_fixed_support(
    *,
    config: dict[str, Any],
    fixed_reference_cfg: dict[str, Any],
    measures: list[DiscreteMeasure],
    mixing: np.ndarray,
    gossip_steps: int,
    output_dir: Path,
    round_data_dir: Path,
    round_data_manifest: dict[str, Any],
    checkpoint_cfg: dict[str, Any],
    save_round_data: bool,
    storage_mode: str,
    history_mode: str,
    round_metrics_mode: str,
    save_checkpoint_node_states: bool,
    progress_every: int,
) -> dict[str, Any] | None:
    auxiliary_cfg = dict(config.get("auxiliary_fixed_support", {}))
    if not bool(auxiliary_cfg.get("enabled", False)):
        return None

    prefix = str(auxiliary_cfg.get("prefix", "fixed_78")).strip()
    if not prefix or not prefix.replace("_", "").isalnum():
        raise ValueError("auxiliary_fixed_support.prefix must contain only letters, digits, and underscores")
    if prefix in {"fixed", "free", "fixed_support", "free_support"}:
        raise ValueError("auxiliary_fixed_support.prefix conflicts with a primary method prefix")

    algorithm = str(auxiliary_cfg.get("algorithm", "emd_mirror_descent")).lower().strip().replace("-", "_")
    if algorithm not in {"emd_mirror_descent", "emd_dual_mirror_descent", "fixed_support_emd"}:
        raise ValueError("auxiliary_fixed_support.algorithm must be emd_mirror_descent")
    initialization = str(auxiliary_cfg.get("initialization", "coarse_grid")).lower().strip().replace("-", "_")
    if initialization != "coarse_grid":
        raise ValueError("auxiliary_fixed_support.initialization must be coarse_grid")

    num_atoms = int(auxiliary_cfg.get("num_atoms", 78))
    rounds = int(auxiliary_cfg.get("rounds", fixed_reference_cfg.get("rounds", 5000)))
    if num_atoms <= 0:
        raise ValueError("auxiliary_fixed_support.num_atoms must be positive")
    if rounds <= 0:
        raise ValueError("auxiliary_fixed_support.rounds must be positive")
    support = _coarse_grid_support(num_atoms, dimension=measures[0].dimension)
    checkpoint_rounds = _checkpoint_rounds(
        checkpoint_cfg.get("auxiliary_fixed_support", checkpoint_cfg.get(prefix)),
        total_rounds=rounds,
    )
    saved_rounds = tuple(item for item in checkpoint_rounds if item > 0)
    runner = FixedSupportDecentralizedWBRunner(
        measures=measures,
        fixed_support=support,
        mixing_matrix=mixing,
        gossip_steps=int(gossip_steps),
        rounds=rounds,
        step_size=float(auxiliary_cfg.get("step_size", fixed_reference_cfg.get("step_size", 0.02))),
        optimizer=str(auxiliary_cfg.get("optimizer", fixed_reference_cfg.get("optimizer", "exponentiated_gradient"))),
        require_emd_dual=bool(auxiliary_cfg.get("require_emd_dual", True)),
        allow_debug_fallback=bool(auxiliary_cfg.get("allow_debug_fallback", False)),
        emd_num_iter_max=int(auxiliary_cfg.get("emd_num_iter_max", fixed_reference_cfg.get("emd_num_iter_max", 100000))),
        emd_num_threads=int(auxiliary_cfg.get("emd_num_threads", fixed_reference_cfg.get("emd_num_threads", 1))),
        num_workers=int(
            auxiliary_cfg.get(
                "num_workers",
                dict(config.get("execution", {})).get("num_workers", fixed_reference_cfg.get("num_workers", 1)),
            )
        ),
    )

    arrays: list[np.ndarray] = []
    if save_round_data:
        np.save(round_data_dir / f"{prefix}_support.npy", support)
        np.save(round_data_dir / f"{prefix}_initial_node_weights.npy", runner.state.weights)
        manifest: dict[str, Any] = {
            "support": f"{prefix}_support.npy",
            "initial_node_weights": f"{prefix}_initial_node_weights.npy",
            "consensus_weights": f"{prefix}_consensus_weights.npy",
            "round_metrics": f"{prefix}_round_metrics.jsonl",
            "storage_mode": storage_mode,
            "checkpoint_rounds": list(checkpoint_rounds),
            "support_initialization": initialization,
            "shares_primary_graph_and_mixing": True,
        }
        if storage_mode == "full":
            consensus_by_round = _open_memmap(
                round_data_dir / f"{prefix}_consensus_weights.npy",
                shape=(rounds, num_atoms),
            )
        else:
            consensus_by_round = _open_memmap(
                round_data_dir / f"{prefix}_consensus_weights.npy",
                shape=(len(saved_rounds), num_atoms),
            )
            manifest["checkpoint_round_to_index"] = {
                str(round_value): int(index) for index, round_value in enumerate(saved_rounds)
            }
            if save_checkpoint_node_states:
                checkpoint_node_weights = _open_memmap(
                    round_data_dir / f"{prefix}_checkpoint_node_weights.npy",
                    shape=(len(saved_rounds), len(measures), num_atoms),
                )
                arrays.append(checkpoint_node_weights)
                manifest["checkpoint_node_weights"] = f"{prefix}_checkpoint_node_weights.npy"
        arrays.append(consensus_by_round)
        round_data_manifest[prefix] = manifest

    metric_path = round_data_dir / f"{prefix}_round_metrics.jsonl"
    metric_handle = metric_path.open("w", encoding="utf-8") if save_round_data else None
    history: list[dict[str, float]] = []
    gradient_sources: set[str] = set()
    support_fixed_error = 0.0
    runtime_totals = {
        "local_update_seconds": 0.0,
        "gossip_seconds": 0.0,
        "neighbor_exchange_seconds": 0.0,
        "objective_seconds": 0.0,
    }
    start = time.perf_counter()
    try:
        for _ in range(rounds):
            item = runner.step()
            round_idx = int(item.round_idx)
            elapsed_seconds = float(time.perf_counter() - start)
            consensus = _simplex_normalize(item.next_weights.mean(axis=0))
            checkpoint_idx = _checkpoint_index(round_idx, checkpoint_rounds)
            if save_round_data:
                if storage_mode == "full":
                    consensus_by_round[round_idx] = consensus
                elif checkpoint_idx is not None:
                    consensus_by_round[checkpoint_idx] = consensus
                    if save_checkpoint_node_states:
                        checkpoint_node_weights[checkpoint_idx] = item.next_weights
            metrics = _to_jsonable_metrics(item.metrics)
            auxiliary_comm_round = communication_metrics(
                mixing,
                gossip_steps=int(gossip_steps),
                rounds=1,
                payload_dim=num_atoms,
            )
            auxiliary_comm_cumulative = communication_metrics(
                mixing,
                gossip_steps=int(gossip_steps),
                rounds=round_idx + 1,
                payload_dim=num_atoms,
            )
            row = {
                "method": prefix,
                "round": round_idx,
                "runtime": {
                    "round_seconds": float(metrics.get("round_seconds", 0.0)),
                    "cumulative_elapsed_seconds": elapsed_seconds,
                },
                "gradient_sources": list(item.gradient_sources),
                "communication_payload_shape": list(item.communication_payload_shape),
                "communication_per_round": auxiliary_comm_round,
                "communication_cumulative": auxiliary_comm_cumulative,
                "computation_per_round": {
                    "emd_call_count": int(len(measures)),
                    "ot_cost_matrix_entries": int(num_atoms * sum(measure.size for measure in measures)),
                },
                "computation_cumulative": {
                    "emd_call_count": int(len(measures) * (round_idx + 1)),
                    "ot_cost_matrix_entries": int(
                        (round_idx + 1) * num_atoms * sum(measure.size for measure in measures)
                    ),
                },
                "metrics": metrics,
            }
            gradient_sources.update(str(source) for source in item.gradient_sources)
            support_fixed_error = max(support_fixed_error, float(metrics.get("support_fixed_error", 0.0)))
            for name in runtime_totals:
                runtime_totals[name] += float(metrics.get(name, 0.0))
            if history_mode == "all" or checkpoint_idx is not None:
                history.append(
                    {
                        "round": round_idx,
                        **metrics,
                        "cumulative_elapsed_seconds": elapsed_seconds,
                    }
                )
            if metric_handle is not None and (round_metrics_mode == "all" or checkpoint_idx is not None):
                _write_jsonl_row(metric_handle, row)
            _progress(
                output_dir=output_dir,
                method=prefix,
                round_idx=round_idx,
                total_rounds=rounds,
                progress_every=progress_every,
                start_time=start,
            )
    finally:
        if metric_handle is not None:
            metric_handle.close()
        _flush_arrays(arrays)
    runtime_seconds = float(time.perf_counter() - start)

    consensus_weights = _simplex_normalize(runner.state.weights.mean(axis=0))
    evaluation_start = time.perf_counter()
    final_emd_objective = estimated_consensus_barycenter_objective(
        support,
        consensus_weights,
        measures,
        solver="emd",
        num_workers=int(dict(config.get("execution", {})).get("num_workers", 1)),
    )
    evaluation_seconds = float(time.perf_counter() - evaluation_start)
    local_support_total = int(sum(measure.size for measure in measures))
    communication = communication_metrics(
        mixing,
        gossip_steps=int(gossip_steps),
        rounds=rounds,
        payload_dim=num_atoms,
    )
    gradient_source = next(iter(gradient_sources)) if len(gradient_sources) == 1 else "mixed"
    method = {
        "name": f"Fixed-support decentralized WB (support size {num_atoms})",
        "inspired_by": "Dvurechenskii et al. 2018 fixed-support formulation",
        "support_count": num_atoms,
        "rounds": rounds,
        "optimizer": str(auxiliary_cfg.get("optimizer", fixed_reference_cfg.get("optimizer", "exponentiated_gradient"))),
        "transport_oracle": "pot_emd_dual",
        "gradient_source": gradient_source,
        "support_initialization": initialization,
        "support_fixed_error": support_fixed_error,
        "shares_primary_graph_and_mixing": True,
        "communication": communication,
        "computation": {
            "emd_call_count": int(len(measures) * rounds),
            "ot_cost_matrix_entries": int(rounds * num_atoms * local_support_total),
            "theoretical_proxy": "num_agents * fixed_rounds * fixed_support_size * local_support_size when local sizes are equal",
        },
        "runtime": {
            "total_seconds": runtime_seconds,
            "evaluation_seconds": evaluation_seconds,
            **runtime_totals,
        },
        "history": history,
        "final_emd_objective": float(final_emd_objective),
        "final_sinkhorn_objective": None,
    }
    return {
        "prefix": prefix,
        "method": method,
        "runtime_by_phase": {
            f"{prefix}_seconds": runtime_seconds,
            f"{prefix}_evaluation_seconds": evaluation_seconds,
        },
    }


def _method_card(title: str, method: dict[str, Any], *, original_pixel_count: int) -> str:
    communication = method["communication"]
    computation = method["computation"]
    cost_entries = int(computation.get("ot_cost_matrix_entries", 0))
    if cost_entries == 0:
        cost_entries = int(computation.get("softmax_cost_entries", 0))
    return "\n".join(
        [
            title,
            f"orig pixels: {int(original_pixel_count)}",
            f"support: {method['support_count']}",
            f"rounds: {method['rounds']}",
            f"comm scalars: {communication['communication_scalars']}",
            f"cost entries: {cost_entries}",
            f"final EMD: {method['final_emd_objective']:.4g}",
        ]
    )


def _save_figure(
    *,
    output_dir: Path,
    fixed_image: np.ndarray,
    free_image: np.ndarray,
    free_support: np.ndarray,
    metrics: dict[str, Any],
    image_extent: tuple[float, float, float, float],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "fixed_vs_free_mnist.png"
    cmap = _resolve_colormap(metrics.get("visualization", {}).get("cmap", "mnist_barycenter"))
    fig = plt.figure(figsize=(9.5, 5.6), dpi=180, facecolor="#fbfaf7")
    grid = fig.add_gridspec(2, 2, height_ratios=[3.1, 1.35], hspace=0.22, wspace=0.18)
    fixed_ax = fig.add_subplot(grid[0, 0])
    free_ax = fig.add_subplot(grid[0, 1])
    fixed_ax.imshow(fixed_image, cmap=cmap, vmin=0.0, vmax=1.0, origin="upper", interpolation="nearest")
    fixed_ax.set_title("Fixed-support decentralized WB", fontsize=13, fontweight="bold", color="#111827")
    free_ax.imshow(free_image, cmap=cmap, vmin=0.0, vmax=1.0, origin="lower", extent=image_extent, interpolation="nearest")
    free_ax.set_title("Our free-support ITG", fontsize=13, fontweight="bold", color="#111827")
    for ax in (fixed_ax, free_ax):
        ax.set_facecolor("#020617")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)
            spine.set_color("#d1d5db")
    fixed_card = fig.add_subplot(grid[1, 0])
    free_card = fig.add_subplot(grid[1, 1])
    for ax, key, title in (
        (fixed_card, "fixed_support", "Fixed-support"),
        (free_card, "free_support", "Free-support ITG"),
    ):
        ax.axis("off")
        ax.text(
            0.02,
            0.98,
            _method_card(
                title,
                metrics["methods"][key],
                original_pixel_count=int(metrics["dataset"]["original_pixel_count"]),
            ),
            va="top",
            ha="left",
            fontsize=9.5,
            family="DejaVu Sans Mono",
            color="#111827",
        )
    fig.suptitle(
        "MNIST barycenter cost-quality comparison (not equal-round comparison)",
        fontsize=14,
        fontweight="bold",
        color="#111827",
        y=0.985,
    )
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MNIST fixed-support WB vs free-support ITG comparison.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "mnist_fixed_vs_free_quick.yaml")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--override", action="append", default=[], help="Override config value with dotted key=value.")
    args = parser.parse_args()
    total_start = time.perf_counter()
    config = _load_config(args.config)
    for override in args.override:
        apply_override(config, override)
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)
    execution_cfg = dict(config.get("execution", {}))
    execution_cfg.setdefault("num_workers", 1)
    execution_cfg.setdefault("ot_num_threads", 1)
    execution_cfg.setdefault("ordered_agent_reduction", True)
    execution_cfg.setdefault("compute_gossip_equivalence", True)
    execution_cfg["num_workers"] = int(execution_cfg["num_workers"])
    execution_cfg["ot_num_threads"] = int(execution_cfg["ot_num_threads"])
    execution_cfg["ordered_agent_reduction"] = bool(execution_cfg["ordered_agent_reduction"])
    execution_cfg["compute_gossip_equivalence"] = bool(execution_cfg["compute_gossip_equivalence"])
    if execution_cfg["num_workers"] <= 0 or execution_cfg["ot_num_threads"] <= 0:
        raise ValueError("execution worker and OT thread counts must be positive")
    if not execution_cfg["ordered_agent_reduction"]:
        raise ValueError("execution.ordered_agent_reduction must be true")
    config["execution"] = execution_cfg
    seed = int(config.get("seed", 0))
    output_dir = Path(config.get("output_dir", PROJECT_ROOT / "outputs" / "mnist_fixed_vs_free"))
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = dict(config.get("run", {}))
    progress_every = int(run_cfg.get("progress_every", 0))
    save_round_data = bool(run_cfg.get("save_round_data", True))
    round_data_name = str(run_cfg.get("round_data_dir", "round_data"))
    round_data_dir = output_dir / round_data_name
    storage_mode = _storage_mode(run_cfg, save_round_data=save_round_data)
    history_mode = _retention_mode(run_cfg, "history_mode", storage_mode=storage_mode)
    round_metrics_mode = _retention_mode(run_cfg, "round_metrics_mode", storage_mode=storage_mode)
    checkpoint_cfg = dict(run_cfg.get("checkpoints", {}))
    save_checkpoint_node_states = bool(run_cfg.get("save_checkpoint_node_states", True))
    if save_round_data:
        round_data_dir.mkdir(parents=True, exist_ok=True)

    measures, dataset_metadata, data_loading_seconds = _load_measures(config)
    graph_start = time.perf_counter()
    graph_cfg = dict(config.get("graph", {}))
    mixing_cfg = dict(config.get("mixing", {}))
    adjacency = build_graph_topology(
        len(measures),
        str(graph_cfg.get("topology", "ring")),
        grid_shape=_grid_shape(graph_cfg.get("grid_shape")),
        edge_prob=graph_cfg.get("edge_prob"),
        seed=seed,
    )
    mixing = build_mixing_matrix(adjacency, method=str(mixing_cfg.get("method", "metropolis")))
    graph_setup_seconds = time.perf_counter() - graph_start
    gossip_steps = int(mixing_cfg.get("gossip_steps", 3))
    round_data_manifest: dict[str, Any] = {
        "enabled": save_round_data,
        "directory": round_data_name,
        "storage_mode": storage_mode,
        "history_mode": history_mode,
        "round_metrics_mode": round_metrics_mode,
        "files": {},
    }
    if save_round_data:
        np.save(round_data_dir / "adjacency.npy", adjacency)
        np.save(round_data_dir / "mixing_matrix.npy", mixing)
        round_data_manifest["files"]["adjacency"] = "adjacency.npy"
        round_data_manifest["files"]["mixing_matrix"] = "mixing_matrix.npy"
        round_data_manifest["local_measures"] = _save_measure_arrays(round_data_dir, measures)

    fixed_cfg = dict(config.get("fixed_support", {}))
    fixed_rounds = int(fixed_cfg.get("rounds", 20))
    fixed_checkpoint_rounds = _checkpoint_rounds(
        checkpoint_cfg.get("fixed_support"),
        total_rounds=fixed_rounds,
    )
    fixed_saved_rounds = tuple(item for item in fixed_checkpoint_rounds if item > 0)
    fixed_support = pixel_coordinate_grid(tuple(dataset_metadata["image_shape"]))
    fixed_algorithm = str(fixed_cfg.get("algorithm", "emd_mirror_descent")).lower().strip().replace("-", "_")
    fixed_start = time.perf_counter()
    if fixed_algorithm in {"dvurechenskii_apdsgd", "dvurechenskii_algorithm_2", "apdsgd"}:
        fixed_algorithm = "dvurechenskii_apdsgd"
        fixed_runner = DvurechenskiiAPDSGDFixedSupportRunner(
            measures=measures,
            fixed_support=fixed_support,
            adjacency_matrix=adjacency,
            rounds=fixed_rounds,
            gamma=float(fixed_cfg.get("gamma", 0.1)),
            batch_size=int(fixed_cfg.get("batch_size", 100)),
            node_batch_size=int(fixed_cfg.get("node_batch_size", 32)),
            seed=int(fixed_cfg.get("seed", seed)),
        )
        fixed_communication_matrix = adjacency
        fixed_communication_gossip_steps = 1
    elif fixed_algorithm in {"emd_mirror_descent", "emd_dual_mirror_descent", "fixed_support_emd"}:
        fixed_algorithm = "emd_mirror_descent"
        fixed_runner = FixedSupportDecentralizedWBRunner(
            measures=measures,
            fixed_support=fixed_support,
            mixing_matrix=mixing,
            gossip_steps=gossip_steps,
            rounds=fixed_rounds,
            step_size=float(fixed_cfg.get("step_size", 0.05)),
            optimizer=str(fixed_cfg.get("optimizer", "exponentiated_gradient")),
            require_emd_dual=bool(fixed_cfg.get("require_emd_dual", True)),
            allow_debug_fallback=bool(fixed_cfg.get("allow_debug_fallback", False)),
            emd_num_iter_max=int(fixed_cfg.get("emd_num_iter_max", 100000)),
            emd_num_threads=int(fixed_cfg.get("emd_num_threads", 1)),
            num_workers=int(fixed_cfg.get("num_workers", execution_cfg["num_workers"])),
        )
        fixed_communication_matrix = mixing
        fixed_communication_gossip_steps = gossip_steps
    else:
        raise ValueError("fixed_support.algorithm must be emd_mirror_descent or dvurechenskii_apdsgd")
    fixed_history: list[dict[str, float]] = []
    fixed_round_metric_rows: list[dict[str, Any]] = []
    fixed_arrays: list[np.ndarray] = []
    if save_round_data:
        np.save(round_data_dir / "fixed_support.npy", fixed_support)
        np.save(round_data_dir / "fixed_initial_node_weights.npy", fixed_runner.state.weights)
        fixed_manifest: dict[str, Any] = {
            "support": "fixed_support.npy",
            "initial_node_weights": "fixed_initial_node_weights.npy",
            "consensus_weights": "fixed_consensus_weights.npy",
            "round_metrics": "fixed_round_metrics.jsonl",
            "storage_mode": storage_mode,
            "checkpoint_rounds": list(fixed_checkpoint_rounds),
        }
        if storage_mode == "full":
            fixed_previous_weights = _open_memmap(
                round_data_dir / "fixed_previous_node_weights.npy",
                shape=(fixed_rounds, len(measures), fixed_support.shape[0]),
            )
            fixed_local_weights = _open_memmap(
                round_data_dir / "fixed_local_node_weights.npy",
                shape=(fixed_rounds, len(measures), fixed_support.shape[0]),
            )
            fixed_next_weights = _open_memmap(
                round_data_dir / "fixed_next_node_weights.npy",
                shape=(fixed_rounds, len(measures), fixed_support.shape[0]),
            )
            fixed_consensus_weights_by_round = _open_memmap(
                round_data_dir / "fixed_consensus_weights.npy",
                shape=(fixed_rounds, fixed_support.shape[0]),
            )
            fixed_arrays.extend(
                [fixed_previous_weights, fixed_local_weights, fixed_next_weights, fixed_consensus_weights_by_round]
            )
            fixed_manifest.update(
                {
                    "previous_node_weights": "fixed_previous_node_weights.npy",
                    "local_node_weights": "fixed_local_node_weights.npy",
                    "next_node_weights": "fixed_next_node_weights.npy",
                }
            )
        else:
            fixed_consensus_weights_by_round = _open_memmap(
                round_data_dir / "fixed_consensus_weights.npy",
                shape=(len(fixed_saved_rounds), fixed_support.shape[0]),
            )
            fixed_arrays.append(fixed_consensus_weights_by_round)
            fixed_manifest["checkpoint_round_to_index"] = {
                str(round_value): int(index) for index, round_value in enumerate(fixed_saved_rounds)
            }
            if save_checkpoint_node_states:
                fixed_checkpoint_node_weights = _open_memmap(
                    round_data_dir / "fixed_checkpoint_node_weights.npy",
                    shape=(len(fixed_saved_rounds), len(measures), fixed_support.shape[0]),
                )
                fixed_arrays.append(fixed_checkpoint_node_weights)
                fixed_manifest["checkpoint_node_weights"] = "fixed_checkpoint_node_weights.npy"
        round_data_manifest["fixed_support"] = fixed_manifest
    fixed_metric_path = round_data_dir / "fixed_round_metrics.jsonl"
    fixed_metric_handle = fixed_metric_path.open("w", encoding="utf-8") if save_round_data else None
    try:
        for _ in range(fixed_rounds):
            round_result = fixed_runner.step()
            round_idx = int(round_result.round_idx)
            fixed_elapsed_seconds = float(time.perf_counter() - fixed_start)
            consensus = _simplex_normalize(round_result.next_weights.mean(axis=0))
            fixed_checkpoint_idx = _checkpoint_index(round_idx, fixed_checkpoint_rounds)
            if save_round_data:
                if storage_mode == "full":
                    fixed_previous_weights[round_idx] = round_result.previous_weights
                    fixed_local_weights[round_idx] = round_result.local_weights
                    fixed_next_weights[round_idx] = round_result.next_weights
                    fixed_consensus_weights_by_round[round_idx] = consensus
                elif fixed_checkpoint_idx is not None:
                    fixed_consensus_weights_by_round[fixed_checkpoint_idx] = consensus
                    if save_checkpoint_node_states:
                        fixed_checkpoint_node_weights[fixed_checkpoint_idx] = round_result.next_weights
            fixed_comm_round = communication_metrics(
                fixed_communication_matrix,
                gossip_steps=fixed_communication_gossip_steps,
                rounds=1,
                payload_dim=fixed_support.shape[0],
            )
            fixed_comm_cumulative = communication_metrics(
                fixed_communication_matrix,
                gossip_steps=fixed_communication_gossip_steps,
                rounds=round_idx + 1,
                payload_dim=fixed_support.shape[0],
            )
            if fixed_algorithm == "dvurechenskii_apdsgd":
                fixed_computation_per_round = {
                    "emd_call_count": 0,
                    "ot_cost_matrix_entries": 0,
                    "stochastic_sample_count": int(round_result.metrics["sample_count"]),
                    "softmax_cost_entries": int(round_result.metrics["softmax_cost_entries"]),
                }
                fixed_computation_cumulative = {
                    "emd_call_count": 0,
                    "ot_cost_matrix_entries": 0,
                    "stochastic_sample_count": int(
                        sum(row["metrics"]["sample_count"] for row in fixed_round_metric_rows)
                        + round_result.metrics["sample_count"]
                    ),
                    "softmax_cost_entries": int(
                        sum(row["metrics"]["softmax_cost_entries"] for row in fixed_round_metric_rows)
                        + round_result.metrics["softmax_cost_entries"]
                    ),
                }
            else:
                fixed_computation_per_round = {
                    "emd_call_count": int(len(measures)),
                    "ot_cost_matrix_entries": int(fixed_support.shape[0] * sum(measure.size for measure in measures)),
                }
                fixed_computation_cumulative = {
                    "emd_call_count": int(len(measures) * (round_idx + 1)),
                    "ot_cost_matrix_entries": int((round_idx + 1) * fixed_support.shape[0] * sum(measure.size for measure in measures)),
                }
            fixed_metric_row = {
                "method": "fixed_support",
                "round": round_idx,
                "runtime": {
                    "round_seconds": float(round_result.metrics.get("round_seconds", 0.0)),
                    "cumulative_elapsed_seconds": fixed_elapsed_seconds,
                },
                "algorithm": fixed_algorithm,
                "gradient_sources": list(round_result.gradient_sources),
                "communication_payload_shape": list(round_result.communication_payload_shape),
                "communication_per_round": fixed_comm_round,
                "communication_cumulative": fixed_comm_cumulative,
                "computation_per_round": fixed_computation_per_round,
                "computation_cumulative": fixed_computation_cumulative,
                "metrics": _to_jsonable_metrics(round_result.metrics),
            }
            fixed_round_metric_rows.append(fixed_metric_row)
            if history_mode == "all" or fixed_checkpoint_idx is not None:
                fixed_history.append(
                    {
                        "round": round_idx,
                        **_to_jsonable_metrics(round_result.metrics),
                        "cumulative_elapsed_seconds": fixed_elapsed_seconds,
                    }
                )
            if fixed_metric_handle is not None and (round_metrics_mode == "all" or fixed_checkpoint_idx is not None):
                _write_jsonl_row(fixed_metric_handle, fixed_metric_row)
            _progress(
                output_dir=output_dir,
                method="fixed_support",
                round_idx=round_idx,
                total_rounds=fixed_rounds,
                progress_every=progress_every,
                start_time=fixed_start,
            )
    finally:
        if fixed_metric_handle is not None:
            fixed_metric_handle.close()
        _flush_arrays(fixed_arrays)
    fixed_consensus_weights = _simplex_normalize(fixed_runner.state.weights.mean(axis=0))
    fixed_support_final = np.array(fixed_runner.fixed_support, dtype=np.float64, copy=True)
    fixed_seconds = time.perf_counter() - fixed_start

    auxiliary_fixed_support = _run_auxiliary_fixed_support(
        config=config,
        fixed_reference_cfg=fixed_cfg,
        measures=measures,
        mixing=mixing,
        gossip_steps=gossip_steps,
        output_dir=output_dir,
        round_data_dir=round_data_dir,
        round_data_manifest=round_data_manifest,
        checkpoint_cfg=checkpoint_cfg,
        save_round_data=save_round_data,
        storage_mode=storage_mode,
        history_mode=history_mode,
        round_metrics_mode=round_metrics_mode,
        save_checkpoint_node_states=save_checkpoint_node_states,
        progress_every=progress_every,
    )

    free_cfg = dict(config.get("free_support", {}))
    free_rounds = int(free_cfg.get("rounds", 20))
    free_checkpoint_rounds = _checkpoint_rounds(
        checkpoint_cfg.get("free_support"),
        total_rounds=free_rounds,
    )
    free_saved_rounds = tuple(item for item in free_checkpoint_rounds if item > 0)
    num_atoms = int(free_cfg.get("num_atoms", 100))
    free_initial = _coarse_grid_support(num_atoms, dimension=fixed_support.shape[1])
    free_start = time.perf_counter()
    free_runner = InterpolateThenGossipRunner(
        measures=measures,
        initial_support=free_initial,
        mixing_matrix=mixing,
        gossip_steps=gossip_steps,
        rounds=free_rounds,
        eta=float(free_cfg.get("eta", 0.9)),
        solver=str(free_cfg.get("solver", "emd")),
        sinkhorn_reg=float(free_cfg.get("sinkhorn_reg", 0.05)),
        num_workers=int(free_cfg.get("num_workers", execution_cfg["num_workers"])),
        compute_gossip_equivalence=bool(
            free_cfg.get("compute_gossip_equivalence", execution_cfg["compute_gossip_equivalence"])
        ),
    )
    free_history: list[dict[str, float]] = []
    free_arrays: list[np.ndarray] = []
    if save_round_data:
        np.save(round_data_dir / "free_initial_support.npy", free_initial)
        np.save(round_data_dir / "free_initial_node_supports.npy", free_runner.state.supports)
        np.save(round_data_dir / "free_weights.npy", free_runner.state.weights)
        free_manifest: dict[str, Any] = {
            "initial_support": "free_initial_support.npy",
            "initial_node_supports": "free_initial_node_supports.npy",
            "weights": "free_weights.npy",
            "consensus_support": "free_consensus_support.npy",
            "round_metrics": "free_round_metrics.jsonl",
            "storage_mode": storage_mode,
            "checkpoint_rounds": list(free_checkpoint_rounds),
        }
        if storage_mode == "full":
            free_previous_supports = _open_memmap(
                round_data_dir / "free_previous_node_supports.npy",
                shape=(free_rounds, len(measures), num_atoms, fixed_support.shape[1]),
            )
            free_interpolated_supports = _open_memmap(
                round_data_dir / "free_interpolated_node_supports.npy",
                shape=(free_rounds, len(measures), num_atoms, fixed_support.shape[1]),
            )
            free_next_supports = _open_memmap(
                round_data_dir / "free_next_node_supports.npy",
                shape=(free_rounds, len(measures), num_atoms, fixed_support.shape[1]),
            )
            free_consensus_support_by_round = _open_memmap(
                round_data_dir / "free_consensus_support.npy",
                shape=(free_rounds, num_atoms, fixed_support.shape[1]),
            )
            free_arrays.extend(
                [free_previous_supports, free_interpolated_supports, free_next_supports, free_consensus_support_by_round]
            )
            free_manifest.update(
                {
                    "previous_node_supports": "free_previous_node_supports.npy",
                    "interpolated_node_supports": "free_interpolated_node_supports.npy",
                    "next_node_supports": "free_next_node_supports.npy",
                }
            )
        else:
            free_consensus_support_by_round = _open_memmap(
                round_data_dir / "free_consensus_support.npy",
                shape=(len(free_saved_rounds), num_atoms, fixed_support.shape[1]),
            )
            free_arrays.append(free_consensus_support_by_round)
            free_manifest["checkpoint_round_to_index"] = {
                str(round_value): int(index) for index, round_value in enumerate(free_saved_rounds)
            }
            if save_checkpoint_node_states:
                free_checkpoint_node_supports = _open_memmap(
                    round_data_dir / "free_checkpoint_node_supports.npy",
                    shape=(len(free_saved_rounds), len(measures), num_atoms, fixed_support.shape[1]),
                )
                free_arrays.append(free_checkpoint_node_supports)
                free_manifest["checkpoint_node_supports"] = "free_checkpoint_node_supports.npy"
        round_data_manifest["free_support"] = free_manifest
    free_metric_path = round_data_dir / "free_round_metrics.jsonl"
    free_metric_handle = free_metric_path.open("w", encoding="utf-8") if save_round_data else None
    try:
        for _ in range(free_rounds):
            round_result = free_runner.step()
            round_idx = int(round_result.round_idx)
            free_elapsed_seconds = float(time.perf_counter() - free_start)
            consensus_support = np.asarray(round_result.next_supports, dtype=np.float64).mean(axis=0)
            free_checkpoint_idx = _checkpoint_index(round_idx, free_checkpoint_rounds)
            if save_round_data:
                if storage_mode == "full":
                    free_previous_supports[round_idx] = round_result.previous_supports
                    free_interpolated_supports[round_idx] = round_result.interpolated_supports
                    free_next_supports[round_idx] = round_result.next_supports
                    free_consensus_support_by_round[round_idx] = consensus_support
                elif free_checkpoint_idx is not None:
                    free_consensus_support_by_round[free_checkpoint_idx] = consensus_support
                    if save_checkpoint_node_states:
                        free_checkpoint_node_supports[free_checkpoint_idx] = round_result.next_supports
            free_comm_round = communication_metrics(mixing, gossip_steps=gossip_steps, rounds=1, payload_dim=num_atoms * fixed_support.shape[1])
            free_comm_cumulative = communication_metrics(
                mixing,
                gossip_steps=gossip_steps,
                rounds=round_idx + 1,
                payload_dim=num_atoms * fixed_support.shape[1],
            )
            free_metric_row = {
                "method": "free_support",
                "round": round_idx,
                "runtime": {
                    "cumulative_elapsed_seconds": free_elapsed_seconds,
                },
                "algorithm_variant": round_result.algorithm_variant,
                "eta": float(round_result.eta),
                "communication_payload_shape": list(round_result.communication_payload_shape),
                "communication_per_round": free_comm_round,
                "communication_cumulative": free_comm_cumulative,
                "computation_per_round": {
                    "emd_call_count": int(len(measures)),
                    "ot_cost_matrix_entries": int(num_atoms * sum(measure.size for measure in measures)),
                },
                "computation_cumulative": {
                    "emd_call_count": int(len(measures) * (round_idx + 1)),
                    "ot_cost_matrix_entries": int((round_idx + 1) * num_atoms * sum(measure.size for measure in measures)),
                },
                "metrics": _to_jsonable_metrics(round_result.metrics),
            }
            if history_mode == "all" or free_checkpoint_idx is not None:
                free_history.append(
                    {
                        "round": round_idx,
                        **_to_jsonable_metrics(round_result.metrics),
                        "cumulative_elapsed_seconds": free_elapsed_seconds,
                    }
                )
            if free_metric_handle is not None and (round_metrics_mode == "all" or free_checkpoint_idx is not None):
                _write_jsonl_row(free_metric_handle, free_metric_row)
            _progress(
                output_dir=output_dir,
                method="free_support",
                round_idx=round_idx,
                total_rounds=free_rounds,
                progress_every=progress_every,
                start_time=free_start,
            )
    finally:
        if free_metric_handle is not None:
            free_metric_handle.close()
        _flush_arrays(free_arrays)
    free_seconds = time.perf_counter() - free_start

    eval_start = time.perf_counter()
    free_consensus_support = np.asarray(free_runner.state.supports, dtype=np.float64).mean(axis=0)
    free_weights = np.asarray(free_runner.state.weights, dtype=np.float64)
    eval_cfg = dict(config.get("evaluation", {}))
    sinkhorn_reg = float(eval_cfg.get("sinkhorn_reg", free_cfg.get("sinkhorn_reg", 0.05)))
    compute_sinkhorn = bool(eval_cfg.get("compute_sinkhorn_objective", False))
    fixed_objectives = _final_objectives(
        support=fixed_support_final,
        weights=fixed_consensus_weights,
        measures=measures,
        sinkhorn_reg=sinkhorn_reg,
        compute_sinkhorn=compute_sinkhorn,
        num_workers=int(execution_cfg["num_workers"]),
    )
    free_objectives = _final_objectives(
        support=free_consensus_support,
        weights=free_weights,
        measures=measures,
        sinkhorn_reg=sinkhorn_reg,
        compute_sinkhorn=compute_sinkhorn,
        num_workers=int(execution_cfg["num_workers"]),
    )
    evaluation_seconds = time.perf_counter() - eval_start

    local_support_total = int(sum(measure.size for measure in measures))
    fixed_payload_dim = int(fixed_support.shape[0])
    free_payload_dim = int(num_atoms * fixed_support.shape[1])
    fixed_comm = communication_metrics(
        fixed_communication_matrix,
        gossip_steps=fixed_communication_gossip_steps,
        rounds=fixed_rounds,
        payload_dim=fixed_payload_dim,
    )
    free_comm = communication_metrics(mixing, gossip_steps=gossip_steps, rounds=free_rounds, payload_dim=free_payload_dim)
    fixed_gradient_sources = sorted({source for row in fixed_round_metric_rows for source in row["gradient_sources"]})
    fixed_gradient_source = fixed_gradient_sources[0] if len(fixed_gradient_sources) == 1 else "mixed"

    if fixed_algorithm == "dvurechenskii_apdsgd":
        fixed_computation = {
            "emd_call_count": 0,
            "ot_cost_matrix_entries": 0,
            "stochastic_sample_count": int(sum(row["computation_per_round"]["stochastic_sample_count"] for row in fixed_round_metric_rows)),
            "softmax_cost_entries": int(sum(row["computation_per_round"]["softmax_cost_entries"] for row in fixed_round_metric_rows)),
            "theoretical_proxy": "num_agents * fixed_rounds * batch_size * fixed_support_size",
        }
        fixed_optimizer = "accelerated_primal_dual_stochastic_gradient"
        fixed_algorithm_metadata = {
            "algorithm": fixed_algorithm,
            "algorithm_reference": "Dvurechenskii et al. 2018 Algorithm 2 fixed-support entropic APDSGD formulation",
            "gamma": float(fixed_cfg.get("gamma", 0.1)),
            "batch_size": int(fixed_cfg.get("batch_size", 100)),
            "node_batch_size": int(fixed_cfg.get("node_batch_size", 32)),
            "is_algorithm_2_style_implementation": True,
            "is_exact_fig3_reproduction": False,
        }
    else:
        fixed_computation = {
            "emd_call_count": int(len(measures) * fixed_rounds),
            "ot_cost_matrix_entries": int(fixed_rounds * fixed_support.shape[0] * local_support_total),
            "theoretical_proxy": "num_agents * fixed_rounds * fixed_support_size * local_support_size when local sizes are equal",
        }
        fixed_optimizer = str(fixed_cfg.get("optimizer", "exponentiated_gradient"))
        fixed_algorithm_metadata = {
            "algorithm": fixed_algorithm,
            "is_algorithm_2_style_implementation": False,
            "is_exact_fig3_reproduction": False,
        }

    methods: dict[str, Any] = {
        "fixed_support": {
            "name": "Fixed-support decentralized WB",
            "inspired_by": "Dvurechenskii et al. 2018 fixed-support formulation",
            "is_full_algorithm_4_reproduction": False,
            **fixed_algorithm_metadata,
            "support_count": int(fixed_support.shape[0]),
            "rounds": fixed_rounds,
            "optimizer": fixed_optimizer,
            "transport_oracle": "entropic_stochastic_softmax" if fixed_algorithm == "dvurechenskii_apdsgd" else "pot_emd_dual",
            "gradient_source": fixed_gradient_source,
            "support_fixed_error": float(max((row["metrics"]["support_fixed_error"] for row in fixed_round_metric_rows), default=0.0)),
            "communication": fixed_comm,
            "computation": fixed_computation,
            "runtime": {
                "total_seconds": float(fixed_seconds),
                "local_update_seconds": sum(float(row["metrics"].get("local_update_seconds", 0.0)) for row in fixed_round_metric_rows),
                "gossip_seconds": sum(float(row["metrics"].get("gossip_seconds", 0.0)) for row in fixed_round_metric_rows),
                "neighbor_exchange_seconds": sum(float(row["metrics"].get("neighbor_exchange_seconds", 0.0)) for row in fixed_round_metric_rows),
                "objective_seconds": sum(float(row["metrics"].get("objective_seconds", 0.0)) for row in fixed_round_metric_rows),
            },
            "history": fixed_history,
            **fixed_objectives,
        },
        "free_support": {
            "name": "Our free-support ITG",
            "support_count": int(num_atoms),
            "rounds": free_rounds,
            "solver": str(free_cfg.get("solver", "emd")),
            "weights": "uniform",
            "communication": free_comm,
            "computation": {
                "emd_call_count": int(len(measures) * free_rounds),
                "ot_cost_matrix_entries": int(free_rounds * num_atoms * local_support_total),
                "theoretical_proxy": "num_agents * free_rounds * num_atoms * local_support_size when local sizes are equal",
            },
            "runtime": {
                "total_seconds": float(free_seconds),
            },
            "history": free_history,
            **free_objectives,
        },
    }
    if auxiliary_fixed_support is not None:
        methods[str(auxiliary_fixed_support["prefix"])] = dict(auxiliary_fixed_support["method"])
    runtime_by_phase = {
        "data_loading_seconds": float(data_loading_seconds),
        "graph_setup_seconds": float(graph_setup_seconds),
        "fixed_support_seconds": float(fixed_seconds),
        "free_support_itg_seconds": float(free_seconds),
        "evaluation_seconds": float(evaluation_seconds),
    }
    if auxiliary_fixed_support is not None:
        runtime_by_phase.update(dict(auxiliary_fixed_support["runtime_by_phase"]))

    viz_start = time.perf_counter()
    fixed_image = fixed_consensus_weights.reshape(tuple(dataset_metadata["image_shape"]))
    fixed_image = fixed_image / max(float(fixed_image.max()), 1e-12)
    viz_cfg = dict(config.get("visualization", {}))
    image_size = int(viz_cfg.get("image_size", dataset_metadata["image_shape"][0]))
    splat_bandwidth = float(viz_cfg.get("splat_bandwidth", 0.06))
    image_extent = (0.0, 1.0, 0.0, 1.0)
    free_image = render_support_to_image(
        free_consensus_support,
        weights=free_weights,
        image_size=image_size,
        bandwidth=splat_bandwidth,
        extent=image_extent,
    )
    metrics = {
        "comparison_type": "cost_quality_not_equal_rounds",
        "caption_note": "Cost-quality comparison: fixed-support baseline and free-support ITG use different optimization rounds.",
        "seed": seed,
        "dataset": dataset_metadata,
        "graph": {
            "topology": str(graph_cfg.get("topology", "ring")),
            "edge_prob": None if graph_cfg.get("edge_prob") is None else float(graph_cfg.get("edge_prob")),
            "grid_shape": None if graph_cfg.get("grid_shape") is None else list(_grid_shape(graph_cfg.get("grid_shape"))),
            "num_nodes": int(len(measures)),
            "note": "Paper Fig. 3 uses an Erdos-Renyi graph; this config records the chosen edge probability.",
        },
        "visualization": {
            "cmap": str(viz_cfg.get("cmap", "mnist_barycenter")),
            "image_size": int(image_size),
            "splat_bandwidth": float(splat_bandwidth),
        },
        "mixing_diagnostics": check_mixing_matrix(mixing, adjacency=adjacency),
        "execution": dict(execution_cfg),
        "methods": methods,
        "round_runtime_measurement": {
            "recorded": True,
            "clock": "time.perf_counter",
            "semantics": "cumulative elapsed wall-clock from the start of each method loop; includes the method step and excludes final evaluation/rendering",
            "field": "round_data.*_round_metrics.jsonl.runtime.cumulative_elapsed_seconds",
        },
        "runtime_by_phase": runtime_by_phase,
        "round_data": round_data_manifest,
    }
    figure_path = _save_figure(
        output_dir=output_dir,
        fixed_image=fixed_image,
        free_image=free_image,
        free_support=free_consensus_support,
        metrics=metrics,
        image_extent=image_extent,
    )
    rendering_seconds = time.perf_counter() - viz_start
    metrics["runtime_by_phase"]["rendering_seconds"] = float(rendering_seconds)
    metrics["runtime_by_phase"]["total_seconds"] = float(time.perf_counter() - total_start)
    if save_round_data:
        round_data_manifest["files"]["manifest"] = "manifest.json"
        (round_data_dir / "manifest.json").write_text(json.dumps(round_data_manifest, indent=2, sort_keys=True), encoding="utf-8")

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"figure": str(figure_path), "metrics": str(metrics_path)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
