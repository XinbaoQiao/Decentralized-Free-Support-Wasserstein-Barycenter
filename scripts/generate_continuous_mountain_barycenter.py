from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import ot


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.distributions import DiscreteMeasure  # noqa: E402
from decentralized_wb.metrics import estimated_consensus_barycenter_objective  # noqa: E402
from decentralized_wb.visualization import (  # noqa: E402
    CachedSimulation,
    build_demo_adjacency,
    run_cached_interpolate_then_gossip,
)


DEFAULT_SEED = 42
DEFAULT_NUM_NODES = 5
DEFAULT_NUM_SUPPORT = 220
DEFAULT_LOCAL_MEASURE_SIZE = 760
DEFAULT_ROUNDS = 18
DEFAULT_GOSSIP_STEPS = 4
DEFAULT_TOPOLOGY = "exponential"
DEFAULT_SOLVER = "sinkhorn"
DEFAULT_SINKHORN_REG = 0.050
DEFAULT_ETA = 0.14
DEFAULT_GRID_SIZE = 92
DEFAULT_BANDWIDTH = 0.20
DEFAULT_DPI = 145
DEFAULT_FPS = 7
DEFAULT_FINAL_ORBIT_FRAMES = 20
DEFAULT_EXTENT = (-2.0, 2.0, -2.0, 2.0)

PALETTE = {
    "ink": "#111827",
    "muted": "#475569",
    "light": "#e5e7eb",
    "edge": "#cbd5e1",
    "blue": "#2563eb",
    "orange": "#f59e0b",
}


@dataclass(frozen=True)
class MountainDataset:
    measures: list[DiscreteMeasure]
    densities: list[np.ndarray]
    grid_x: np.ndarray
    grid_y: np.ndarray
    peak_parameters: list[np.ndarray]
    description: str


@dataclass(frozen=True)
class CentralizedReference:
    support: np.ndarray
    history: list[np.ndarray]
    objective_history: list[float]


def _uniform_weights(size: int) -> np.ndarray:
    if int(size) <= 0:
        raise ValueError("size must be positive")
    return np.full((int(size),), 1.0 / float(size), dtype=np.float64)


def make_density_grid(
    *,
    grid_size: int = DEFAULT_GRID_SIZE,
    extent: tuple[float, float, float, float] = DEFAULT_EXTENT,
) -> tuple[np.ndarray, np.ndarray]:
    if int(grid_size) <= 3:
        raise ValueError("grid_size must be greater than 3")
    xmin, xmax, ymin, ymax = map(float, extent)
    xs = np.linspace(xmin, xmax, int(grid_size), dtype=np.float64)
    ys = np.linspace(ymin, ymax, int(grid_size), dtype=np.float64)
    return np.meshgrid(xs, ys)


def _base_peaks() -> np.ndarray:
    return np.asarray(
        [
            [-0.86, -0.58, 0.33, 0.24, 1.00],
            [0.00, 0.04, 0.45, 0.30, 0.76],
            [0.82, 0.54, 0.28, 0.36, 0.92],
            [-0.42, 0.88, 0.25, 0.25, 0.58],
        ],
        dtype=np.float64,
    )


def _node_peaks(node_idx: int, num_nodes: int, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed) + 1997 * int(node_idx))
    peaks = _base_peaks().copy()
    phase = 2.0 * np.pi * float(node_idx) / max(float(num_nodes), 1.0)
    drift = np.asarray([0.16 * np.cos(phase), 0.13 * np.sin(phase)], dtype=np.float64)
    peaks[:, :2] += drift
    peaks[:, :2] += rng.normal(0.0, 0.045, size=(peaks.shape[0], 2))
    peaks[:, 2:4] *= 1.0 + rng.normal(0.0, 0.08, size=(peaks.shape[0], 2))
    peaks[:, 2:4] = np.clip(peaks[:, 2:4], 0.18, 0.62)
    peaks[:, 4] *= 1.0 + rng.normal(0.0, 0.16, size=peaks.shape[0])
    peaks[:, 4] = np.clip(peaks[:, 4], 0.25, 1.40)
    if node_idx % 2 == 1:
        peaks[3, 4] *= 0.55
    if node_idx % 3 == 2:
        peaks[0, 4] *= 0.68
    return peaks


def density_from_peaks(peaks: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    params = np.asarray(peaks, dtype=np.float64)
    density = np.zeros_like(grid_x, dtype=np.float64)
    for x0, y0, sx, sy, amp in params:
        exponent = -0.5 * (np.square((grid_x - x0) / sx) + np.square((grid_y - y0) / sy))
        density += float(amp) * np.exp(exponent)
    max_value = float(density.max())
    return density / max(max_value, 1e-12)


def sample_from_peaks(
    peaks: np.ndarray,
    *,
    count: int,
    seed: int,
    extent: tuple[float, float, float, float] = DEFAULT_EXTENT,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    params = np.asarray(peaks, dtype=np.float64)
    weights = params[:, 4] / max(float(params[:, 4].sum()), 1e-12)
    ids = rng.choice(params.shape[0], size=int(count), p=weights)
    selected = params[ids]
    samples = rng.normal(loc=selected[:, :2], scale=selected[:, 2:4])
    xmin, xmax, ymin, ymax = map(float, extent)
    samples[:, 0] = np.clip(samples[:, 0], xmin, xmax)
    samples[:, 1] = np.clip(samples[:, 1], ymin, ymax)
    return samples.astype(np.float64, copy=False)


def make_mountain_dataset(
    *,
    num_nodes: int = DEFAULT_NUM_NODES,
    local_measure_size: int = DEFAULT_LOCAL_MEASURE_SIZE,
    grid_size: int = DEFAULT_GRID_SIZE,
    seed: int = DEFAULT_SEED,
) -> MountainDataset:
    if int(num_nodes) <= 0:
        raise ValueError("num_nodes must be positive")
    grid_x, grid_y = make_density_grid(grid_size=int(grid_size))
    measures: list[DiscreteMeasure] = []
    densities: list[np.ndarray] = []
    peak_sets: list[np.ndarray] = []
    for node_idx in range(int(num_nodes)):
        peaks = _node_peaks(node_idx, int(num_nodes), seed=int(seed))
        support = sample_from_peaks(peaks, count=int(local_measure_size), seed=int(seed) + 31 * int(node_idx))
        measures.append(DiscreteMeasure(support=support, weights=_uniform_weights(support.shape[0])))
        densities.append(density_from_peaks(peaks, grid_x, grid_y))
        peak_sets.append(peaks)
    return MountainDataset(
        measures=measures,
        densities=densities,
        grid_x=grid_x,
        grid_y=grid_y,
        peak_parameters=peak_sets,
        description="Continuous Gaussian-mixture mountain distributions approximated by local support samples.",
    )


def density_from_support(
    support: np.ndarray,
    weights: np.ndarray | None,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    *,
    bandwidth: float = DEFAULT_BANDWIDTH,
) -> np.ndarray:
    points = np.asarray(support, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"support must have shape [m, 2], got {points.shape}")
    if weights is None:
        atom_weights = _uniform_weights(points.shape[0])
    else:
        atom_weights = np.asarray(weights, dtype=np.float64)
        atom_weights = atom_weights / max(float(atom_weights.sum()), 1e-12)
    sigma = float(bandwidth)
    if sigma <= 0.0:
        raise ValueError("bandwidth must be positive")
    density = np.zeros_like(grid_x, dtype=np.float64)
    inv = 1.0 / (2.0 * sigma * sigma)
    for point, weight in zip(points, atom_weights, strict=True):
        density += float(weight) * np.exp(-(np.square(grid_x - point[0]) + np.square(grid_y - point[1])) * inv)
    max_value = float(density.max())
    return density / max(max_value, 1e-12)


def make_initial_mountain_support(*, seed: int, num_support: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    support = rng.normal(loc=(0.0, 0.0), scale=(0.78, 0.70), size=(int(num_support), 2))
    support[:, 0] = np.clip(support[:, 0], -1.55, 1.55)
    support[:, 1] = np.clip(support[:, 1], -1.55, 1.55)
    return support.astype(np.float64, copy=False)


def run_mountain_simulation(
    dataset: MountainDataset,
    *,
    num_support: int = DEFAULT_NUM_SUPPORT,
    rounds: int = DEFAULT_ROUNDS,
    gossip_steps: int = DEFAULT_GOSSIP_STEPS,
    seed: int = DEFAULT_SEED,
    topology: str = DEFAULT_TOPOLOGY,
    solver: str = DEFAULT_SOLVER,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
    eta: float = DEFAULT_ETA,
) -> CachedSimulation:
    adjacency = build_demo_adjacency(len(dataset.measures), topology, seed=int(seed))
    return run_cached_interpolate_then_gossip(
        measures=dataset.measures,
        adjacency=adjacency,
        num_support=int(num_support),
        seed=int(seed),
        rounds=int(rounds),
        gossip_steps=int(gossip_steps),
        eta=float(eta),
        solver=str(solver),
        sinkhorn_reg=float(sinkhorn_reg),
        initial_support=make_initial_mountain_support(seed=int(seed), num_support=int(num_support)),
        topology=str(topology),
    )


def compute_centralized_reference(
    measures: list[DiscreteMeasure],
    *,
    initial_support: np.ndarray,
    weights: np.ndarray,
    rounds: int,
    objective_solver: str = "emd",
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> CentralizedReference:
    support = np.asarray(initial_support, dtype=np.float64).copy()
    support_weights = np.asarray(weights, dtype=np.float64)
    support_weights = support_weights / max(float(support_weights.sum()), 1e-12)
    locations = [np.asarray(measure.support, dtype=np.float64) for measure in measures]
    measure_weights = [np.asarray(measure.weights, dtype=np.float64) for measure in measures]
    measure_weights = [value / max(float(value.sum()), 1e-12) for value in measure_weights]
    bary_weights = np.full(len(measures), 1.0 / float(len(measures)), dtype=np.float64)
    history = [support.copy()]
    objective_history = [
        estimated_consensus_barycenter_objective(
            support,
            support_weights,
            measures,
            solver=str(objective_solver),
            sinkhorn_reg=float(sinkhorn_reg),
        )
    ]
    for _ in range(int(rounds)):
        support = np.asarray(
            ot.lp.free_support_barycenter(
                locations,
                measure_weights,
                support,
                b=support_weights,
                weights=bary_weights,
                numItermax=1,
                stopThr=0.0,
                verbose=False,
                log=False,
                numThreads=1,
            ),
            dtype=np.float64,
        )
        history.append(support.copy())
        objective_history.append(
            estimated_consensus_barycenter_objective(
                support,
                support_weights,
                measures,
                solver=str(objective_solver),
                sinkhorn_reg=float(sinkhorn_reg),
            )
        )
    return CentralizedReference(support=support, history=history, objective_history=objective_history)


def _objective_metrics(
    cache: CachedSimulation,
    measures: list[DiscreteMeasure],
    reference: CentralizedReference,
    *,
    solver: str = "emd",
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> dict[str, Any]:
    objectives = [
        estimated_consensus_barycenter_objective(
            item.consensus_support,
            cache.weights,
            measures,
            solver=str(solver),
            sinkhorn_reg=float(sinkhorn_reg),
        )
        for item in cache.rounds
    ]
    ref_value = estimated_consensus_barycenter_objective(
        reference.support,
        cache.weights,
        measures,
        solver=str(solver),
        sinkhorn_reg=float(sinkhorn_reg),
    )
    final_value = float(objectives[-1])
    gap = max((final_value - float(ref_value)) / max(abs(float(ref_value)), 1e-12), 0.0)
    return {
        "concept": "continuous_mountain_barycenter",
        "dimension": 2,
        "rendered_as": "continuous_3d_density_surface",
        "final_decentralized_objective": final_value,
        "centralized_reference_objective": float(ref_value),
        "normalized_objective_gap": float(gap),
        "decentralized_objective_history": [float(value) for value in objectives],
        "centralized_reference_objective_history": [float(value) for value in reference.objective_history],
        "post_gossip_support_space_consensus_residuals": cache.post_gossip_residuals.tolist(),
    }


def _relative_path(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def _configure_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )
    return plt


def _surface_colors(z: np.ndarray, *, cmap_name: str = "turbo") -> np.ndarray:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource

    light = LightSource(azdeg=315, altdeg=45)
    return light.shade(np.asarray(z, dtype=np.float64), cmap=plt.get_cmap(cmap_name), vert_exag=0.75, blend_mode="soft")


def _style_surface_axis(ax: Any, *, title: str, title_color: str = PALETTE["ink"], azim: float = -58.0, fontsize: int = 13) -> None:
    ax.set_title(title, loc="left", fontsize=fontsize, fontweight="bold", color=title_color, pad=8)
    ax.view_init(elev=34.0, azim=float(azim))
    ax.set_proj_type("ortho")
    ax.set_xlim(DEFAULT_EXTENT[0], DEFAULT_EXTENT[1])
    ax.set_ylim(DEFAULT_EXTENT[2], DEFAULT_EXTENT[3])
    ax.set_zlim(0.0, 1.05)
    ax.set_box_aspect((1.0, 1.0, 0.46))
    ax.set_axis_off()
    ax.grid(False)
    ax.set_facecolor("white")


def _draw_surface(ax: Any, grid_x: np.ndarray, grid_y: np.ndarray, density: np.ndarray, *, cmap_name: str = "turbo") -> None:
    z = np.asarray(density, dtype=np.float64)
    ax.plot_surface(
        grid_x,
        grid_y,
        z,
        facecolors=_surface_colors(z, cmap_name=cmap_name),
        rstride=1,
        cstride=1,
        linewidth=0.0,
        antialiased=True,
        shade=False,
    )
    ax.contourf(grid_x, grid_y, z, zdir="z", offset=0.0, levels=12, cmap=cmap_name, alpha=0.15)


def _draw_curve(ax: Any, metrics: dict[str, Any], *, upto_round: int | None = None) -> None:
    values = np.asarray(metrics["decentralized_objective_history"], dtype=np.float64)
    ref = float(metrics["centralized_reference_objective"])
    gap = np.maximum((values - ref) / max(abs(ref), 1e-12), 1e-8)
    rounds = np.arange(1, len(gap) + 1)
    visible = len(gap) if upto_round is None else max(1, min(int(upto_round), len(gap)))
    ax.semilogy(rounds, gap, color=PALETTE["edge"], linewidth=2.0)
    ax.semilogy(rounds[:visible], gap[:visible], color=PALETTE["blue"], linewidth=3.0)
    ax.scatter([rounds[visible - 1]], [gap[visible - 1]], color=PALETTE["blue"], s=36, zorder=4)
    ax.set_title("Normalized WB objective gap", loc="left", fontsize=12, fontweight="bold", color=PALETTE["ink"])
    ax.set_xlabel("Round", fontsize=10, color=PALETTE["muted"])
    ax.set_ylabel("Gap", fontsize=10, color=PALETTE["muted"])
    ax.grid(True, color=PALETTE["light"], linewidth=0.9)
    ax.tick_params(labelsize=9, colors=PALETTE["muted"])
    for spine in ax.spines.values():
        spine.set_color(PALETTE["light"])


def save_local_mountains_png(dataset: MountainDataset, output_dir: Path, *, dpi: int) -> Path:
    plt = _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "local_mountain_distributions.png"
    cols = min(5, len(dataset.densities))
    rows = int(np.ceil(len(dataset.densities) / float(cols)))
    fig = plt.figure(figsize=(3.05 * cols, 2.85 * rows), dpi=int(dpi), facecolor="white")
    for idx, density in enumerate(dataset.densities):
        ax = fig.add_subplot(rows, cols, idx + 1, projection="3d")
        _style_surface_axis(ax, title=f"Node {idx + 1}", azim=-58.0 + 10.0 * idx, fontsize=12)
        _draw_surface(ax, dataset.grid_x, dataset.grid_y, density)
    fig.suptitle("Local Continuous Mountain Distributions", fontsize=18, fontweight="bold", color=PALETTE["ink"], y=0.98)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.86, wspace=0.02, hspace=0.10)
    fig.savefig(path, dpi=int(dpi), facecolor="white")
    plt.close(fig)
    return path


def save_final_png(
    dataset: MountainDataset,
    cache: CachedSimulation,
    reference: CentralizedReference,
    metrics: dict[str, Any],
    output_dir: Path,
    *,
    dpi: int,
    bandwidth: float,
) -> Path:
    plt = _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "mountain_barycenter_final.png"
    final_density = density_from_support(cache.rounds[-1].consensus_support, cache.weights, dataset.grid_x, dataset.grid_y, bandwidth=float(bandwidth))
    reference_density = density_from_support(reference.support, cache.weights, dataset.grid_x, dataset.grid_y, bandwidth=float(bandwidth))
    average_density = np.mean(np.stack(dataset.densities, axis=0), axis=0)
    average_density = average_density / max(float(average_density.max()), 1e-12)
    fig = plt.figure(figsize=(15.8, 7.6), dpi=int(dpi), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[3.2, 1.05], width_ratios=[1.0, 1.15, 1.15], wspace=0.05, hspace=0.22)
    panels = [
        ("A  Local mountain average", average_density, PALETTE["ink"]),
        ("B  Network consensus density", final_density, PALETTE["blue"]),
        ("C  Centralized WB reference", reference_density, PALETTE["blue"]),
    ]
    for idx, (title, density, color) in enumerate(panels, start=1):
        ax = fig.add_subplot(grid[0, idx - 1], projection="3d")
        _style_surface_axis(ax, title=title, title_color=color, azim=-58.0, fontsize=15)
        _draw_surface(ax, dataset.grid_x, dataset.grid_y, density)
    ax_curve = fig.add_subplot(grid[1, :])
    _draw_curve(ax_curve, metrics)
    fig.suptitle("Continuous Mountain Wasserstein Barycenter", fontsize=22, fontweight="bold", color=PALETTE["ink"], y=0.985)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.075, top=0.90, wspace=0.05, hspace=0.22)
    fig.savefig(path, dpi=int(dpi), facecolor="white")
    plt.close(fig)
    return path


def _animation_states(cache: CachedSimulation, *, final_orbit_frames: int) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = [
        {"phase": "Initialization", "round": 0, "completed": 0, "support": cache.initial_supports.mean(axis=0), "azim": -58.0, "duration": 1500}
    ]
    for idx, item in enumerate(cache.rounds, start=1):
        states.append(
            {
                "phase": "Local interpolation",
                "round": idx,
                "completed": idx,
                "support": item.after_local.mean(axis=0),
                "azim": -58.0,
                "duration": 500,
            }
        )
        states.append(
            {
                "phase": "Neighbor gossip",
                "round": idx,
                "completed": idx,
                "support": item.consensus_support,
                "azim": -58.0,
                "duration": 590,
            }
        )
    for orbit_idx in range(max(1, int(final_orbit_frames))):
        states.append(
            {
                "phase": "Final synchronized rotation",
                "round": len(cache.rounds),
                "completed": len(cache.rounds),
                "support": cache.rounds[-1].consensus_support,
                "azim": -58.0 + 360.0 * float(orbit_idx) / max(1.0, float(final_orbit_frames)),
                "duration": 90 if orbit_idx < int(final_orbit_frames) - 1 else 1400,
            }
        )
    return states


def _canvas_to_image(fig: Any) -> Any:
    from PIL import Image

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba).convert("RGB")


def _write_gif(path: Path, frames: list[Any], durations: list[int]) -> None:
    if not frames:
        return
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=[int(value) for value in durations],
        loop=0,
        optimize=False,
    )


def _render_animation_frame(
    dataset: MountainDataset,
    cache: CachedSimulation,
    reference: CentralizedReference,
    metrics: dict[str, Any],
    state: dict[str, Any],
    *,
    dpi: int,
    bandwidth: float,
) -> Any:
    plt = _configure_matplotlib()
    phase = str(state["phase"])
    phase_color = PALETTE["orange"] if "local" in phase.lower() else PALETTE["blue"] if "gossip" in phase.lower() else PALETTE["ink"]
    if "rotation" in phase.lower():
        phase_color = PALETTE["blue"]
    current_density = density_from_support(state["support"], cache.weights, dataset.grid_x, dataset.grid_y, bandwidth=float(bandwidth))
    reference_density = density_from_support(reference.support, cache.weights, dataset.grid_x, dataset.grid_y, bandwidth=float(bandwidth))
    local_average = np.mean(np.stack(dataset.densities, axis=0), axis=0)
    local_average = local_average / max(float(local_average.max()), 1e-12)
    fig = plt.figure(figsize=(15.8, 8.1), dpi=int(dpi), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[3.35, 1.08], width_ratios=[1.0, 1.15, 1.15], wspace=0.05, hspace=0.24)
    panels = [
        ("Local mountain average", local_average, PALETTE["ink"]),
        ("Network consensus density", current_density, PALETTE["blue"]),
        ("Centralized WB reference", reference_density, PALETTE["blue"]),
    ]
    for idx, (title, density, color) in enumerate(panels, start=1):
        ax = fig.add_subplot(grid[0, idx - 1], projection="3d")
        _style_surface_axis(ax, title=title, title_color=color, azim=float(state["azim"]), fontsize=14)
        _draw_surface(ax, dataset.grid_x, dataset.grid_y, density)
    ax_curve = fig.add_subplot(grid[1, :])
    _draw_curve(ax_curve, metrics, upto_round=int(state["completed"]))
    title = "Initialization: smooth shared support density" if int(state["round"]) == 0 else f"Round {state['round']}/{len(cache.rounds)}: {phase}"
    if "rotation" in phase.lower():
        title = "Final synchronized rotation"
    fig.suptitle(title, fontsize=22, fontweight="bold", color=phase_color, y=0.985)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.070, top=0.90, wspace=0.05, hspace=0.24)
    image = _canvas_to_image(fig)
    plt.close(fig)
    return image


def save_animation_gif(
    dataset: MountainDataset,
    cache: CachedSimulation,
    reference: CentralizedReference,
    metrics: dict[str, Any],
    output_dir: Path,
    *,
    dpi: int,
    fps: int,
    bandwidth: float,
    final_orbit_frames: int,
) -> Path:
    path = output_dir / "continuous_mountain_barycenter.gif"
    states = _animation_states(cache, final_orbit_frames=int(final_orbit_frames))
    frames = [
        _render_animation_frame(dataset, cache, reference, metrics, state, dpi=int(dpi), bandwidth=float(bandwidth))
        for state in states
    ]
    base_duration = max(1, int(round(1000.0 / max(1, int(fps)))))
    durations = [max(base_duration, int(state["duration"])) for state in states]
    _write_gif(path, frames, durations)
    return path


def write_metrics_json(
    output_dir: Path,
    *,
    config: dict[str, Any],
    metrics: dict[str, Any],
    local_png: Path,
    final_png: Path,
    animation_gif: Path | None,
) -> Path:
    path = output_dir / "metrics.json"
    payload = {
        **metrics,
        "config": config,
        "num_nodes": int(config["num_nodes"]),
        "num_support": int(config["num_support"]),
        "local_measure_size": int(config["local_measure_size"]),
        "outputs": {
            "animation_gif": _relative_path(animation_gif),
            "local_mountains_png": _relative_path(local_png),
            "final_png": _relative_path(final_png),
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a continuous 3D mountain-density barycenter demo.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "continuous_mountain_barycenter")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-nodes", type=int, default=DEFAULT_NUM_NODES)
    parser.add_argument("--num-support", type=int, default=DEFAULT_NUM_SUPPORT)
    parser.add_argument("--local-measure-size", type=int, default=DEFAULT_LOCAL_MEASURE_SIZE)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--gossip-steps", type=int, default=DEFAULT_GOSSIP_STEPS)
    parser.add_argument("--centralized-rounds", type=int, default=10)
    parser.add_argument("--topology", default=DEFAULT_TOPOLOGY)
    parser.add_argument("--solver", choices=["sinkhorn", "emd"], default=DEFAULT_SOLVER)
    parser.add_argument("--sinkhorn-reg", type=float, default=DEFAULT_SINKHORN_REG)
    parser.add_argument("--eta", type=float, default=DEFAULT_ETA)
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE)
    parser.add_argument("--bandwidth", type=float, default=DEFAULT_BANDWIDTH)
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--final-orbit-frames", type=int, default=DEFAULT_FINAL_ORBIT_FRAMES)
    parser.add_argument("--skip-animation", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = make_mountain_dataset(
        num_nodes=args.num_nodes,
        local_measure_size=args.local_measure_size,
        grid_size=args.grid_size,
        seed=args.seed,
    )
    cache = run_mountain_simulation(
        dataset,
        num_support=args.num_support,
        rounds=args.rounds,
        gossip_steps=args.gossip_steps,
        seed=args.seed,
        topology=args.topology,
        solver=args.solver,
        sinkhorn_reg=args.sinkhorn_reg,
        eta=args.eta,
    )
    reference = compute_centralized_reference(
        dataset.measures,
        initial_support=cache.initial_supports[0],
        weights=cache.weights,
        rounds=args.centralized_rounds,
        objective_solver="emd",
        sinkhorn_reg=args.sinkhorn_reg,
    )
    metrics = _objective_metrics(cache, dataset.measures, reference, solver="emd", sinkhorn_reg=args.sinkhorn_reg)
    local_png = save_local_mountains_png(dataset, args.output_dir, dpi=args.dpi)
    final_png = save_final_png(
        dataset,
        cache,
        reference,
        metrics,
        args.output_dir,
        dpi=args.dpi,
        bandwidth=args.bandwidth,
    )
    animation_gif: Path | None = None
    stale_gif = args.output_dir / "continuous_mountain_barycenter.gif"
    if args.skip_animation and stale_gif.exists():
        stale_gif.unlink()
    if not args.skip_animation:
        animation_gif = save_animation_gif(
            dataset,
            cache,
            reference,
            metrics,
            args.output_dir,
            dpi=args.dpi,
            fps=args.fps,
            bandwidth=args.bandwidth,
            final_orbit_frames=args.final_orbit_frames,
        )
    config: dict[str, Any] = {
        "seed": int(args.seed),
        "num_nodes": int(args.num_nodes),
        "num_support": int(args.num_support),
        "local_measure_size": int(args.local_measure_size),
        "rounds": int(args.rounds),
        "gossip_steps": int(args.gossip_steps),
        "centralized_rounds": int(args.centralized_rounds),
        "topology": str(args.topology),
        "solver": str(args.solver),
        "sinkhorn_reg": float(args.sinkhorn_reg),
        "eta": float(args.eta),
        "grid_size": int(args.grid_size),
        "bandwidth": float(args.bandwidth),
        "dpi": int(args.dpi),
        "fps": int(args.fps),
        "final_orbit_frames": int(args.final_orbit_frames),
        "skip_animation": bool(args.skip_animation),
    }
    metrics_path = write_metrics_json(
        args.output_dir,
        config=config,
        metrics=metrics,
        local_png=local_png,
        final_png=final_png,
        animation_gif=animation_gif,
    )
    print(
        json.dumps(
            {
                "animation_gif": str(animation_gif) if animation_gif is not None else None,
                "local_mountains_png": str(local_png),
                "final_png": str(final_png),
                "metrics": str(metrics_path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
