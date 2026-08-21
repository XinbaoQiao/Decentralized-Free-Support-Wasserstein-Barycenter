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

from decentralized_wb.continuous import Gaussian1D, semi_discrete_objective_1d, semi_discrete_projection_1d  # noqa: E402
from decentralized_wb.distributions import DiscreteMeasure  # noqa: E402
from decentralized_wb.metrics import estimated_consensus_barycenter_objective  # noqa: E402
from decentralized_wb.runner import InterpolateThenGossipRunner  # noqa: E402
from decentralized_wb.visualization import (  # noqa: E402
    build_demo_adjacency,
    build_demo_mixing_matrix,
    run_cached_interpolate_then_gossip,
)


DEFAULT_SEED = 42
DEFAULT_NUM_NODES = 6
DEFAULT_TOPOLOGY_NUM_NODES = 9
DEFAULT_SCENE = "single-peak"
DEFAULT_NUM_COMPONENTS = 1
MULTI_PEAK_COMPONENTS = 4
DEFAULT_ROUNDS = 22
DEFAULT_GOSSIP_STEPS = 6
DEFAULT_TOPOLOGY = "exponential"
DEFAULT_ETA = 0.9
DEFAULT_NUM_SUPPORT = 128
DEFAULT_LOCAL_MEASURE_SIZE = 512
DEFAULT_SOLVER = "emd"
DEFAULT_SINKHORN_REG = 0.055
DEFAULT_BANDWIDTH = 0.16
DEFAULT_CENTRALIZED_ROUNDS = 48
DEFAULT_GRID_SIZE = 112
DEFAULT_TOPOLOGY_GRID_SIZE = 56
DEFAULT_DPI = 150
DEFAULT_FPS = 8
DEFAULT_FINAL_ORBIT_FRAMES = 22
DEFAULT_EXTENT = (-2.0, 2.0, -2.0, 2.0)
TOPOLOGY_ORDER = ["fully-connected", "ring", "grid", "star", "exponential", "random-geometric"]
TOPOLOGY_LABELS = {
    "fully-connected": "Fully-connected",
    "ring": "Ring",
    "grid": "Grid",
    "star": "Star",
    "exponential": "Exponential",
    "random-geometric": "Random Geometric",
}
TOPOLOGY_INITIALIZATION_HOLD_MULTIPLIER = 10
TOPOLOGY_LOCAL_HOLD_MULTIPLIER = 3
TOPOLOGY_GIF_MAX_FPS = 3
TOPOLOGY_EXPORT_DPI_SCALE = 1.6
TRUE_MEASURE_GAP_FLOOR = 1e-8

PALETTE = {
    "ink": "#111827",
    "muted": "#475569",
    "light": "#e5e7eb",
    "edge": "#cbd5e1",
    "blue": "#2563eb",
    "orange": "#f59e0b",
    "paper": "#f7f7f4",
}


@dataclass(frozen=True)
class MountainDataset:
    grid_x: np.ndarray
    grid_y: np.ndarray
    local_peak_parameters: np.ndarray
    local_measures: list[DiscreteMeasure]
    continuous_axis_measures: tuple[list[Gaussian1D], list[Gaussian1D]] | None
    local_densities: list[np.ndarray]
    description: str
    scene: str
    algorithm_measure_type: str


@dataclass(frozen=True)
class ContinuousMountainRound:
    round_idx: int
    before_local: np.ndarray
    after_local: np.ndarray
    after_gossip: np.ndarray
    consensus_support: np.ndarray
    consensus_residual: float
    continuous_objective: float

    @property
    def consensus_peaks(self) -> np.ndarray:
        return self.consensus_support


@dataclass(frozen=True)
class ContinuousMountainSimulation:
    initial_supports: np.ndarray
    weights: np.ndarray
    adjacency: np.ndarray
    mixing_matrix: np.ndarray
    rounds: list[ContinuousMountainRound]
    reference_support: np.ndarray
    reference_objective: float
    centralized_support_history: np.ndarray
    centralized_objective_history: np.ndarray
    node_average_objective_history: np.ndarray
    true_peak_parameters: np.ndarray
    true_density: np.ndarray
    initial_true_measure_error: float
    true_measure_error_history: np.ndarray
    centralized_true_measure_error_history: np.ndarray
    node_average_true_measure_error_history: np.ndarray
    algorithm_measure_type: str
    uses_core_runner: bool = True

    @property
    def objective_history(self) -> np.ndarray:
        return np.asarray([item.continuous_objective for item in self.rounds], dtype=np.float64)

    @property
    def consensus_residuals(self) -> np.ndarray:
        return np.asarray([item.consensus_residual for item in self.rounds], dtype=np.float64)

    @property
    def initial_peaks(self) -> np.ndarray:
        return self.initial_supports

    @property
    def reference_peaks(self) -> np.ndarray:
        return self.reference_support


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


def _multi_base_peaks() -> np.ndarray:
    return np.asarray(
        [
            [-0.88, -0.58, 0.32, 0.25, 1.00],
            [-0.03, 0.02, 0.48, 0.32, 0.78],
            [0.82, 0.54, 0.30, 0.36, 0.94],
            [-0.43, 0.86, 0.27, 0.26, 0.60],
        ],
        dtype=np.float64,
    )


def _single_peak_centers(num_nodes: int, *, seed: int) -> np.ndarray:
    if int(num_nodes) == 5:
        return np.asarray(
            [
                [-1.20, -0.20],
                [-0.48, 1.10],
                [0.78, 0.88],
                [1.18, -0.52],
                [-0.28, -1.26],
            ],
            dtype=np.float64,
        )
    rng = np.random.default_rng(int(seed))
    phase = rng.uniform(-0.08, 0.08)
    angles = phase + np.linspace(0.0, 2.0 * np.pi, int(num_nodes), endpoint=False)
    radii = 1.12 + 0.12 * np.sin(2.0 * angles + 0.4)
    centers = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    return centers - centers.mean(axis=0, keepdims=True)


def _normalize_peaks(peaks: np.ndarray) -> np.ndarray:
    values = np.asarray(peaks, dtype=np.float64).copy()
    values[..., 2:4] = np.clip(values[..., 2:4], 0.16, 0.72)
    values[..., 4] = np.clip(values[..., 4], 0.12, 1.80)
    return values


def _single_node_peaks(node_idx: int, num_nodes: int, *, seed: int) -> np.ndarray:
    center = _single_peak_centers(int(num_nodes), seed=int(seed))[int(node_idx)]
    return np.asarray([[center[0], center[1], 0.34, 0.34, 1.0]], dtype=np.float64)


def _multi_node_peaks(node_idx: int, num_nodes: int, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed) + 1997 * int(node_idx))
    peaks = _multi_base_peaks()
    phase = 2.0 * np.pi * float(node_idx) / max(float(num_nodes), 1.0)
    drift = np.asarray([0.18 * np.cos(phase), 0.14 * np.sin(phase)], dtype=np.float64)
    values = peaks.copy()
    values[:, :2] += drift
    values[:, :2] += rng.normal(0.0, 0.040, size=(values.shape[0], 2))
    values[:, 2:4] *= 1.0 + rng.normal(0.0, 0.075, size=(values.shape[0], 2))
    values[:, 4] *= 1.0 + rng.normal(0.0, 0.14, size=values.shape[0])
    values[(node_idx + 1) % values.shape[0], 4] *= 0.78
    return _normalize_peaks(values)


def _make_local_peaks(scene: str, node_idx: int, num_nodes: int, *, seed: int) -> np.ndarray:
    if scene == "single-peak":
        return _single_node_peaks(node_idx, num_nodes, seed=seed)
    if scene == "multi-peak":
        return _multi_node_peaks(node_idx, num_nodes, seed=seed)
    raise ValueError(f"unknown scene: {scene}")


def density_from_peaks(peaks: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    """Evaluate an analytic continuous Gaussian-mixture mountain density.

    `peaks` has columns `[x0, y0, sigma_x, sigma_y, amplitude]`.
    No discrete particles or splatting are used here.
    """

    params = _normalize_peaks(peaks)
    density = np.zeros_like(grid_x, dtype=np.float64)
    for x0, y0, sx, sy, amp in params:
        exponent = -0.5 * (np.square((grid_x - x0) / sx) + np.square((grid_y - y0) / sy))
        density += float(amp) * np.exp(exponent)
    max_value = float(density.max())
    return density / max(max_value, 1e-12)


def _sample_points_from_peaks(
    peaks: np.ndarray,
    *,
    count: int,
    seed: int,
) -> np.ndarray:
    params = _normalize_peaks(peaks)
    if int(count) <= 0:
        raise ValueError("count must be positive")
    rng = np.random.default_rng(int(seed))
    weights = np.asarray(params[:, 4], dtype=np.float64)
    probabilities = weights / max(float(weights.sum()), 1e-12)
    component_ids = rng.choice(params.shape[0], size=int(count), replace=True, p=probabilities)
    selected = params[component_ids]
    samples = np.empty((int(count), 2), dtype=np.float64)
    samples[:, 0] = rng.normal(selected[:, 0], selected[:, 2])
    samples[:, 1] = rng.normal(selected[:, 1], selected[:, 3])
    xmin, xmax, ymin, ymax = DEFAULT_EXTENT
    samples[:, 0] = np.clip(samples[:, 0], xmin, xmax)
    samples[:, 1] = np.clip(samples[:, 1], ymin, ymax)
    return samples


def density_from_supports(
    support: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    bandwidth: float = DEFAULT_BANDWIDTH,
) -> np.ndarray:
    """Render ordered free-support atoms as a smooth continuous density surface."""

    points = np.asarray(support, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"support must have shape [m, 2], got {points.shape}")
    atom_weights = (
        np.full(points.shape[0], 1.0 / float(points.shape[0]), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    if atom_weights.shape != (points.shape[0],):
        raise ValueError(f"weights must have shape [{points.shape[0]}], got {atom_weights.shape}")
    atom_weights = atom_weights / max(float(atom_weights.sum()), 1e-12)
    bw = max(float(bandwidth), 1e-6)
    density = np.zeros_like(grid_x, dtype=np.float64)
    for point, weight in zip(points, atom_weights, strict=True):
        exponent = -0.5 * (np.square((grid_x - point[0]) / bw) + np.square((grid_y - point[1]) / bw))
        density += float(weight) * np.exp(exponent)
    max_value = float(density.max())
    return density / max(max_value, 1e-12)


def make_mountain_dataset(
    *,
    num_nodes: int = DEFAULT_NUM_NODES,
    grid_size: int = DEFAULT_GRID_SIZE,
    seed: int = DEFAULT_SEED,
    scene: str = DEFAULT_SCENE,
    num_components: int | None = None,
    local_measure_size: int | None = None,
) -> MountainDataset:
    if int(num_nodes) <= 0:
        raise ValueError("num_nodes must be positive")
    measure_size = DEFAULT_LOCAL_MEASURE_SIZE if local_measure_size is None or int(local_measure_size) <= 0 else int(local_measure_size)
    scene = str(scene)
    expected_components = DEFAULT_NUM_COMPONENTS if scene == "single-peak" else MULTI_PEAK_COMPONENTS
    if num_components is not None and int(num_components) != expected_components:
        raise ValueError(f"{scene} scene expects {expected_components} ordered Gaussian component(s)")
    grid_x, grid_y = make_density_grid(grid_size=int(grid_size))
    local_peaks = np.stack(
        [_make_local_peaks(scene, idx, int(num_nodes), seed=int(seed)) for idx in range(int(num_nodes))],
        axis=0,
    )
    densities = [density_from_peaks(peaks, grid_x, grid_y) for peaks in local_peaks]
    axis_measures: tuple[list[Gaussian1D], list[Gaussian1D]] | None = None
    algorithm_measure_type = "empirical_discrete_samples_from_continuous_density"
    if scene == "single-peak":
        axis_measures = (
            [Gaussian1D(mean=float(peaks[0, 0]), std=float(peaks[0, 2])) for peaks in local_peaks],
            [Gaussian1D(mean=float(peaks[0, 1]), std=float(peaks[0, 3])) for peaks in local_peaks],
        )
        algorithm_measure_type = "exact_product_gaussian_1d_continuous_measures"
    measures = [
        DiscreteMeasure(
            support=_sample_points_from_peaks(peaks, count=measure_size, seed=int(seed) + 1009 * idx),
            weights=np.full(measure_size, 1.0 / float(measure_size), dtype=np.float64),
        )
        for idx, peaks in enumerate(local_peaks)
    ]
    description = (
        "Continuous single-Gaussian mountain distributions represented as exact product Gaussian1D measures for the "
        "core InterpolateThenGossip runner, then rendered back as smooth KDE surfaces."
        if scene == "single-peak"
        else (
            "Continuous Gaussian-mixture mountain distributions represented by empirical samples for the core "
            "InterpolateThenGossip runner, then rendered back as smooth KDE surfaces."
        )
    )
    return MountainDataset(
        grid_x=grid_x,
        grid_y=grid_y,
        local_peak_parameters=local_peaks,
        local_measures=measures,
        continuous_axis_measures=axis_measures,
        local_densities=densities,
        description=description,
        scene=scene,
        algorithm_measure_type=algorithm_measure_type,
    )


def make_initial_mountain_peaks(
    *,
    seed: int,
    num_components: int = DEFAULT_NUM_COMPONENTS,
    scene: str = DEFAULT_SCENE,
) -> np.ndarray:
    if scene == "single-peak":
        if int(num_components) != DEFAULT_NUM_COMPONENTS:
            raise ValueError("single-peak scene expects 1 ordered Gaussian component")
        return np.asarray([[-1.46, 1.32, 0.58, 0.58, 1.0]], dtype=np.float64)
    if int(num_components) != MULTI_PEAK_COMPONENTS:
        raise ValueError(f"multi-peak scene expects {MULTI_PEAK_COMPONENTS} ordered Gaussian components")
    rng = np.random.default_rng(int(seed))
    values = _multi_base_peaks().copy()
    values[:, :2] *= 0.32
    values[:, :2] += rng.normal(0.0, 0.035, size=(values.shape[0], 2))
    values[:, 2:4] = np.asarray([0.62, 0.58], dtype=np.float64)
    values[:, 4] = np.asarray([0.72, 0.64, 0.70, 0.54], dtype=np.float64)
    return _normalize_peaks(values)


def make_initial_mountain_support(
    *,
    seed: int,
    num_support: int,
    scene: str = DEFAULT_SCENE,
) -> np.ndarray:
    """Sample one shared ordered initialization used by every decentralized node."""

    component_count = DEFAULT_NUM_COMPONENTS if scene == "single-peak" else MULTI_PEAK_COMPONENTS
    peaks = make_initial_mountain_peaks(seed=int(seed), num_components=component_count, scene=scene)
    return _sample_points_from_peaks(peaks, count=int(num_support), seed=int(seed) + 7919)


def continuous_consensus_residual(peaks_by_node: np.ndarray) -> float:
    values = np.asarray(peaks_by_node, dtype=np.float64)
    mean = values.mean(axis=0, keepdims=True)
    return float(np.mean(np.sum(np.square(values - mean), axis=(1, 2))))


def continuous_density_objective(
    peaks: np.ndarray,
    dataset: MountainDataset,
) -> float:
    density = density_from_peaks(peaks, dataset.grid_x, dataset.grid_y)
    return float(np.mean([np.mean(np.square(density - local_density)) for local_density in dataset.local_densities]))


def ordered_gaussian_w2_objective(
    peaks: np.ndarray,
    dataset: MountainDataset,
) -> float:
    values = _normalize_peaks(peaks)
    local = _normalize_peaks(dataset.local_peak_parameters)
    mean_gap = np.sum(np.square(values[None, :, :2] - local[:, :, :2]), axis=2)
    std_gap = np.sum(np.square(values[None, :, 2:4] - local[:, :, 2:4]), axis=2)
    return float(np.mean(mean_gap + std_gap))


def centralized_peak_reference(local_peak_parameters: np.ndarray) -> np.ndarray:
    """Ordered Gaussian-component reference for the continuous demo.

    For diagonal Gaussian components with fixed semantic identity, the W2
    barycenter averages means and standard deviations. Amplitudes are averaged
    as continuous mixture heights for visualization.
    """

    return _normalize_peaks(np.asarray(local_peak_parameters, dtype=np.float64).mean(axis=0))


def true_signal_peak_reference(dataset: MountainDataset) -> np.ndarray:
    """Analytic latent signal used by the denoising story."""

    return centralized_peak_reference(dataset.local_peak_parameters)


def true_signal_density(dataset: MountainDataset) -> np.ndarray:
    return density_from_peaks(true_signal_peak_reference(dataset), dataset.grid_x, dataset.grid_y)


def true_measure_density_error(
    support: np.ndarray,
    weights: np.ndarray,
    dataset: MountainDataset,
    *,
    bandwidth: float = DEFAULT_BANDWIDTH,
) -> float:
    rendered = density_from_supports(
        np.asarray(support, dtype=np.float64),
        dataset.grid_x,
        dataset.grid_y,
        weights=np.asarray(weights, dtype=np.float64),
        bandwidth=float(bandwidth),
    )
    truth = true_signal_density(dataset)
    return float(np.mean(np.square(rendered - truth)))


def true_measure_density_error_history(
    supports: list[np.ndarray],
    weights: np.ndarray,
    dataset: MountainDataset,
    *,
    bandwidth: float = DEFAULT_BANDWIDTH,
) -> np.ndarray:
    return np.asarray(
        [
            true_measure_density_error(
                support,
                weights,
                dataset,
                bandwidth=float(bandwidth),
            )
            for support in supports
        ],
        dtype=np.float64,
    )


def _normalized_true_measure_gap(errors: np.ndarray, denominator: float) -> np.ndarray:
    values = np.asarray(errors, dtype=np.float64)
    scale = max(float(denominator), 1e-12)
    return np.maximum(values / scale, TRUE_MEASURE_GAP_FLOOR)


def _set_adaptive_objective_ylim(
    ax: Any,
    *series: np.ndarray,
    upper: float | None = None,
) -> None:
    arrays = [np.asarray(values, dtype=np.float64).ravel() for values in series if np.asarray(values).size]
    if not arrays:
        return
    values = np.concatenate(arrays)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    ymin = float(np.min(values))
    ymax = float(upper) if upper is not None else float(np.max(values))
    if ymax < ymin:
        ymin, ymax = ymax, ymin
    span = max(ymax - ymin, max(abs(ymax), 1.0) * 1e-3)
    ax.set_ylim(max(0.0, ymin - 0.10 * span), ymax + 0.10 * span)


def centralized_free_support_reference(
    measures: list[DiscreteMeasure],
    *,
    initial_support: np.ndarray,
    num_iterations: int,
) -> np.ndarray:
    """Compute a centralized free-support WB reference with POT's Algorithm 2 implementation."""

    support = np.asarray(initial_support, dtype=np.float64)
    weights = np.full(support.shape[0], 1.0 / float(support.shape[0]), dtype=np.float64)
    return np.asarray(
        ot.lp.free_support_barycenter(
            [measure.support for measure in measures],
            [measure.weights for measure in measures],
            support,
            b=weights,
            weights=np.full(len(measures), 1.0 / float(len(measures)), dtype=np.float64),
            numItermax=int(num_iterations),
            stopThr=1e-7,
            verbose=False,
        ),
        dtype=np.float64,
    )


def centralized_free_support_history(
    measures: list[DiscreteMeasure],
    *,
    initial_support: np.ndarray,
    num_iterations: int,
) -> np.ndarray:
    """Centralized free-support WB progress using POT's Algorithm 2 implementation."""

    support = np.asarray(initial_support, dtype=np.float64).copy()
    weights = np.full(support.shape[0], 1.0 / float(support.shape[0]), dtype=np.float64)
    measure_weights = np.full(len(measures), 1.0 / float(len(measures)), dtype=np.float64)
    locations = [np.asarray(measure.support, dtype=np.float64) for measure in measures]
    location_weights = [np.asarray(measure.weights, dtype=np.float64) for measure in measures]
    history: list[np.ndarray] = [support.copy()]
    for _ in range(max(1, int(num_iterations))):
        support = np.asarray(
            ot.lp.free_support_barycenter(
                locations,
                location_weights,
                support,
                b=weights,
                weights=measure_weights,
                numItermax=1,
                stopThr=0.0,
                verbose=False,
                log=False,
                numThreads=1,
            ),
            dtype=np.float64,
        )
        history.append(support.copy())
    return np.asarray(history, dtype=np.float64)


def objective_history_for_supports(
    supports: list[np.ndarray],
    weights: np.ndarray,
    measures: list[DiscreteMeasure],
    *,
    solver: str,
    sinkhorn_reg: float,
) -> np.ndarray:
    return np.asarray(
        [
            estimated_consensus_barycenter_objective(
                np.asarray(support, dtype=np.float64),
                weights,
                measures,
                solver=str(solver),
                sinkhorn_reg=float(sinkhorn_reg),
            )
            for support in supports
        ],
        dtype=np.float64,
    )


def _make_corner_initial_axis_support(*, seed: int, num_support: int, axis: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed) + 3251 + 1171 * int(axis))
    count = int(num_support)
    values = -1.36 + 0.050 * np.linspace(-1.0, 1.0, count, dtype=np.float64)
    values += rng.normal(loc=0.0, scale=0.004, size=count)
    values += (float(axis) - 0.5) * 0.006 * np.sin(np.linspace(0.0, np.pi, count, dtype=np.float64))
    values = np.clip(values, -1.48, -1.20)
    values.sort()
    return values.reshape(-1, 1).astype(np.float64, copy=False)


def _combine_axis_supports(x_supports: np.ndarray, y_supports: np.ndarray) -> np.ndarray:
    x_values = np.asarray(x_supports, dtype=np.float64)
    y_values = np.asarray(y_supports, dtype=np.float64)
    if x_values.shape != y_values.shape or x_values.shape[-1] != 1:
        raise ValueError(f"axis supports must have matching shape [*, m, 1], got {x_values.shape} and {y_values.shape}")
    return np.concatenate([x_values, y_values], axis=-1)


def _product_continuous_objective(
    support: np.ndarray,
    weights: np.ndarray,
    axis_measures: tuple[list[Gaussian1D], list[Gaussian1D]],
) -> float:
    values = np.asarray(support, dtype=np.float64)
    x_measures, y_measures = axis_measures
    costs = [
        semi_discrete_objective_1d(values[:, [0]], weights, x_measure)
        + semi_discrete_objective_1d(values[:, [1]], weights, y_measure)
        for x_measure, y_measure in zip(x_measures, y_measures, strict=True)
    ]
    return float(np.mean(costs))


def _product_node_average_objective(
    supports: np.ndarray,
    weights: np.ndarray,
    axis_measures: tuple[list[Gaussian1D], list[Gaussian1D]],
) -> float:
    values = np.asarray(supports, dtype=np.float64)
    x_measures, y_measures = axis_measures
    costs = [
        semi_discrete_objective_1d(values[node_idx, :, 0:1], weights, x_measures[node_idx])
        + semi_discrete_objective_1d(values[node_idx, :, 1:2], weights, y_measures[node_idx])
        for node_idx in range(values.shape[0])
    ]
    return float(np.mean(costs))


def _centralized_continuous_axis_history(
    measures: list[Gaussian1D],
    *,
    initial_support: np.ndarray,
    num_iterations: int,
) -> list[np.ndarray]:
    support = np.asarray(initial_support, dtype=np.float64).copy()
    weights = np.full(support.shape[0], 1.0 / float(support.shape[0]), dtype=np.float64)
    measure_weights = np.full(len(measures), 1.0 / float(len(measures)), dtype=np.float64)
    history: list[np.ndarray] = [support.copy()]
    for _ in range(max(1, int(num_iterations))):
        next_support = np.zeros_like(support)
        for measure, measure_weight in zip(measures, measure_weights, strict=True):
            projected = semi_discrete_projection_1d(support, weights, measure).projected_support
            next_support += float(measure_weight) * projected
        support = np.asarray(next_support, dtype=np.float64)
        history.append(support.copy())
    return history


def _run_single_peak_continuous_product_simulation(
    dataset: MountainDataset,
    *,
    num_support: int,
    rounds: int,
    gossip_steps: int,
    seed: int,
    topology: str,
    eta: float,
    centralized_rounds: int,
    bandwidth: float,
) -> ContinuousMountainSimulation:
    if dataset.continuous_axis_measures is None:
        raise ValueError("single-peak continuous product simulation requires axis continuous measures")
    x_measures, y_measures = dataset.continuous_axis_measures
    n = len(x_measures)
    adjacency = _continuous_demo_adjacency(n, topology, seed=int(seed))
    topology_key = "directed-ring" if _normalize_topology_name(topology) == "directed-ring" else "undirected"
    mixing = build_demo_mixing_matrix(adjacency, topology_key)
    x_initial = _make_corner_initial_axis_support(seed=int(seed), num_support=int(num_support), axis=0)
    y_initial = _make_corner_initial_axis_support(seed=int(seed), num_support=int(num_support), axis=1)

    x_runner = InterpolateThenGossipRunner(
        measures=x_measures,
        initial_support=x_initial,
        mixing_matrix=mixing,
        gossip_steps=int(gossip_steps),
        rounds=int(rounds),
        eta=float(eta),
    )
    y_runner = InterpolateThenGossipRunner(
        measures=y_measures,
        initial_support=y_initial,
        mixing_matrix=mixing,
        gossip_steps=int(gossip_steps),
        rounds=int(rounds),
        eta=float(eta),
    )
    initial_support = _combine_axis_supports(x_initial, y_initial)
    initial_supports = _combine_axis_supports(x_runner.state.supports, y_runner.state.supports)
    weights = np.asarray(x_runner.state.weights, dtype=np.float64)

    cached_rounds: list[ContinuousMountainRound] = []
    consensus_supports: list[np.ndarray] = [initial_support]
    node_average_objectives: list[float] = [
        _product_node_average_objective(initial_supports, weights, dataset.continuous_axis_measures)
    ]
    node_average_true_errors: list[float] = [
        float(
            np.mean(
                [
                    true_measure_density_error(support, weights, dataset, bandwidth=float(bandwidth))
                    for support in initial_supports
                ]
            )
        )
    ]
    for _ in range(int(rounds)):
        x_result = x_runner.step()
        y_result = y_runner.step()
        before_local = _combine_axis_supports(x_result.previous_supports, y_result.previous_supports)
        after_local = _combine_axis_supports(x_result.interpolated_supports, y_result.interpolated_supports)
        after_gossip = _combine_axis_supports(x_result.next_supports, y_result.next_supports)
        consensus_support = after_gossip.mean(axis=0)
        consensus_supports.append(consensus_support)
        node_average_objectives.append(
            _product_node_average_objective(after_gossip, weights, dataset.continuous_axis_measures)
        )
        node_average_true_errors.append(
            float(
                np.mean(
                    [
                        true_measure_density_error(support, weights, dataset, bandwidth=float(bandwidth))
                        for support in after_gossip
                    ]
                )
            )
        )
        cached_rounds.append(
            ContinuousMountainRound(
                round_idx=int(x_result.round_idx) + 1,
                before_local=before_local,
                after_local=after_local,
                after_gossip=after_gossip,
                consensus_support=consensus_support,
                consensus_residual=continuous_consensus_residual(after_gossip),
                continuous_objective=_product_continuous_objective(
                    consensus_support,
                    weights,
                    dataset.continuous_axis_measures,
                ),
            )
        )

    centralized_full_history = centralized_free_support_history(
        dataset.local_measures,
        initial_support=initial_support,
        num_iterations=max(int(centralized_rounds), int(rounds)),
    )
    centralized_history = np.asarray(centralized_full_history[: int(rounds) + 1], dtype=np.float64)
    reference_support = np.asarray(centralized_full_history[-1], dtype=np.float64)
    reference_objective = _product_continuous_objective(reference_support, weights, dataset.continuous_axis_measures)
    centralized_objectives = np.asarray(
        [
            _product_continuous_objective(support, weights, dataset.continuous_axis_measures)
            for support in centralized_history
        ],
        dtype=np.float64,
    )
    initial_true_error = float(node_average_true_errors[0])
    true_errors = true_measure_density_error_history(
        consensus_supports,
        weights,
        dataset,
        bandwidth=float(bandwidth),
    )
    centralized_true_errors = true_measure_density_error_history(
        centralized_history,
        weights,
        dataset,
        bandwidth=float(bandwidth),
    )
    return ContinuousMountainSimulation(
        initial_supports=initial_supports,
        weights=weights,
        adjacency=adjacency,
        mixing_matrix=mixing,
        rounds=cached_rounds,
        reference_support=reference_support,
        reference_objective=reference_objective,
        centralized_support_history=centralized_history,
        centralized_objective_history=centralized_objectives,
        node_average_objective_history=np.asarray(node_average_objectives, dtype=np.float64),
        true_peak_parameters=true_signal_peak_reference(dataset),
        true_density=true_signal_density(dataset),
        initial_true_measure_error=initial_true_error,
        true_measure_error_history=true_errors,
        centralized_true_measure_error_history=centralized_true_errors,
        node_average_true_measure_error_history=np.asarray(node_average_true_errors, dtype=np.float64),
        algorithm_measure_type=dataset.algorithm_measure_type,
    )


def _normalize_topology_name(topology: str) -> str:
    return str(topology).lower().strip().replace("_", "-")


def _grid_layout_shape(num_nodes: int) -> tuple[int, int]:
    n = int(num_nodes)
    cols = int(np.ceil(np.sqrt(float(n))))
    rows = int(np.ceil(float(n) / float(cols)))
    return rows, cols


def _rectangular_grid_adjacency(num_nodes: int) -> np.ndarray:
    n = int(num_nodes)
    rows, cols = _grid_layout_shape(n)
    adjacency = np.zeros((n, n), dtype=np.float64)
    for idx in range(n):
        row, col = divmod(idx, cols)
        for next_row, next_col in ((row + 1, col), (row, col + 1)):
            neighbor = next_row * cols + next_col
            if next_row < rows and next_col < cols and neighbor < n:
                adjacency[idx, neighbor] = 1.0
                adjacency[neighbor, idx] = 1.0
    return adjacency


def _continuous_demo_adjacency(num_nodes: int, topology: str, *, seed: int) -> np.ndarray:
    topology_key = _normalize_topology_name(topology)
    if topology_key == "grid":
        return _rectangular_grid_adjacency(int(num_nodes))
    return build_demo_adjacency(int(num_nodes), topology_key, seed=int(seed))


def run_continuous_mountain_simulation(
    dataset: MountainDataset,
    *,
    num_support: int = DEFAULT_NUM_SUPPORT,
    rounds: int = DEFAULT_ROUNDS,
    gossip_steps: int = DEFAULT_GOSSIP_STEPS,
    seed: int = DEFAULT_SEED,
    topology: str = DEFAULT_TOPOLOGY,
    eta: float = DEFAULT_ETA,
    solver: str = DEFAULT_SOLVER,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
    centralized_rounds: int = DEFAULT_CENTRALIZED_ROUNDS,
    bandwidth: float = DEFAULT_BANDWIDTH,
) -> ContinuousMountainSimulation:
    if dataset.scene == "single-peak" and dataset.continuous_axis_measures is not None:
        return _run_single_peak_continuous_product_simulation(
            dataset,
            num_support=int(num_support),
            rounds=int(rounds),
            gossip_steps=int(gossip_steps),
            seed=int(seed),
            topology=str(topology),
            eta=float(eta),
            centralized_rounds=int(centralized_rounds),
            bandwidth=float(bandwidth),
        )

    n = len(dataset.local_measures)
    adjacency = _continuous_demo_adjacency(n, topology, seed=int(seed))
    initial_support = make_initial_mountain_support(seed=int(seed), num_support=int(num_support), scene=dataset.scene)
    cache = run_cached_interpolate_then_gossip(
        measures=dataset.local_measures,
        adjacency=adjacency,
        num_support=int(num_support),
        seed=int(seed),
        rounds=int(rounds),
        gossip_steps=int(gossip_steps),
        eta=float(eta),
        solver=str(solver),
        sinkhorn_reg=float(sinkhorn_reg),
        initial_support=initial_support,
        topology=topology,
    )
    reference = centralized_free_support_reference(
        dataset.local_measures,
        initial_support=initial_support,
        num_iterations=max(1, int(centralized_rounds)),
    )
    reference_objective = estimated_consensus_barycenter_objective(
        reference,
        cache.weights,
        dataset.local_measures,
        solver=str(solver),
        sinkhorn_reg=float(sinkhorn_reg),
    )
    centralized_history = centralized_free_support_history(
        dataset.local_measures,
        initial_support=initial_support,
        num_iterations=max(1, int(rounds)),
    )
    centralized_objectives = objective_history_for_supports(
        centralized_history,
        cache.weights,
        dataset.local_measures,
        solver=str(solver),
        sinkhorn_reg=float(sinkhorn_reg),
    )
    true_density = true_signal_density(dataset)
    true_peak_parameters = true_signal_peak_reference(dataset)
    initial_true_errors = [
        true_measure_density_error(
            np.asarray(support, dtype=np.float64),
            cache.weights,
            dataset,
            bandwidth=float(bandwidth),
        )
        for support in np.asarray(cache.initial_supports, dtype=np.float64)
    ]
    initial_true_error = float(np.mean(initial_true_errors))
    true_errors = true_measure_density_error_history(
        [np.asarray(initial_support, dtype=np.float64)]
        + [np.asarray(item.consensus_support, dtype=np.float64) for item in cache.rounds],
        cache.weights,
        dataset,
        bandwidth=float(bandwidth),
    )
    centralized_true_errors = true_measure_density_error_history(
        centralized_history,
        cache.weights,
        dataset,
        bandwidth=float(bandwidth),
    )
    node_average_true_errors = np.asarray(
        [initial_true_error]
        + [
            float(
                np.mean(
                    [
                        true_measure_density_error(
                            np.asarray(support, dtype=np.float64),
                            cache.weights,
                            dataset,
                            bandwidth=float(bandwidth),
                        )
                        for support in np.asarray(item.after_gossip, dtype=np.float64)
                    ]
                )
            )
            for item in cache.rounds
        ],
        dtype=np.float64,
    )
    initial_objective = estimated_consensus_barycenter_objective(
        initial_support,
        cache.weights,
        dataset.local_measures,
        solver=str(solver),
        sinkhorn_reg=float(sinkhorn_reg),
    )
    node_average_objectives = np.asarray(
        [float(initial_objective)]
        + [
            float(
                np.mean(
                    [
                        estimated_consensus_barycenter_objective(
                            np.asarray(support, dtype=np.float64),
                            cache.weights,
                            dataset.local_measures,
                            solver=str(solver),
                            sinkhorn_reg=float(sinkhorn_reg),
                        )
                        for support in np.asarray(item.after_gossip, dtype=np.float64)
                    ]
                )
            )
            for item in cache.rounds
        ],
        dtype=np.float64,
    )
    cached_rounds = [
        ContinuousMountainRound(
            round_idx=int(item.round_idx) + 1,
            before_local=np.asarray(item.before_local, dtype=np.float64),
            after_local=np.asarray(item.after_local, dtype=np.float64),
            after_gossip=np.asarray(item.after_gossip, dtype=np.float64),
            consensus_support=np.asarray(item.consensus_support, dtype=np.float64),
            consensus_residual=float(item.post_gossip_consensus_residual),
            continuous_objective=float(item.estimated_consensus_objective),
        )
        for item in cache.rounds
    ]
    return ContinuousMountainSimulation(
        initial_supports=np.asarray(cache.initial_supports, dtype=np.float64),
        weights=np.asarray(cache.weights, dtype=np.float64),
        adjacency=adjacency,
        mixing_matrix=np.asarray(cache.mixing_matrix, dtype=np.float64),
        rounds=cached_rounds,
        reference_support=reference,
        reference_objective=reference_objective,
        centralized_support_history=centralized_history,
        centralized_objective_history=centralized_objectives,
        node_average_objective_history=node_average_objectives,
        true_peak_parameters=true_peak_parameters,
        true_density=true_density,
        initial_true_measure_error=initial_true_error,
        true_measure_error_history=true_errors,
        centralized_true_measure_error_history=centralized_true_errors,
        node_average_true_measure_error_history=node_average_true_errors,
        algorithm_measure_type=dataset.algorithm_measure_type,
    )


def _metrics(simulation: ContinuousMountainSimulation, *, config: dict[str, Any]) -> dict[str, Any]:
    algorithm_measure_type = str(simulation.algorithm_measure_type)
    objective_history = _topology_wb_objective_values(simulation)
    final_objective = float(objective_history[-1])
    reference_objective = float(simulation.reference_objective)
    true_errors = np.asarray(simulation.true_measure_error_history, dtype=np.float64)
    centralized_true_errors = np.asarray(simulation.centralized_true_measure_error_history, dtype=np.float64)
    initial_true_error = float(simulation.initial_true_measure_error)
    true_gap = _normalized_true_measure_gap(true_errors, initial_true_error)
    centralized_true_gap = _normalized_true_measure_gap(centralized_true_errors, initial_true_error)
    initial_supports = np.asarray(simulation.initial_supports, dtype=np.float64)
    shared_initialization_max_deviation = float(
        np.max(np.linalg.norm(initial_supports - initial_supports[0][None, :, :], axis=(1, 2)))
    )
    return {
        "concept": "continuous_mountain_barycenter",
        "dimension": 2,
        "scene": str(config["scene"]),
        "rendered_as": "continuous_3d_kde_surface_from_algorithm_supports",
        "algorithm": (
            "InterpolateThenGossipRunner over exact Gaussian1D coordinate marginals"
            if algorithm_measure_type == "exact_product_gaussian_1d_continuous_measures"
            else "InterpolateThenGossipRunner over empirical samples from continuous Gaussian densities"
        ),
        "algorithm_measure_type": algorithm_measure_type,
        "observation_model": (
            (
                "For the single-peak story, the latent signal is a Gaussian peak at the average center; each client "
                "observes an exact product Gaussian1D continuous measure in a different position. Empirical samples are "
                "generated only for local-data visualization."
            )
            if algorithm_measure_type == "exact_product_gaussian_1d_continuous_measures"
            else (
                "For multi-peak, each client observes ordered Gaussian components with center, width, and amplitude "
                "perturbations, represented by empirical samples from the continuous density."
            )
        ),
        "objective_name": "wb_objective",
        "curve_metric": "wb_objective",
        "curve_y_axis": "WB Objective",
        "true_measure_definition": "rho_true is the analytic Gaussian peak or ordered Gaussian mixture obtained by averaging local peak parameters.",
        "wb_objective_name": "estimated_free_support_wb_objective",
        "centralized_reference_method": (
            "POT ot.lp.free_support_barycenter, Cuturi-Doucet 2014 Algorithm 2, fixed uniform barycenter weights"
        ),
        "centralized_reference_measure_note": (
            (
                "Single-peak decentralized updates use exact Gaussian1D product marginals; the centralized WB reference "
                "uses POT free_support_barycenter on deterministic empirical local measures generated from the same "
                "continuous densities so every centralized panel uses the same paper implementation."
            )
            if algorithm_measure_type == "exact_product_gaussian_1d_continuous_measures"
            else "Centralized WB reference uses POT free_support_barycenter on empirical samples from the continuous densities."
        ),
        "uses_core_runner": bool(simulation.uses_core_runner),
        "discrete_particle_rendering": False,
        "num_nodes": int(config["num_nodes"]),
        "num_components": int(config["num_components"]),
        "num_support": int(config["num_support"]),
        "local_measure_size": int(config["local_measure_size"]),
        "final_decentralized_objective": final_objective,
        "centralized_reference_objective": reference_objective,
        "w2_objective_history": [float(value) for value in objective_history],
        "centralized_objective_history": [float(value) for value in simulation.centralized_objective_history],
        "initial_true_measure_density_error": initial_true_error,
        "shared_initialization_max_deviation": shared_initialization_max_deviation,
        "true_measure_density_error_history": [float(value) for value in true_errors],
        "centralized_true_measure_density_error_history": [float(value) for value in centralized_true_errors],
        "normalized_true_measure_density_gap": [float(value) for value in true_gap],
        "centralized_normalized_true_measure_density_gap": [float(value) for value in centralized_true_gap],
        "node_average_true_measure_density_error_history": [
            float(value) for value in simulation.node_average_true_measure_error_history
        ],
        "post_gossip_support_consensus_residuals": simulation.consensus_residuals.tolist(),
        "initial_support_centroid": simulation.initial_supports[0].mean(axis=0).tolist(),
        "reference_support_centroid": simulation.reference_support.mean(axis=0).tolist(),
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
    return light.shade(np.asarray(z, dtype=np.float64), cmap=plt.get_cmap(cmap_name), vert_exag=0.78, blend_mode="soft")


def _style_surface_axis(
    ax: Any,
    *,
    title: str,
    title_color: str = PALETTE["ink"],
    azim: float = -58.0,
    fontsize: int = 13,
    zoom: float = 1.0,
) -> None:
    ax.set_title(title, loc="left", fontsize=fontsize, fontweight="bold", color=title_color, pad=4)
    ax.view_init(elev=34.0, azim=float(azim))
    ax.set_proj_type("ortho")
    ax.set_xlim(DEFAULT_EXTENT[0], DEFAULT_EXTENT[1])
    ax.set_ylim(DEFAULT_EXTENT[2], DEFAULT_EXTENT[3])
    ax.set_zlim(0.0, 1.05)
    try:
        ax.set_box_aspect((1.0, 1.0, 0.46), zoom=float(zoom))
    except TypeError:
        ax.set_box_aspect((1.0, 1.0, 0.46))
    ax.set_axis_off()
    ax.grid(False)
    ax.set_facecolor("white")


def _draw_surface(
    ax: Any,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    density: np.ndarray,
    *,
    cmap_name: str = "turbo",
    stride: int = 1,
) -> None:
    z = np.asarray(density, dtype=np.float64)
    step = max(1, int(stride))
    ax.plot_surface(
        grid_x,
        grid_y,
        z,
        facecolors=_surface_colors(z, cmap_name=cmap_name),
        rstride=step,
        cstride=step,
        linewidth=0.0,
        antialiased=True,
        shade=False,
    )
    ax.contourf(grid_x, grid_y, z, zdir="z", offset=0.0, levels=14, cmap=cmap_name, alpha=0.16)


def _draw_curve(ax: Any, metrics: dict[str, Any], *, upto_round: int | None = None) -> None:
    values = np.asarray(metrics["w2_objective_history"], dtype=np.float64)
    centralized = np.asarray(metrics.get("centralized_objective_history", []), dtype=np.float64)
    rounds = np.arange(0, len(values))
    visible = len(values) if upto_round is None else max(1, min(int(upto_round) + 1, len(values)))
    ax.plot(rounds, values, color=PALETTE["edge"], linewidth=2.0)
    if centralized.size:
        centralized_rounds = np.arange(0, len(centralized))
        ax.plot(centralized_rounds, centralized, color=PALETTE["orange"], linewidth=2.4, alpha=0.88, label="Centralized WB")
    ax.plot(rounds[:visible], values[:visible], color=PALETTE["blue"], linewidth=3.0, label="Decentralized WB")
    ax.scatter([rounds[visible - 1]], [values[visible - 1]], color=PALETTE["blue"], s=36, zorder=4)
    ax.set_title("WB Objective", loc="left", fontsize=16, fontweight="bold", color=PALETTE["ink"], pad=4)
    ax.set_xlabel("Round", fontsize=13, color=PALETTE["muted"])
    ax.set_ylabel("WB Objective", fontsize=13, color=PALETTE["muted"], labelpad=3)
    ax.set_xlim(0, max(1, len(values) - 1))
    _set_adaptive_objective_ylim(ax, values, centralized)
    if centralized.size:
        ax.legend(loc="upper right", fontsize=12, frameon=False)
    ax.grid(True, color=PALETTE["light"], linewidth=0.9)
    ax.tick_params(labelsize=11, colors=PALETTE["muted"], pad=2)
    for spine in ax.spines.values():
        spine.set_color(PALETTE["light"])


def _topology_positions(topology: str, num_nodes: int, *, seed: int) -> np.ndarray:
    topology_key = _normalize_topology_name(topology)
    n = int(num_nodes)
    if n <= 0:
        raise ValueError("num_nodes must be positive")
    if topology_key == "star":
        positions = np.zeros((n, 2), dtype=np.float64)
        positions[0] = np.asarray([0.5, 0.5], dtype=np.float64)
        if n > 1:
            angles = np.linspace(np.pi / 2.0, np.pi / 2.0 + 2.0 * np.pi, n - 1, endpoint=False)
            positions[1:, 0] = 0.5 + 0.39 * np.cos(angles)
            positions[1:, 1] = 0.5 + 0.39 * np.sin(angles)
        return positions
    if topology_key == "grid":
        rows, cols = _grid_layout_shape(n)
        positions = np.zeros((n, 2), dtype=np.float64)
        for idx in range(n):
            row, col = divmod(idx, cols)
            x = (float(col) + 0.5) / float(cols)
            y = 1.0 - (float(row) + 0.5) / float(rows)
            positions[idx] = np.asarray([x, y], dtype=np.float64)
        return 0.10 + 0.80 * positions
    if topology_key == "random-geometric":
        rng = np.random.default_rng(int(seed))
        return 0.08 + 0.84 * rng.uniform(0.0, 1.0, size=(n, 2))
    angles = np.linspace(np.pi / 2.0, np.pi / 2.0 + 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([0.5 + 0.39 * np.cos(angles), 0.5 + 0.39 * np.sin(angles)])


def _draw_topology_gallery_item(
    ax: Any,
    *,
    topology: str,
    num_nodes: int,
    seed: int,
) -> None:
    adjacency = _continuous_demo_adjacency(int(num_nodes), topology, seed=int(seed))
    positions = _topology_positions(topology, int(num_nodes), seed=int(seed))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.set_facecolor("white")
    ax.axis("off")
    for i in range(adjacency.shape[0]):
        for j in range(i + 1, adjacency.shape[1]):
            if adjacency[i, j] > 0.0:
                ax.plot(
                    [positions[i, 0], positions[j, 0]],
                    [positions[i, 1], positions[j, 1]],
                    color=PALETTE["blue"],
                    linewidth=2.2,
                    alpha=0.82,
                    zorder=1,
                )
    ax.scatter(
        positions[:, 0],
        positions[:, 1],
        s=82.0,
        facecolors="#f8fafc",
        edgecolors=PALETTE["ink"],
        linewidths=1.0,
        zorder=2,
    )


def save_topology_gallery_png(
    output_dir: Path,
    *,
    num_nodes: int,
    seed: int,
    dpi: int,
) -> Path:
    plt = _configure_matplotlib()
    topology_dir = output_dir / "topology_animations"
    topology_dir.mkdir(parents=True, exist_ok=True)
    path = topology_dir / "topology_gallery.png"
    fig, axes = plt.subplots(1, len(TOPOLOGY_ORDER), figsize=(12.4, 1.95), dpi=int(dpi), facecolor="white")
    fig.subplots_adjust(left=0.004, right=0.996, top=0.765, bottom=0.018, wspace=0.045)
    for ax, topology in zip(np.ravel(axes), TOPOLOGY_ORDER, strict=True):
        _draw_topology_gallery_item(ax, topology=topology, num_nodes=int(num_nodes), seed=int(seed))
        title_size = 17 if topology != "random-geometric" else 15
        ax.set_title(
            TOPOLOGY_LABELS[topology],
            fontsize=title_size,
            fontweight="semibold",
            color=PALETTE["ink"],
            pad=5,
        )
    fig.savefig(path, dpi=int(dpi), facecolor="white", edgecolor="white")
    plt.close(fig)
    return path


def _draw_network_peak_snapshot(
    ax: Any,
    *,
    dataset: MountainDataset,
    node_peaks: np.ndarray,
    topology: str,
    adjacency: np.ndarray,
    seed: int,
    edge_color: str,
    thumbnail_edge_color: str,
    thumbnail_edge_width: float,
    bandwidth: float = DEFAULT_BANDWIDTH,
) -> None:
    positions = _topology_positions(topology, int(node_peaks.shape[0]), seed=int(seed))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(PALETTE["paper"])
    for i in range(adjacency.shape[0]):
        for j in range(i + 1, adjacency.shape[1]):
            if adjacency[i, j] > 0.0:
                ax.plot(
                    [positions[i, 0], positions[j, 0]],
                    [positions[i, 1], positions[j, 1]],
                    color=edge_color,
                    linewidth=2.2,
                    alpha=0.78,
                    zorder=1,
                )
    thumbnail_size = 0.175 if int(node_peaks.shape[0]) <= 6 else 0.145
    for idx, support in enumerate(np.asarray(node_peaks, dtype=np.float64)):
        x, y = positions[idx]
        left = float(np.clip(x - 0.5 * thumbnail_size, 0.0, 1.0 - thumbnail_size))
        bottom = float(np.clip(y - 0.5 * thumbnail_size, 0.0, 1.0 - thumbnail_size))
        inset = ax.inset_axes([left, bottom, thumbnail_size, thumbnail_size], transform=ax.transAxes)
        density = density_from_supports(support, dataset.grid_x, dataset.grid_y, bandwidth=float(bandwidth))
        inset.imshow(density, cmap="turbo", vmin=0.0, vmax=1.0, origin="lower")
        inset.set_xticks([])
        inset.set_yticks([])
        inset.set_facecolor("black")
        for spine in inset.spines.values():
            spine.set_visible(True)
            spine.set_color(thumbnail_edge_color)
            spine.set_linewidth(float(thumbnail_edge_width))


def _topology_wb_objective_values(simulation: ContinuousMountainSimulation) -> np.ndarray:
    initial = np.asarray(simulation.node_average_objective_history, dtype=np.float64)
    rounds = np.asarray(simulation.objective_history, dtype=np.float64)
    if initial.size == rounds.size + 1:
        return np.concatenate([initial[:1], rounds])
    return initial


def _topology_centralized_wb_objective_values(simulation: ContinuousMountainSimulation) -> np.ndarray:
    return np.asarray(simulation.centralized_objective_history, dtype=np.float64)


def _topology_curve_y_upper(simulations: dict[str, ContinuousMountainSimulation]) -> float:
    values: list[float] = []
    for simulation in simulations.values():
        objective = _topology_wb_objective_values(simulation)
        centralized_objective = _topology_centralized_wb_objective_values(simulation)
        if objective.size:
            values.append(float(np.max(objective)))
        if centralized_objective.size:
            values.append(float(np.max(centralized_objective)))
    if not values:
        return 1.0
    return float(np.max(values))


def _draw_topology_objective_curve(
    ax: Any,
    *,
    simulation: ContinuousMountainSimulation,
    completed_rounds: int,
    y_upper: float | None = None,
) -> None:
    objective = _topology_wb_objective_values(simulation)
    centralized_objective = _topology_centralized_wb_objective_values(simulation)
    rounds = np.arange(0, len(objective))
    visible = max(0, min(int(completed_rounds) + 1, len(objective)))
    ax.plot(rounds, objective, color=PALETTE["edge"], linewidth=2.2, alpha=0.95)
    ax.plot(
        np.arange(0, len(centralized_objective)),
        centralized_objective,
        color=PALETTE["orange"],
        linewidth=2.4,
        alpha=0.88,
        label="Centralized WB",
    )
    if visible > 0:
        ax.plot(rounds[:visible], objective[:visible], color=PALETTE["blue"], linewidth=3.0, label="Decentralized WB")
        ax.scatter([rounds[visible - 1]], [objective[visible - 1]], color=PALETTE["blue"], s=32, zorder=4)
        centralized_visible = min(visible, len(centralized_objective))
        if centralized_visible > 0:
            ax.scatter(
                [centralized_visible - 1],
                [centralized_objective[centralized_visible - 1]],
                color=PALETTE["orange"],
                s=28,
                zorder=4,
            )
    ax.set_title("C  WB Objective", loc="left", pad=4, fontsize=21, color=PALETTE["ink"], fontweight="semibold")
    ax.set_xlabel("Round", fontsize=14, color=PALETTE["muted"])
    ax.set_ylabel("WB Objective", fontsize=13, color=PALETTE["muted"], labelpad=3)
    _set_adaptive_objective_ylim(ax, objective, centralized_objective, upper=y_upper)
    ax.grid(True, color=PALETTE["light"], linewidth=0.9)
    ax.tick_params(axis="both", labelsize=12, colors=PALETTE["muted"], pad=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["ink"])
    ax.spines["bottom"].set_color(PALETTE["ink"])
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    if visible > 0:
        ax.legend(loc="upper right", fontsize=12, frameon=False)


def _topology_animation_states(simulation: ContinuousMountainSimulation) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = [
        {
            "phase": "Shared barycenter initialization",
            "round": 0,
            "completed": 0,
            "node_peaks": simulation.initial_supports,
            "consensus_peaks": simulation.initial_supports.mean(axis=0),
            "edge_color": PALETTE["edge"],
            "thumbnail_edge_color": PALETTE["ink"],
            "thumbnail_edge_width": 1.0,
            "title_color": PALETTE["muted"],
            "duration_multiplier": TOPOLOGY_INITIALIZATION_HOLD_MULTIPLIER,
        }
    ]
    total_rounds = len(simulation.rounds)
    for item in simulation.rounds:
        round_idx = int(item.round_idx)
        states.append(
            {
                "phase": "Local interpolation",
                "round": round_idx,
                "completed": round_idx - 1,
                "node_peaks": item.after_local,
                "consensus_peaks": item.after_local.mean(axis=0),
                "edge_color": PALETTE["edge"],
                "thumbnail_edge_color": PALETTE["orange"],
                "thumbnail_edge_width": 2.5,
                "title_color": PALETTE["orange"],
                "duration_multiplier": TOPOLOGY_LOCAL_HOLD_MULTIPLIER,
            }
        )
        states.append(
            {
                "phase": "Neighbor gossip",
                "round": round_idx,
                "completed": round_idx,
                "node_peaks": item.after_gossip,
                "consensus_peaks": item.consensus_support,
                "edge_color": PALETTE["blue"],
                "thumbnail_edge_color": PALETTE["ink"],
                "thumbnail_edge_width": 1.0,
                "title_color": PALETTE["blue"],
                "duration_multiplier": 1,
            }
        )
        if round_idx < total_rounds:
            states.append(
                {
                    "phase": "Communication pause",
                    "round": round_idx,
                    "completed": round_idx,
                    "node_peaks": item.after_gossip,
                    "consensus_peaks": item.consensus_support,
                    "edge_color": PALETTE["edge"],
                    "thumbnail_edge_color": PALETTE["ink"],
                    "thumbnail_edge_width": 1.0,
                    "title_color": PALETTE["muted"],
                    "duration_multiplier": 1,
                }
            )
    return states


def _render_topology_animation_frame(
    dataset: MountainDataset,
    simulation: ContinuousMountainSimulation,
    *,
    topology: str,
    seed: int,
    state: dict[str, Any],
    dpi: int,
    bandwidth: float = DEFAULT_BANDWIDTH,
    curve_y_upper: float | None = None,
) -> Any:
    plt = _configure_matplotlib()
    fig = plt.figure(figsize=(10.35, 3.65), dpi=int(dpi), constrained_layout=False, facecolor=PALETTE["paper"])
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[0.98, 1.03, 1.15],
        left=0.024,
        right=0.986,
        top=0.780,
        bottom=0.125,
        wspace=0.085,
    )
    ax_graph = fig.add_subplot(grid[0, 0])
    _draw_network_peak_snapshot(
        ax_graph,
        dataset=dataset,
        node_peaks=np.asarray(state["node_peaks"], dtype=np.float64),
        topology=topology,
        adjacency=simulation.adjacency,
        seed=int(seed),
        edge_color=str(state["edge_color"]),
        thumbnail_edge_color=str(state["thumbnail_edge_color"]),
        thumbnail_edge_width=float(state["thumbnail_edge_width"]),
        bandwidth=float(bandwidth),
    )
    ax_graph.set_title(
        f"A  {TOPOLOGY_LABELS[topology]}",
        loc="left",
        pad=5,
        fontsize=22,
        color=PALETTE["ink"],
        fontweight="semibold",
    )
    ax_consensus = fig.add_subplot(grid[0, 1], projection="3d")
    current_density = density_from_supports(
        np.asarray(state["consensus_peaks"], dtype=np.float64),
        dataset.grid_x,
        dataset.grid_y,
        bandwidth=float(bandwidth),
    )
    _style_surface_axis(ax_consensus, title="B  Consensus", title_color=PALETTE["ink"], azim=-58.0, fontsize=22)
    _draw_surface(ax_consensus, dataset.grid_x, dataset.grid_y, current_density, stride=2)
    ax_objective = fig.add_subplot(grid[0, 2])
    box = ax_objective.get_position()
    ax_objective.set_position([box.x0 + 0.018, box.y0, box.width - 0.018, box.height])
    _draw_topology_objective_curve(
        ax_objective,
        simulation=simulation,
        completed_rounds=int(state["completed"]),
        y_upper=curve_y_upper,
    )
    shown_round = int(state["round"])
    title = str(state["phase"]) if shown_round == 0 else f"Round {shown_round}/{len(simulation.rounds)}: {state['phase']}"
    fig.suptitle(title, fontsize=27, fontweight="semibold", y=0.968, color=str(state["title_color"]))
    image = _canvas_to_image(fig)
    plt.close(fig)
    return image


def save_topology_animation_gifs(
    dataset: MountainDataset,
    output_dir: Path,
    *,
    seed: int,
    rounds: int,
    gossip_steps: int,
    eta: float,
    solver: str,
    sinkhorn_reg: float,
    centralized_rounds: int,
    num_support: int,
    bandwidth: float,
    dpi: int,
    fps: int,
) -> dict[str, Path]:
    topology_dir = output_dir / "topology_animations"
    topology_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    topology_fps = max(1, min(int(fps), TOPOLOGY_GIF_MAX_FPS))
    base_duration = max(1, int(round(1000.0 / float(topology_fps))))
    simulations: dict[str, ContinuousMountainSimulation] = {}
    for topology in TOPOLOGY_ORDER:
        simulations[topology] = run_continuous_mountain_simulation(
            dataset,
            rounds=int(rounds),
            gossip_steps=int(gossip_steps),
            seed=int(seed),
            topology=topology,
            eta=float(eta),
            solver=str(solver),
            sinkhorn_reg=float(sinkhorn_reg),
            centralized_rounds=int(centralized_rounds),
            num_support=int(num_support),
            bandwidth=float(bandwidth),
        )
    curve_y_upper = _topology_curve_y_upper(simulations)
    for topology, simulation in simulations.items():
        states = _topology_animation_states(simulation)
        frames = [
            _render_topology_animation_frame(
                dataset,
                simulation,
                topology=topology,
                seed=int(seed),
                state=state,
                dpi=int(dpi),
                bandwidth=float(bandwidth),
                curve_y_upper=float(curve_y_upper),
            )
            for state in states
        ]
        durations = [base_duration * max(1, int(state["duration_multiplier"])) for state in states]
        path = topology_dir / f"{topology}.gif"
        _write_gif(path, frames, durations)
        paths[topology] = path
    return paths


def save_local_mountains_png(dataset: MountainDataset, output_dir: Path, *, dpi: int) -> Path:
    plt = _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "local_mountain_distributions.png"
    cols = min(5, len(dataset.local_densities))
    rows = int(np.ceil(len(dataset.local_densities) / float(cols)))
    fig = plt.figure(figsize=(2.86 * cols, 2.72 * rows), dpi=int(dpi), facecolor="white")
    for idx, density in enumerate(dataset.local_densities):
        ax = fig.add_subplot(rows, cols, idx + 1, projection="3d")
        _style_surface_axis(ax, title=f"Node {idx + 1}", azim=-58.0 + 10.0 * idx, fontsize=16)
        _draw_surface(ax, dataset.grid_x, dataset.grid_y, density)
    fig.subplots_adjust(left=0.004, right=0.996, bottom=0.015, top=0.91, wspace=0.000, hspace=0.035)
    fig.savefig(path, dpi=int(dpi), facecolor="white")
    plt.close(fig)
    return path


def save_final_png(
    dataset: MountainDataset,
    simulation: ContinuousMountainSimulation,
    metrics: dict[str, Any],
    output_dir: Path,
    *,
    dpi: int,
    bandwidth: float = DEFAULT_BANDWIDTH,
) -> Path:
    plt = _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "mountain_barycenter_final.png"
    final_density = density_from_supports(
        simulation.rounds[-1].consensus_support,
        dataset.grid_x,
        dataset.grid_y,
        weights=simulation.weights,
        bandwidth=float(bandwidth),
    )
    reference_density = density_from_supports(
        simulation.reference_support,
        dataset.grid_x,
        dataset.grid_y,
        weights=simulation.weights,
        bandwidth=float(bandwidth),
    )
    average_density = np.mean(np.stack(dataset.local_densities, axis=0), axis=0)
    average_density = average_density / max(float(average_density.max()), 1e-12)
    fig = plt.figure(figsize=(14.8, 7.05), dpi=int(dpi), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[3.05, 1.25], width_ratios=[1.0, 1.12, 1.12], wspace=0.025, hspace=0.130)
    local_title = "A  Local measures" if dataset.scene == "single-peak" else "A  Local average"
    panels = [
        (local_title, average_density, PALETTE["ink"]),
        ("B  Network consensus", final_density, PALETTE["blue"]),
        ("C  Centralized W2 reference", reference_density, PALETTE["blue"]),
    ]
    for idx, (title, density, color) in enumerate(panels, start=1):
        ax = fig.add_subplot(grid[0, idx - 1], projection="3d")
        _style_surface_axis(ax, title=title, title_color=color, azim=-58.0, fontsize=19)
        _draw_surface(ax, dataset.grid_x, dataset.grid_y, density)
    ax_curve = fig.add_subplot(grid[1, :])
    _draw_curve(ax_curve, metrics)
    suptitle = "Single-Peak Continuous Wasserstein Barycenter" if dataset.scene == "single-peak" else "Continuous Mountain Wasserstein Barycenter"
    fig.suptitle(suptitle, fontsize=25, fontweight="bold", color=PALETTE["ink"], y=0.982)
    fig.subplots_adjust(left=0.055, right=0.990, bottom=0.075, top=0.895, wspace=0.025, hspace=0.130)
    fig.savefig(path, dpi=int(dpi), facecolor="white")
    plt.close(fig)
    return path


def save_denoising_story_preview(
    dataset: MountainDataset,
    simulation: ContinuousMountainSimulation,
    output_dir: Path,
    *,
    config: dict[str, Any],
    dpi: int,
    bandwidth: float = DEFAULT_BANDWIDTH,
) -> Path:
    """Compact single-frame denoising story with decentralized and centralized curves."""

    plt = _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "denoising_story_preview.png"

    final_density = density_from_supports(
        simulation.rounds[-1].consensus_support,
        dataset.grid_x,
        dataset.grid_y,
        weights=simulation.weights,
        bandwidth=float(bandwidth),
    )
    reference_density = density_from_supports(
        simulation.reference_support,
        dataset.grid_x,
        dataset.grid_y,
        weights=simulation.weights,
        bandwidth=float(bandwidth),
    )
    clean_density = simulation.true_density
    observed_density = np.mean(np.stack(dataset.local_densities, axis=0), axis=0)
    observed_density = observed_density / max(float(observed_density.max()), 1e-12)

    decentralized_objectives = _topology_wb_objective_values(simulation)
    centralized_objectives = _topology_centralized_wb_objective_values(simulation)

    fig = plt.figure(figsize=(10.75, 5.72), dpi=int(dpi), facecolor="white")
    grid = fig.add_gridspec(
        2,
        3,
        width_ratios=[1.02, 1.02, 0.98],
        height_ratios=[1.0, 1.0],
        left=0.002,
        right=0.992,
        top=0.925,
        bottom=0.072,
        wspace=0.028,
        hspace=0.030,
    )
    panels = [
        ("True signal", clean_density, PALETTE["ink"], grid[0, 0]),
        ("Observations in different positions", observed_density, PALETTE["ink"], grid[0, 1]),
        ("Decentralized WB", final_density, PALETTE["blue"], grid[1, 0]),
        ("Centralized WB", reference_density, PALETTE["blue"], grid[1, 1]),
    ]
    for title, density, color, cell in panels:
        ax = fig.add_subplot(cell, projection="3d")
        title_fontsize = 19 if "different positions" in title else 21
        _style_surface_axis(ax, title=title, title_color=color, azim=-58.0, fontsize=title_fontsize, zoom=1.15)
        _draw_surface(ax, dataset.grid_x, dataset.grid_y, density, stride=1)

    ax_curve = fig.add_subplot(grid[:, 2])
    rounds = np.arange(0, len(decentralized_objectives))
    ax_curve.plot(rounds, decentralized_objectives, color=PALETTE["blue"], linewidth=3.2, label="Decentralized WB")
    centralized_rounds = np.arange(0, len(centralized_objectives))
    ax_curve.plot(centralized_rounds, centralized_objectives, color=PALETTE["orange"], linewidth=3.0, label="Centralized WB")
    ax_curve.scatter([rounds[-1]], [decentralized_objectives[-1]], color=PALETTE["blue"], s=48, zorder=4)
    if centralized_objectives.size:
        ax_curve.scatter([centralized_rounds[-1]], [centralized_objectives[-1]], color=PALETTE["orange"], s=48, zorder=4)
    ax_curve.set_title("WB Objective", loc="left", fontsize=22, fontweight="semibold", color=PALETTE["ink"], pad=5)
    ax_curve.set_xlabel("Round / iteration", fontsize=16, color=PALETTE["muted"])
    ax_curve.set_ylabel("WB Objective", fontsize=16, color=PALETTE["muted"], labelpad=7)
    ax_curve.set_xlim(0, max(1, len(decentralized_objectives) - 1))
    _set_adaptive_objective_ylim(ax_curve, decentralized_objectives, centralized_objectives)
    ax_curve.yaxis.set_label_position("right")
    ax_curve.yaxis.tick_right()
    ax_curve.tick_params(axis="y", labelleft=False, labelright=True)
    ax_curve.set_box_aspect(1.0)
    ax_curve.grid(True, color=PALETTE["light"], linewidth=1.0)
    ax_curve.tick_params(axis="both", labelsize=14, colors=PALETTE["muted"], pad=2)
    ax_curve.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="white",
        framealpha=0.86,
        fontsize=14,
    )
    ax_curve.spines["top"].set_visible(False)
    ax_curve.spines["right"].set_visible(False)
    ax_curve.spines["left"].set_color(PALETTE["ink"])
    ax_curve.spines["bottom"].set_color(PALETTE["ink"])

    fig.savefig(path, dpi=int(dpi), facecolor="white")
    plt.close(fig)

    preview_metrics = {
        "y_axis": "WB Objective",
        "objective_definition": "F(X)=average_i W_2^2(X, mu_i) for the local observed measures.",
        "reference": "rho_true is the analytic clean Gaussian signal obtained by averaging the local peak parameters",
        "decentralized_wb_objective_history": [float(value) for value in decentralized_objectives],
        "centralized_wb_objective_history": [float(value) for value in centralized_objectives],
        "config": {
            "topology": str(config["topology"]),
            "eta": float(config["eta"]),
            "gossip_steps": int(config["gossip_steps"]),
            "solver": str(config["solver"]),
            "sinkhorn_reg": float(config["sinkhorn_reg"]),
            "num_support": int(config["num_support"]),
            "rounds": int(config["rounds"]),
        },
    }
    (output_dir / "denoising_story_preview_metrics.json").write_text(
        json.dumps(preview_metrics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _animation_states(simulation: ContinuousMountainSimulation, *, final_orbit_frames: int) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = [
        {
            "phase": "Initialization",
            "round": 0,
            "completed": 0,
            "peaks": simulation.initial_supports.mean(axis=0),
            "azim": -58.0,
            "duration": 1500,
        }
    ]
    for idx, item in enumerate(simulation.rounds, start=1):
        states.append(
            {
                "phase": "Local interpolation",
                "round": idx,
                "completed": idx,
                "peaks": item.after_local.mean(axis=0),
                "azim": -58.0,
                "duration": 500,
            }
        )
        states.append(
            {
                "phase": "Neighbor gossip",
                "round": idx,
                "completed": idx,
                "peaks": item.consensus_support,
                "azim": -58.0,
                "duration": 590,
            }
        )
    for orbit_idx in range(max(1, int(final_orbit_frames))):
        states.append(
            {
                "phase": "Final synchronized rotation",
                "round": len(simulation.rounds),
                "completed": len(simulation.rounds),
                "peaks": simulation.rounds[-1].consensus_support,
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
    simulation: ContinuousMountainSimulation,
    metrics: dict[str, Any],
    state: dict[str, Any],
    *,
    dpi: int,
    bandwidth: float = DEFAULT_BANDWIDTH,
) -> Any:
    plt = _configure_matplotlib()
    phase = str(state["phase"])
    phase_color = PALETTE["orange"] if "local" in phase.lower() else PALETTE["blue"] if "gossip" in phase.lower() else PALETTE["ink"]
    if "rotation" in phase.lower():
        phase_color = PALETTE["blue"]
    current_density = density_from_supports(
        state["peaks"],
        dataset.grid_x,
        dataset.grid_y,
        weights=simulation.weights,
        bandwidth=float(bandwidth),
    )
    reference_density = density_from_supports(
        simulation.reference_support,
        dataset.grid_x,
        dataset.grid_y,
        weights=simulation.weights,
        bandwidth=float(bandwidth),
    )
    local_average = np.mean(np.stack(dataset.local_densities, axis=0), axis=0)
    local_average = local_average / max(float(local_average.max()), 1e-12)
    fig = plt.figure(figsize=(14.8, 7.35), dpi=int(dpi), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[3.15, 1.25], width_ratios=[1.0, 1.12, 1.12], wspace=0.025, hspace=0.145)
    local_title = "Client observations" if dataset.scene == "single-peak" else "Local average"
    panels = [
        (local_title, local_average, PALETTE["ink"]),
        ("Network consensus", current_density, PALETTE["blue"]),
        ("Centralized W2 reference", reference_density, PALETTE["blue"]),
    ]
    for idx, (title, density, color) in enumerate(panels, start=1):
        ax = fig.add_subplot(grid[0, idx - 1], projection="3d")
        _style_surface_axis(ax, title=title, title_color=color, azim=float(state["azim"]), fontsize=18)
        _draw_surface(ax, dataset.grid_x, dataset.grid_y, density)
    ax_curve = fig.add_subplot(grid[1, :])
    _draw_curve(ax_curve, metrics, upto_round=int(state["completed"]))
    init_title = (
        "Initialization: shared barycenter support"
        if dataset.scene == "single-peak"
        else "Initialization: analytic Gaussian-mixture density"
    )
    title = init_title if int(state["round"]) == 0 else f"Round {state['round']}/{len(simulation.rounds)}: {phase}"
    if "rotation" in phase.lower():
        title = "Final synchronized rotation"
    fig.suptitle(title, fontsize=25, fontweight="bold", color=phase_color, y=0.982)
    fig.subplots_adjust(left=0.055, right=0.990, bottom=0.075, top=0.895, wspace=0.025, hspace=0.145)
    image = _canvas_to_image(fig)
    plt.close(fig)
    return image


def save_animation_gif(
    dataset: MountainDataset,
    simulation: ContinuousMountainSimulation,
    metrics: dict[str, Any],
    output_dir: Path,
    *,
    dpi: int,
    fps: int,
    final_orbit_frames: int,
    bandwidth: float = DEFAULT_BANDWIDTH,
) -> Path:
    path = output_dir / "continuous_mountain_barycenter.gif"
    states = _animation_states(simulation, final_orbit_frames=int(final_orbit_frames))
    frames = [
        _render_animation_frame(dataset, simulation, metrics, state, dpi=int(dpi), bandwidth=float(bandwidth))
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
    denoising_preview_png: Path | None = None,
    topology_gallery_png: Path | None = None,
    topology_animation_paths: dict[str, Path] | None = None,
) -> Path:
    path = output_dir / "metrics.json"
    payload = {
        **metrics,
        "topology_animation_metric": "wb_objective",
        "topology_animation_y_axis": "WB Objective",
        "config": config,
        "outputs": {
            "animation_gif": _relative_path(animation_gif),
            "local_mountains_png": _relative_path(local_png),
            "final_png": _relative_path(final_png),
            "denoising_story_preview": _relative_path(denoising_preview_png),
            "topology_gallery": _relative_path(topology_gallery_png),
            "topology_animations": {
                name: _relative_path(path)
                for name, path in sorted((topology_animation_paths or {}).items())
            },
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a continuous 3D mountain-density visualization backed by the current "
            "decentralized InterpolateThenGossip runner."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "continuous_gmm")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-nodes", type=int, default=DEFAULT_NUM_NODES)
    parser.add_argument(
        "--topology-num-nodes",
        type=int,
        default=DEFAULT_TOPOLOGY_NUM_NODES,
        help="Node count used only for topology comparison animations; the main continuous story keeps --num-nodes.",
    )
    parser.add_argument("--scene", choices=["single-peak", "multi-peak"], default=DEFAULT_SCENE)
    parser.add_argument("--num-components", type=int, default=None, help="Defaults to 1 for single-peak and 4 for multi-peak.")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--gossip-steps", type=int, default=DEFAULT_GOSSIP_STEPS)
    parser.add_argument("--topology", default=DEFAULT_TOPOLOGY)
    parser.add_argument("--eta", type=float, default=DEFAULT_ETA)
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE)
    parser.add_argument(
        "--topology-grid-size",
        type=int,
        default=DEFAULT_TOPOLOGY_GRID_SIZE,
        help="Surface grid used only for topology comparison animations.",
    )
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--final-orbit-frames", type=int, default=DEFAULT_FINAL_ORBIT_FRAMES)
    parser.add_argument("--skip-animation", action="store_true")
    parser.add_argument("--skip-topology-animations", action="store_true")
    parser.add_argument("--num-support", type=int, default=DEFAULT_NUM_SUPPORT)
    parser.add_argument("--local-measure-size", type=int, default=DEFAULT_LOCAL_MEASURE_SIZE)
    parser.add_argument("--centralized-rounds", type=int, default=DEFAULT_CENTRALIZED_ROUNDS)
    parser.add_argument("--solver", choices=["sinkhorn", "emd"], default=DEFAULT_SOLVER)
    parser.add_argument("--sinkhorn-reg", type=float, default=DEFAULT_SINKHORN_REG)
    parser.add_argument("--bandwidth", type=float, default=DEFAULT_BANDWIDTH)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = make_mountain_dataset(
        num_nodes=args.num_nodes,
        grid_size=args.grid_size,
        seed=args.seed,
        scene=args.scene,
        num_components=args.num_components,
        local_measure_size=args.local_measure_size,
    )
    effective_num_components = int(dataset.local_peak_parameters.shape[1])
    simulation = run_continuous_mountain_simulation(
        dataset,
        num_support=args.num_support,
        rounds=args.rounds,
        gossip_steps=args.gossip_steps,
        seed=args.seed,
        topology=args.topology,
        eta=args.eta,
        solver=args.solver,
        sinkhorn_reg=args.sinkhorn_reg,
        centralized_rounds=args.centralized_rounds,
        bandwidth=args.bandwidth,
    )
    config: dict[str, Any] = {
        "seed": int(args.seed),
        "num_nodes": int(args.num_nodes),
        "topology_animation_num_nodes": int(args.topology_num_nodes),
        "scene": str(args.scene),
        "num_components": effective_num_components,
        "num_support": int(args.num_support),
        "local_measure_size": int(args.local_measure_size),
        "rounds": int(args.rounds),
        "gossip_steps": int(args.gossip_steps),
        "topology": str(args.topology),
        "eta": float(args.eta),
        "solver": str(args.solver),
        "sinkhorn_reg": float(args.sinkhorn_reg),
        "bandwidth": float(args.bandwidth),
        "centralized_rounds": int(args.centralized_rounds),
        "grid_size": int(args.grid_size),
        "topology_animation_grid_size": int(args.topology_grid_size),
        "dpi": int(args.dpi),
        "fps": int(args.fps),
        "final_orbit_frames": int(args.final_orbit_frames),
        "skip_animation": bool(args.skip_animation),
        "skip_topology_animations": bool(args.skip_topology_animations),
        "topology_animation_dpi": int(round(float(args.dpi) * TOPOLOGY_EXPORT_DPI_SCALE)),
        "topology_animation_order": list(TOPOLOGY_ORDER),
    }
    metrics = _metrics(simulation, config=config)
    local_png = save_local_mountains_png(dataset, args.output_dir, dpi=args.dpi)
    final_png = save_final_png(dataset, simulation, metrics, args.output_dir, dpi=args.dpi, bandwidth=args.bandwidth)
    denoising_preview_png = save_denoising_story_preview(
        dataset,
        simulation,
        args.output_dir,
        config=config,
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
            simulation,
            metrics,
            args.output_dir,
            dpi=args.dpi,
            fps=args.fps,
            final_orbit_frames=args.final_orbit_frames,
            bandwidth=args.bandwidth,
        )
    topology_gallery_png: Path | None = None
    topology_animation_paths: dict[str, Path] = {}
    if not args.skip_topology_animations:
        topology_dpi = int(config["topology_animation_dpi"])
        topology_dataset = dataset
        if int(args.topology_num_nodes) != int(args.num_nodes) or int(args.topology_grid_size) != int(args.grid_size):
            topology_dataset = make_mountain_dataset(
                num_nodes=args.topology_num_nodes,
                grid_size=args.topology_grid_size,
                seed=args.seed,
                scene=args.scene,
                num_components=args.num_components,
                local_measure_size=args.local_measure_size,
            )
        topology_gallery_png = save_topology_gallery_png(
            args.output_dir,
            num_nodes=args.topology_num_nodes,
            seed=args.seed,
            dpi=topology_dpi,
        )
        topology_animation_paths = save_topology_animation_gifs(
            topology_dataset,
            args.output_dir,
            seed=args.seed,
            rounds=args.rounds,
            gossip_steps=args.gossip_steps,
            eta=args.eta,
            solver=args.solver,
            sinkhorn_reg=args.sinkhorn_reg,
            centralized_rounds=args.centralized_rounds,
            num_support=args.num_support,
            bandwidth=args.bandwidth,
            dpi=topology_dpi,
            fps=args.fps,
        )
    metrics_path = write_metrics_json(
        args.output_dir,
        config=config,
        metrics=metrics,
        local_png=local_png,
        final_png=final_png,
        animation_gif=animation_gif,
        denoising_preview_png=denoising_preview_png,
        topology_gallery_png=topology_gallery_png,
        topology_animation_paths=topology_animation_paths,
    )
    print(
        json.dumps(
            {
                "animation_gif": str(animation_gif) if animation_gif is not None else None,
                "denoising_story_preview": str(denoising_preview_png),
                "local_mountains_png": str(local_png),
                "final_png": str(final_png),
                "metrics": str(metrics_path),
                "topology_animations": {name: str(path) for name, path in sorted(topology_animation_paths.items())},
                "topology_gallery": str(topology_gallery_png) if topology_gallery_png is not None else None,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
