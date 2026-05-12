from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.visualization import build_demo_adjacency, build_demo_mixing_matrix  # noqa: E402


DEFAULT_SEED = 42
DEFAULT_NUM_NODES = 5
DEFAULT_SCENE = "single-peak"
DEFAULT_NUM_COMPONENTS = 1
MULTI_PEAK_COMPONENTS = 4
DEFAULT_ROUNDS = 22
DEFAULT_GOSSIP_STEPS = 4
DEFAULT_TOPOLOGY = "exponential"
DEFAULT_ETA = 0.18
DEFAULT_GRID_SIZE = 112
DEFAULT_DPI = 150
DEFAULT_FPS = 8
DEFAULT_FINAL_ORBIT_FRAMES = 22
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
    grid_x: np.ndarray
    grid_y: np.ndarray
    local_peak_parameters: np.ndarray
    local_densities: list[np.ndarray]
    description: str
    scene: str


@dataclass(frozen=True)
class ContinuousMountainRound:
    round_idx: int
    before_local: np.ndarray
    after_local: np.ndarray
    after_gossip: np.ndarray
    consensus_peaks: np.ndarray
    consensus_residual: float
    continuous_objective: float


@dataclass(frozen=True)
class ContinuousMountainSimulation:
    initial_peaks: np.ndarray
    adjacency: np.ndarray
    mixing_matrix: np.ndarray
    rounds: list[ContinuousMountainRound]
    reference_peaks: np.ndarray
    reference_objective: float

    @property
    def objective_history(self) -> np.ndarray:
        return np.asarray([item.continuous_objective for item in self.rounds], dtype=np.float64)

    @property
    def consensus_residuals(self) -> np.ndarray:
        return np.asarray([item.consensus_residual for item in self.rounds], dtype=np.float64)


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
    _ = local_measure_size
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
    description = (
        "Analytic continuous single-Gaussian mountain distributions. "
        "With equal covariance, the W2 barycenter peak center is the average of local peak centers."
        if scene == "single-peak"
        else (
            "Analytic continuous Gaussian-mixture mountain distributions. "
            "The animation updates ordered peak parameters, not sampled particles."
        )
    )
    return MountainDataset(
        grid_x=grid_x,
        grid_y=grid_y,
        local_peak_parameters=local_peaks,
        local_densities=densities,
        description=description,
        scene=scene,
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


def run_continuous_mountain_simulation(
    dataset: MountainDataset,
    *,
    rounds: int = DEFAULT_ROUNDS,
    gossip_steps: int = DEFAULT_GOSSIP_STEPS,
    seed: int = DEFAULT_SEED,
    topology: str = DEFAULT_TOPOLOGY,
    eta: float = DEFAULT_ETA,
) -> ContinuousMountainSimulation:
    local = np.asarray(dataset.local_peak_parameters, dtype=np.float64)
    n = int(local.shape[0])
    adjacency = build_demo_adjacency(n, topology, seed=int(seed))
    mixing = build_demo_mixing_matrix(adjacency, topology)
    gossip_matrix = np.linalg.matrix_power(mixing, int(gossip_steps))
    initial = make_initial_mountain_peaks(seed=int(seed), num_components=local.shape[1], scene=dataset.scene)
    current = np.repeat(initial[None, :, :], repeats=n, axis=0)
    reference = centralized_peak_reference(local)
    reference_objective = ordered_gaussian_w2_objective(reference, dataset)
    cached_rounds: list[ContinuousMountainRound] = []
    for round_idx in range(1, int(rounds) + 1):
        before_local = current.copy()
        after_local = _normalize_peaks((1.0 - float(eta)) * current + float(eta) * local)
        after_gossip = _normalize_peaks(np.einsum("ij,jka->ika", gossip_matrix, after_local))
        consensus = _normalize_peaks(after_gossip.mean(axis=0))
        cached_rounds.append(
            ContinuousMountainRound(
                round_idx=int(round_idx),
                before_local=before_local,
                after_local=after_local,
                after_gossip=after_gossip,
                consensus_peaks=consensus,
                consensus_residual=continuous_consensus_residual(after_gossip),
                continuous_objective=ordered_gaussian_w2_objective(consensus, dataset),
            )
        )
        current = after_gossip
    return ContinuousMountainSimulation(
        initial_peaks=current * 0.0 + initial[None, :, :],
        adjacency=adjacency,
        mixing_matrix=mixing,
        rounds=cached_rounds,
        reference_peaks=reference,
        reference_objective=reference_objective,
    )


def _metrics(simulation: ContinuousMountainSimulation, *, config: dict[str, Any]) -> dict[str, Any]:
    objective_history = simulation.objective_history
    final_objective = float(objective_history[-1])
    reference_objective = float(simulation.reference_objective)
    return {
        "concept": "continuous_mountain_barycenter",
        "dimension": 2,
        "scene": str(config["scene"]),
        "rendered_as": "analytic_continuous_3d_density_surface",
        "algorithm": "continuous ordered Gaussian interpolate-then-gossip",
        "objective_name": "ordered_diagonal_gaussian_w2_objective",
        "discrete_particle_rendering": False,
        "num_nodes": int(config["num_nodes"]),
        "num_components": int(config["num_components"]),
        "final_decentralized_objective": final_objective,
        "centralized_reference_objective": reference_objective,
        "normalized_objective_gap": float(max((final_objective - reference_objective) / max(abs(reference_objective), 1e-12), 0.0)),
        "w2_objective_history": [float(value) for value in objective_history],
        "post_gossip_parameter_consensus_residuals": simulation.consensus_residuals.tolist(),
        "initial_peak_centers": simulation.initial_peaks[0, :, :2].tolist(),
        "reference_peak_centers": simulation.reference_peaks[:, :2].tolist(),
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
    ax.contourf(grid_x, grid_y, z, zdir="z", offset=0.0, levels=14, cmap=cmap_name, alpha=0.16)


def _draw_curve(ax: Any, metrics: dict[str, Any], *, upto_round: int | None = None) -> None:
    values = np.asarray(metrics["w2_objective_history"], dtype=np.float64)
    ref = float(metrics["centralized_reference_objective"])
    gap = np.maximum((values - ref) / max(abs(ref), 1e-12), 1e-8)
    rounds = np.arange(1, len(gap) + 1)
    visible = len(gap) if upto_round is None else max(1, min(int(upto_round), len(gap)))
    ax.semilogy(rounds, gap, color=PALETTE["edge"], linewidth=2.0)
    ax.semilogy(rounds[:visible], gap[:visible], color=PALETTE["blue"], linewidth=3.0)
    ax.scatter([rounds[visible - 1]], [gap[visible - 1]], color=PALETTE["blue"], s=36, zorder=4)
    ax.set_title("Analytic W2 objective gap", loc="left", fontsize=12, fontweight="bold", color=PALETTE["ink"])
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
    cols = min(5, len(dataset.local_densities))
    rows = int(np.ceil(len(dataset.local_densities) / float(cols)))
    fig = plt.figure(figsize=(3.05 * cols, 2.85 * rows), dpi=int(dpi), facecolor="white")
    for idx, density in enumerate(dataset.local_densities):
        ax = fig.add_subplot(rows, cols, idx + 1, projection="3d")
        _style_surface_axis(ax, title=f"Node {idx + 1}", azim=-58.0 + 10.0 * idx, fontsize=12)
        _draw_surface(ax, dataset.grid_x, dataset.grid_y, density)
    title = "Local Single-Peak Continuous Distributions" if dataset.scene == "single-peak" else "Local Analytic Mountain Distributions"
    fig.suptitle(title, fontsize=18, fontweight="bold", color=PALETTE["ink"], y=0.98)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.86, wspace=0.02, hspace=0.10)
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
) -> Path:
    plt = _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "mountain_barycenter_final.png"
    final_density = density_from_peaks(simulation.rounds[-1].consensus_peaks, dataset.grid_x, dataset.grid_y)
    reference_density = density_from_peaks(simulation.reference_peaks, dataset.grid_x, dataset.grid_y)
    average_density = np.mean(np.stack(dataset.local_densities, axis=0), axis=0)
    average_density = average_density / max(float(average_density.max()), 1e-12)
    fig = plt.figure(figsize=(15.8, 7.6), dpi=int(dpi), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[3.2, 1.05], width_ratios=[1.0, 1.15, 1.15], wspace=0.05, hspace=0.22)
    local_title = "A  Local data: five single peaks" if dataset.scene == "single-peak" and len(dataset.local_densities) == 5 else "A  Local mountain average"
    panels = [
        (local_title, average_density, PALETTE["ink"]),
        ("B  Network consensus density", final_density, PALETTE["blue"]),
        ("C  Centralized W2 reference", reference_density, PALETTE["blue"]),
    ]
    for idx, (title, density, color) in enumerate(panels, start=1):
        ax = fig.add_subplot(grid[0, idx - 1], projection="3d")
        _style_surface_axis(ax, title=title, title_color=color, azim=-58.0, fontsize=15)
        _draw_surface(ax, dataset.grid_x, dataset.grid_y, density)
    ax_curve = fig.add_subplot(grid[1, :])
    _draw_curve(ax_curve, metrics)
    suptitle = "Single-Peak Continuous Wasserstein Barycenter" if dataset.scene == "single-peak" else "Continuous Mountain Wasserstein Barycenter"
    fig.suptitle(suptitle, fontsize=22, fontweight="bold", color=PALETTE["ink"], y=0.985)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.075, top=0.90, wspace=0.05, hspace=0.22)
    fig.savefig(path, dpi=int(dpi), facecolor="white")
    plt.close(fig)
    return path


def _animation_states(simulation: ContinuousMountainSimulation, *, final_orbit_frames: int) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = [
        {
            "phase": "Initialization",
            "round": 0,
            "completed": 0,
            "peaks": simulation.initial_peaks.mean(axis=0),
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
                "peaks": _normalize_peaks(item.after_local.mean(axis=0)),
                "azim": -58.0,
                "duration": 500,
            }
        )
        states.append(
            {
                "phase": "Neighbor gossip",
                "round": idx,
                "completed": idx,
                "peaks": item.consensus_peaks,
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
                "peaks": simulation.rounds[-1].consensus_peaks,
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
) -> Any:
    plt = _configure_matplotlib()
    phase = str(state["phase"])
    phase_color = PALETTE["orange"] if "local" in phase.lower() else PALETTE["blue"] if "gossip" in phase.lower() else PALETTE["ink"]
    if "rotation" in phase.lower():
        phase_color = PALETTE["blue"]
    current_density = density_from_peaks(state["peaks"], dataset.grid_x, dataset.grid_y)
    reference_density = density_from_peaks(simulation.reference_peaks, dataset.grid_x, dataset.grid_y)
    local_average = np.mean(np.stack(dataset.local_densities, axis=0), axis=0)
    local_average = local_average / max(float(local_average.max()), 1e-12)
    fig = plt.figure(figsize=(15.8, 8.1), dpi=int(dpi), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[3.35, 1.08], width_ratios=[1.0, 1.15, 1.15], wspace=0.05, hspace=0.24)
    local_title = "Local data: five single peaks" if dataset.scene == "single-peak" and len(dataset.local_densities) == 5 else "Local mountain average"
    panels = [
        (local_title, local_average, PALETTE["ink"]),
        ("Network consensus density", current_density, PALETTE["blue"]),
        ("Centralized W2 reference", reference_density, PALETTE["blue"]),
    ]
    for idx, (title, density, color) in enumerate(panels, start=1):
        ax = fig.add_subplot(grid[0, idx - 1], projection="3d")
        _style_surface_axis(ax, title=title, title_color=color, azim=float(state["azim"]), fontsize=14)
        _draw_surface(ax, dataset.grid_x, dataset.grid_y, density)
    ax_curve = fig.add_subplot(grid[1, :])
    _draw_curve(ax_curve, metrics, upto_round=int(state["completed"]))
    init_title = "Initialization: one shared Gaussian mountain" if dataset.scene == "single-peak" else "Initialization: analytic Gaussian-mixture density"
    title = init_title if int(state["round"]) == 0 else f"Round {state['round']}/{len(simulation.rounds)}: {phase}"
    if "rotation" in phase.lower():
        title = "Final synchronized rotation"
    fig.suptitle(title, fontsize=22, fontweight="bold", color=phase_color, y=0.985)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.070, top=0.90, wspace=0.05, hspace=0.24)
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
) -> Path:
    path = output_dir / "continuous_mountain_barycenter.gif"
    states = _animation_states(simulation, final_orbit_frames=int(final_orbit_frames))
    frames = [
        _render_animation_frame(dataset, simulation, metrics, state, dpi=int(dpi))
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
        "outputs": {
            "animation_gif": _relative_path(animation_gif),
            "local_mountains_png": _relative_path(local_png),
            "final_png": _relative_path(final_png),
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate an analytic continuous 3D mountain-density barycenter demo.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "continuous_mountain_barycenter")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-nodes", type=int, default=DEFAULT_NUM_NODES)
    parser.add_argument("--scene", choices=["single-peak", "multi-peak"], default=DEFAULT_SCENE)
    parser.add_argument("--num-components", type=int, default=None, help="Defaults to 1 for single-peak and 4 for multi-peak.")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--gossip-steps", type=int, default=DEFAULT_GOSSIP_STEPS)
    parser.add_argument("--topology", default=DEFAULT_TOPOLOGY)
    parser.add_argument("--eta", type=float, default=DEFAULT_ETA)
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE)
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--final-orbit-frames", type=int, default=DEFAULT_FINAL_ORBIT_FRAMES)
    parser.add_argument("--skip-animation", action="store_true")
    parser.add_argument("--num-support", type=int, default=0, help="Compatibility option; unused by this continuous analytic renderer.")
    parser.add_argument("--local-measure-size", type=int, default=0, help="Compatibility option; unused by this continuous analytic renderer.")
    parser.add_argument("--centralized-rounds", type=int, default=0, help="Compatibility option; the analytic reference is computed directly.")
    parser.add_argument("--solver", choices=["sinkhorn", "emd"], default="sinkhorn", help="Compatibility option; unused by this continuous analytic renderer.")
    parser.add_argument("--sinkhorn-reg", type=float, default=0.0, help="Compatibility option; unused by this continuous analytic renderer.")
    parser.add_argument("--bandwidth", type=float, default=0.0, help="Compatibility option; no Gaussian splatting is used.")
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
        rounds=args.rounds,
        gossip_steps=args.gossip_steps,
        seed=args.seed,
        topology=args.topology,
        eta=args.eta,
    )
    config: dict[str, Any] = {
        "seed": int(args.seed),
        "num_nodes": int(args.num_nodes),
        "scene": str(args.scene),
        "num_components": effective_num_components,
        "rounds": int(args.rounds),
        "gossip_steps": int(args.gossip_steps),
        "topology": str(args.topology),
        "eta": float(args.eta),
        "grid_size": int(args.grid_size),
        "dpi": int(args.dpi),
        "fps": int(args.fps),
        "final_orbit_frames": int(args.final_orbit_frames),
        "skip_animation": bool(args.skip_animation),
        "unused_compatibility_options": {
            "num_support": int(args.num_support),
            "local_measure_size": int(args.local_measure_size),
            "centralized_rounds": int(args.centralized_rounds),
            "solver": str(args.solver),
            "sinkhorn_reg": float(args.sinkhorn_reg),
            "bandwidth": float(args.bandwidth),
        },
    }
    metrics = _metrics(simulation, config=config)
    local_png = save_local_mountains_png(dataset, args.output_dir, dpi=args.dpi)
    final_png = save_final_png(dataset, simulation, metrics, args.output_dir, dpi=args.dpi)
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
        )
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
