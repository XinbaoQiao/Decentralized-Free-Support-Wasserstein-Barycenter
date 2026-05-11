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
DEFAULT_NUM_NODES = 6
DEFAULT_NUM_SUPPORT = 384
DEFAULT_LOCAL_MEASURE_SIZE = 768
DEFAULT_ROUNDS = 24
DEFAULT_GOSSIP_STEPS = 4
DEFAULT_TOPOLOGY = "ring-plus-shortcuts"
DEFAULT_SOLVER = "sinkhorn"
DEFAULT_SINKHORN_REG = 0.06
DEFAULT_ETA = 0.10


@dataclass(frozen=True)
class VehicleWorldDataset:
    measures: list[DiscreteMeasure]
    base_support: np.ndarray
    view_labels: list[str]
    description: str


@dataclass(frozen=True)
class CentralizedVehicleReference:
    support: np.ndarray
    history: list[np.ndarray]
    objective_history: list[float]


def _uniform_weights(size: int) -> np.ndarray:
    if int(size) <= 0:
        raise ValueError("size must be positive")
    return np.full((int(size),), 1.0 / float(size), dtype=np.float64)


def _sample_cuboid_surface(
    rng: np.random.Generator,
    count: int,
    *,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> np.ndarray:
    n = int(count)
    if n <= 0:
        return np.empty((0, 3), dtype=np.float64)
    c = np.asarray(center, dtype=np.float64)
    half = 0.5 * np.asarray(size, dtype=np.float64)
    points = rng.uniform(-half, half, size=(n, 3))
    areas = np.asarray(
        [
            half[1] * half[2],
            half[1] * half[2],
            half[0] * half[2],
            half[0] * half[2],
            half[0] * half[1],
            half[0] * half[1],
        ],
        dtype=np.float64,
    )
    face_ids = rng.choice(6, size=n, p=areas / float(areas.sum()))
    points[face_ids == 0, 0] = -half[0]
    points[face_ids == 1, 0] = half[0]
    points[face_ids == 2, 1] = -half[1]
    points[face_ids == 3, 1] = half[1]
    points[face_ids == 4, 2] = -half[2]
    points[face_ids == 5, 2] = half[2]
    return points + c


def _sample_wheel_surface(
    rng: np.random.Generator,
    count: int,
    *,
    center: tuple[float, float, float],
    radius: float,
    thickness: float,
) -> np.ndarray:
    n = int(count)
    if n <= 0:
        return np.empty((0, 3), dtype=np.float64)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    radial_jitter = rng.normal(0.0, 0.015, size=n)
    side_jitter = rng.uniform(-0.5 * float(thickness), 0.5 * float(thickness), size=n)
    c = np.asarray(center, dtype=np.float64)
    points = np.column_stack(
        [
            c[0] + (float(radius) + radial_jitter) * np.cos(theta),
            c[1] + side_jitter,
            c[2] + (float(radius) + radial_jitter) * np.sin(theta),
        ]
    )
    return points.astype(np.float64, copy=False)


def sample_vehicle_point_cloud(num_points: int, *, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Sample a compact synthetic vehicle point cloud in R^3."""

    n = int(num_points)
    if n <= 0:
        raise ValueError("num_points must be positive")
    rng = np.random.default_rng(int(seed))
    body_count = int(round(0.52 * n))
    cabin_count = int(round(0.24 * n))
    wheel_count = max(4, n - body_count - cabin_count)
    per_wheel = [wheel_count // 4] * 4
    for idx in range(wheel_count % 4):
        per_wheel[idx] += 1

    body = _sample_cuboid_surface(rng, body_count, center=(0.0, 0.0, 0.42), size=(2.35, 0.88, 0.45))
    cabin = _sample_cuboid_surface(rng, cabin_count, center=(-0.12, 0.0, 0.82), size=(1.05, 0.72, 0.50))
    wheel_centers = [
        (-0.72, -0.50, 0.25),
        (-0.72, 0.50, 0.25),
        (0.78, -0.50, 0.25),
        (0.78, 0.50, 0.25),
    ]
    wheels = [
        _sample_wheel_surface(rng, count, center=center, radius=0.22, thickness=0.13)
        for count, center in zip(per_wheel, wheel_centers, strict=True)
    ]
    points = np.concatenate([body, cabin, *wheels], axis=0)
    if points.shape[0] > n:
        points = points[:n]
    elif points.shape[0] < n:
        extra = body[rng.integers(0, body.shape[0], size=n - points.shape[0])]
        points = np.concatenate([points, extra], axis=0)
    return points.astype(np.float64, copy=False)


def _rotate_z(points: np.ndarray, angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    matrix = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return np.asarray(points, dtype=np.float64) @ matrix.T


def _partial_vehicle_observation(
    base_support: np.ndarray,
    *,
    node_idx: int,
    num_nodes: int,
    local_measure_size: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed) + 1009 * int(node_idx))
    angle = 2.0 * np.pi * float(node_idx) / max(float(num_nodes), 1.0)
    view_direction = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float64)
    scores = np.asarray(base_support[:, :2] @ view_direction, dtype=np.float64)
    threshold = float(np.quantile(scores, 0.42))
    visible = base_support[scores >= threshold]
    if visible.shape[0] == 0:
        visible = base_support

    sample_ids = rng.integers(0, visible.shape[0], size=int(local_measure_size))
    points = np.asarray(visible[sample_ids], dtype=np.float64, copy=True)

    local_yaw = rng.normal(loc=0.0, scale=0.045)
    scale = 1.0 + rng.normal(loc=0.0, scale=0.025)
    translation = rng.normal(loc=0.0, scale=(0.025, 0.025, 0.015), size=3)
    points = scale * _rotate_z(points, float(local_yaw)) + translation
    noise = rng.normal(loc=0.0, scale=(0.028, 0.028, 0.018), size=points.shape)
    points = points + noise
    return points.astype(np.float64, copy=False)


def make_vehicle_world_dataset(
    *,
    num_nodes: int = DEFAULT_NUM_NODES,
    local_measure_size: int = DEFAULT_LOCAL_MEASURE_SIZE,
    seed: int = DEFAULT_SEED,
) -> VehicleWorldDataset:
    """Create partial vehicle observations for decentralized world-model visualization."""

    if int(num_nodes) <= 0:
        raise ValueError("num_nodes must be positive")
    if int(local_measure_size) <= 0:
        raise ValueError("local_measure_size must be positive")
    base_size = max(4096, 8 * int(local_measure_size))
    base = sample_vehicle_point_cloud(base_size, seed=int(seed))
    measures: list[DiscreteMeasure] = []
    view_labels: list[str] = []
    for node_idx in range(int(num_nodes)):
        support = _partial_vehicle_observation(
            base,
            node_idx=node_idx,
            num_nodes=int(num_nodes),
            local_measure_size=int(local_measure_size),
            seed=int(seed),
        )
        measures.append(DiscreteMeasure(support=support, weights=_uniform_weights(support.shape[0])))
        view_labels.append(f"agent {node_idx + 1}")
    return VehicleWorldDataset(
        measures=measures,
        base_support=base,
        view_labels=view_labels,
        description="Partial vehicle observations from decentralized driving-world agents.",
    )


def make_initial_vehicle_support(*, seed: int, num_support: int) -> np.ndarray:
    """Create the shared ordered 3D support initialization."""

    if int(num_support) <= 0:
        raise ValueError("num_support must be positive")
    rng = np.random.default_rng(int(seed))
    support = rng.normal(loc=(0.0, 0.0, 0.50), scale=(0.70, 0.34, 0.22), size=(int(num_support), 3))
    support[:, 0] = np.clip(support[:, 0], -1.15, 1.15)
    support[:, 1] = np.clip(support[:, 1], -0.55, 0.55)
    support[:, 2] = np.clip(support[:, 2], 0.03, 1.15)
    return support.astype(np.float64, copy=False)


def run_vehicle_world_simulation(
    dataset: VehicleWorldDataset,
    *,
    num_support: int = DEFAULT_NUM_SUPPORT,
    rounds: int = DEFAULT_ROUNDS,
    gossip_steps: int = DEFAULT_GOSSIP_STEPS,
    seed: int = DEFAULT_SEED,
    topology: str = DEFAULT_TOPOLOGY,
    solver: str = DEFAULT_SOLVER,
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
    eta: float = DEFAULT_ETA,
) -> tuple[CachedSimulation, np.ndarray]:
    """Run decentralized Interpolate-then-Gossip on true 3D vehicle measures."""

    initial_support = make_initial_vehicle_support(seed=int(seed), num_support=int(num_support))
    adjacency = build_demo_adjacency(len(dataset.measures), topology, seed=int(seed))
    cache = run_cached_interpolate_then_gossip(
        measures=dataset.measures,
        adjacency=adjacency,
        num_support=int(num_support),
        seed=int(seed),
        rounds=int(rounds),
        gossip_steps=int(gossip_steps),
        eta=float(eta),
        solver=str(solver),
        sinkhorn_reg=float(sinkhorn_reg),
        initial_support=initial_support,
        topology=str(topology),
    )
    return cache, cache.estimated_consensus_objectives


def compute_centralized_vehicle_reference(
    measures: list[DiscreteMeasure],
    *,
    initial_support: np.ndarray,
    weights: np.ndarray,
    rounds: int = 16,
    objective_solver: str = "emd",
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> CentralizedVehicleReference:
    """Compute a centralized free-support WB reference using POT."""

    if not measures:
        raise ValueError("measures must be non-empty")
    support = np.asarray(initial_support, dtype=np.float64).copy()
    if support.ndim != 2 or support.shape[1] != 3:
        raise ValueError(f"initial_support must have shape [m, 3], got {support.shape}")
    support_weights = np.asarray(weights, dtype=np.float64)
    support_weights = support_weights / max(float(support_weights.sum()), 1e-12)
    locations = [np.asarray(measure.support, dtype=np.float64) for measure in measures]
    measure_weights = [
        np.asarray(measure.weights, dtype=np.float64) / max(float(np.sum(measure.weights)), 1e-12)
        for measure in measures
    ]
    barycenter_weights = np.full(len(measures), 1.0 / float(len(measures)), dtype=np.float64)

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
                weights=barycenter_weights,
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
    return CentralizedVehicleReference(
        support=support,
        history=history,
        objective_history=objective_history,
    )


def _centered_support_rmse(left: np.ndarray, right: np.ndarray) -> float:
    left_values = np.asarray(left, dtype=np.float64)
    right_values = np.asarray(right, dtype=np.float64)
    if left_values.shape != right_values.shape:
        raise ValueError(f"support shapes must match, got {left_values.shape} and {right_values.shape}")
    left_centered = left_values - left_values.mean(axis=0, keepdims=True)
    right_centered = right_values - right_values.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum(np.square(left_centered - right_centered), axis=1))))


def compute_vehicle_world_metrics(
    cache: CachedSimulation,
    measures: list[DiscreteMeasure],
    reference: CentralizedVehicleReference,
    *,
    solver: str = "emd",
    sinkhorn_reg: float = DEFAULT_SINKHORN_REG,
) -> dict[str, Any]:
    """Compute support-space evidence for the vehicle world demo."""

    if not cache.rounds:
        raise ValueError("cache must contain at least one round")
    final_consensus = cache.rounds[-1].consensus_support
    decentralized_objectives = [
        estimated_consensus_barycenter_objective(
            item.consensus_support,
            cache.weights,
            measures,
            solver=str(solver),
            sinkhorn_reg=float(sinkhorn_reg),
        )
        for item in cache.rounds
    ]
    final_decentralized = float(decentralized_objectives[-1])
    centralized_reference = estimated_consensus_barycenter_objective(
        reference.support,
        cache.weights,
        measures,
        solver=str(solver),
        sinkhorn_reg=float(sinkhorn_reg),
    )
    normalized_gap = max(
        (final_decentralized - float(centralized_reference)) / max(abs(float(centralized_reference)), 1e-12),
        0.0,
    )
    return {
        "algorithm": "trajectory-consistent interpolate-then-gossip",
        "concept": "vehicle_world_barycenter",
        "dimension": 3,
        "final_decentralized_objective": final_decentralized,
        "centralized_reference_objective": float(centralized_reference),
        "normalized_objective_gap": float(normalized_gap),
        "final_consensus_reference_distance": _centered_support_rmse(final_consensus, reference.support),
        "decentralized_objective_history": [float(value) for value in decentralized_objectives],
        "centralized_reference_objective_history": [float(value) for value in reference.objective_history],
        "post_gossip_support_space_consensus_residuals": cache.post_gossip_residuals.tolist(),
    }


def _relative_path(path: Path) -> str:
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
            "axes.linewidth": 1.0,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )
    return plt


def _set_3d_limits(ax: Any) -> None:
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-0.95, 0.95)
    ax.set_zlim(-0.05, 1.35)
    ax.set_box_aspect((2.9, 1.9, 1.4))


def _style_3d_axis(ax: Any, *, title: str, title_color: str = "#111827", azim: float = -55.0) -> None:
    ax.set_title(title, loc="left", pad=8, fontsize=14, fontweight="bold", color=title_color)
    _set_3d_limits(ax)
    ax.view_init(elev=22.0, azim=float(azim))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    ax.grid(False)
    ax.xaxis.pane.set_alpha(0.0)
    ax.yaxis.pane.set_alpha(0.0)
    ax.zaxis.pane.set_alpha(0.0)


def _scatter_vehicle(
    ax: Any,
    support: np.ndarray,
    *,
    color: str,
    alpha: float = 0.92,
    size: float = 8.0,
    shadow: bool = True,
    label: str | None = None,
) -> None:
    points = np.asarray(support, dtype=np.float64)
    if shadow:
        ax.scatter(
            points[:, 0],
            points[:, 1],
            np.full(points.shape[0], -0.045),
            s=max(float(size) * 1.15, 1.0),
            c="#0f172a",
            alpha=0.055,
            linewidths=0.0,
            depthshade=False,
        )
    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        s=float(size),
        c=color,
        alpha=float(alpha),
        linewidths=0.0,
        depthshade=True,
        label=label,
    )


def _graph_layout(num_nodes: int) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, int(num_nodes), endpoint=False)
    return np.column_stack([0.5 + 0.36 * np.cos(angles), 0.5 + 0.36 * np.sin(angles)])


def _draw_network_panel(ax: Any, adjacency: np.ndarray, *, phase: str) -> None:
    positions = _graph_layout(adjacency.shape[0])
    is_gossip = "gossip" in phase.lower()
    edge_color = "#2563eb" if is_gossip else "#cbd5e1"
    ax.set_title("A  Decentralized agents", loc="left", pad=8, fontsize=14, fontweight="bold", color="#111827")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    for i in range(adjacency.shape[0]):
        for j in range(i + 1, adjacency.shape[1]):
            if adjacency[i, j] > 0.0:
                ax.plot(
                    [positions[i, 0], positions[j, 0]],
                    [positions[i, 1], positions[j, 1]],
                    color=edge_color,
                    linewidth=2.6,
                    alpha=0.78,
                    zorder=1,
                )
    node_color = "#f59e0b" if "local" in phase.lower() else "#111827"
    ax.scatter(positions[:, 0], positions[:, 1], s=260, color="white", edgecolors=node_color, linewidths=2.2, zorder=3)
    ax.scatter(positions[:, 0], positions[:, 1], s=74, color=node_color, zorder=4)
    ax.text(
        0.5,
        0.035,
        "same ordered 3D support identities",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#475569",
        transform=ax.transAxes,
    )


def _normalized_gap(values: np.ndarray, reference_value: float) -> np.ndarray:
    series = np.asarray(values, dtype=np.float64)
    reference = float(reference_value)
    return np.maximum((series - reference) / max(abs(reference), 1e-12), 1e-8)


def _draw_metric_curve(ax: Any, metrics: dict[str, Any], *, upto_round: int | None = None) -> None:
    objective_history = np.asarray(metrics["decentralized_objective_history"], dtype=np.float64)
    reference = float(metrics["centralized_reference_objective"])
    gap = _normalized_gap(objective_history, reference)
    rounds = np.arange(1, len(gap) + 1)
    visible = len(gap) if upto_round is None else max(1, min(int(upto_round), len(gap)))
    ax.semilogy(rounds, gap, color="#cbd5e1", linewidth=2.2)
    ax.semilogy(rounds[:visible], gap[:visible], color="#2563eb", linewidth=3.0)
    ax.scatter([rounds[visible - 1]], [gap[visible - 1]], color="#2563eb", s=36, zorder=3)
    ax.set_title("D  Normalized WB objective gap", loc="left", fontsize=13, fontweight="bold", color="#111827")
    ax.set_xlabel("Round", fontsize=10, color="#475569")
    ax.set_ylabel("Gap", fontsize=10, color="#475569")
    ax.grid(True, color="#e5e7eb", linewidth=0.9)
    ax.tick_params(labelsize=9, colors="#475569")
    ax.set_xlim(1, max(1, len(gap)))


def save_local_observations_png(dataset: VehicleWorldDataset, output_dir: Path, *, dpi: int) -> Path:
    plt = _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "local_vehicle_observations.png"
    cols = min(3, len(dataset.measures))
    rows = int(np.ceil(len(dataset.measures) / float(cols)))
    fig = plt.figure(figsize=(3.0 * cols, 2.75 * rows), dpi=int(dpi), facecolor="white")
    for idx, measure in enumerate(dataset.measures):
        ax = fig.add_subplot(rows, cols, idx + 1, projection="3d")
        _style_3d_axis(ax, title=f"Agent {idx + 1}", azim=-55.0 + 360.0 * idx / max(len(dataset.measures), 1))
        _scatter_vehicle(ax, measure.support, color="#111827", alpha=0.82, size=5.0)
    fig.suptitle("Local Partial Vehicle Observations", fontsize=16, fontweight="bold", color="#111827", y=0.98)
    fig.tight_layout()
    fig.savefig(path, dpi=int(dpi), facecolor="white")
    plt.close(fig)
    return path


def save_final_png(
    cache: CachedSimulation,
    dataset: VehicleWorldDataset,
    reference: CentralizedVehicleReference,
    metrics: dict[str, Any],
    output_dir: Path,
    *,
    dpi: int,
    show_reference_overlay: bool = True,
) -> Path:
    plt = _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "vehicle_world_final.png"
    final_consensus = cache.rounds[-1].consensus_support
    fig = plt.figure(figsize=(15.4, 7.2), dpi=int(dpi), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[3.2, 1.0], width_ratios=[1.0, 1.32, 1.05], wspace=0.22, hspace=0.25)
    ax_graph = fig.add_subplot(grid[0, 0])
    _draw_network_panel(ax_graph, cache.adjacency, phase="Final consensus")

    ax_consensus = fig.add_subplot(grid[0, 1], projection="3d")
    _style_3d_axis(ax_consensus, title="B  Network consensus vehicle estimate", title_color="#2563eb", azim=-58.0)
    _scatter_vehicle(ax_consensus, final_consensus, color="#2563eb", alpha=0.90, size=7.0)

    ax_overlay = fig.add_subplot(grid[0, 2], projection="3d")
    _style_3d_axis(ax_overlay, title="C  Consensus vs centralized WB ref", azim=-58.0)
    _scatter_vehicle(ax_overlay, final_consensus, color="#2563eb", alpha=0.58, size=7.0, label="consensus")
    if show_reference_overlay:
        _scatter_vehicle(ax_overlay, reference.support, color="#f59e0b", alpha=0.46, size=6.5, shadow=False, label="centralized ref")
    ax_overlay.legend(loc="upper left", frameon=False, fontsize=9)

    ax_curve = fig.add_subplot(grid[1, :])
    _draw_metric_curve(ax_curve, metrics)
    fig.suptitle("Vehicle World-Model Wasserstein Barycenter", fontsize=20, fontweight="bold", color="#111827", y=0.985)
    fig.text(
        0.99,
        0.02,
        f"final gap {metrics['normalized_objective_gap']:.2e} | consensus-reference distance {metrics['final_consensus_reference_distance']:.3f}",
        ha="right",
        va="bottom",
        fontsize=10,
        color="#475569",
    )
    fig.savefig(path, dpi=int(dpi), facecolor="white")
    plt.close(fig)
    return path


def _canvas_to_image(fig: Any) -> Any:
    from PIL import Image

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba).convert("RGB")


def _write_gif(path: Path, frames: list[Any], durations: list[int]) -> None:
    if not frames:
        return
    if len(frames) != len(durations):
        raise ValueError("durations must match frame count")
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=[int(value) for value in durations],
        loop=0,
        optimize=False,
    )


def _animation_states(cache: CachedSimulation, reference: CentralizedVehicleReference) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = [
        {
            "phase": "Initialization",
            "round": 0,
            "completed_round": 0,
            "supports": cache.initial_supports,
            "consensus": cache.initial_supports.mean(axis=0),
            "overlay": False,
            "duration": 1400,
        }
    ]
    for idx, item in enumerate(cache.rounds, start=1):
        states.append(
            {
                "phase": "Local interpolation",
                "round": idx,
                "completed_round": max(1, idx),
                "supports": item.after_local,
                "consensus": item.after_local.mean(axis=0),
                "overlay": False,
                "duration": 950,
            }
        )
        states.append(
            {
                "phase": "Neighbor gossip",
                "round": idx,
                "completed_round": idx,
                "supports": item.after_gossip,
                "consensus": item.consensus_support,
                "overlay": False,
                "duration": 1050,
            }
        )
    states.append(
        {
            "phase": "Centralized reference overlay",
            "round": len(cache.rounds),
            "completed_round": len(cache.rounds),
            "supports": cache.rounds[-1].after_gossip,
            "consensus": cache.rounds[-1].consensus_support,
            "overlay": True,
            "reference": reference.support,
            "duration": 2400,
        }
    )
    return states


def _render_animation_frame(
    cache: CachedSimulation,
    state: dict[str, Any],
    metrics: dict[str, Any],
    *,
    reference: CentralizedVehicleReference,
    dpi: int,
    frame_idx: int,
    camera_orbit: bool,
    show_reference_overlay: bool,
) -> Any:
    plt = _configure_matplotlib()
    phase = str(state["phase"])
    phase_color = "#f59e0b" if "local" in phase.lower() else "#2563eb" if "gossip" in phase.lower() else "#111827"
    if "reference" in phase.lower():
        phase_color = "#7c2d12"
    azim = -58.0 + (2.2 * float(frame_idx) if camera_orbit else 0.0)
    fig = plt.figure(figsize=(15.4, 7.2), dpi=int(dpi), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[3.2, 1.0], width_ratios=[1.0, 1.32, 1.05], wspace=0.22, hspace=0.25)

    ax_graph = fig.add_subplot(grid[0, 0])
    _draw_network_panel(ax_graph, cache.adjacency, phase=phase)

    ax_consensus = fig.add_subplot(grid[0, 1], projection="3d")
    _style_3d_axis(ax_consensus, title="B  Network consensus vehicle estimate", title_color="#2563eb", azim=azim)
    central_color = "#f59e0b" if "local" in phase.lower() else "#2563eb"
    _scatter_vehicle(ax_consensus, state["consensus"], color=central_color, alpha=0.90, size=7.0)

    ax_overlay = fig.add_subplot(grid[0, 2], projection="3d")
    _style_3d_axis(ax_overlay, title="C  Consensus vs centralized WB ref", azim=azim)
    _scatter_vehicle(ax_overlay, state["consensus"], color="#2563eb", alpha=0.58, size=7.0, label="consensus")
    if bool(state.get("overlay", False)) and show_reference_overlay:
        _scatter_vehicle(ax_overlay, reference.support, color="#f59e0b", alpha=0.46, size=6.5, shadow=False, label="centralized ref")
    ax_overlay.legend(loc="upper left", frameon=False, fontsize=9)

    ax_curve = fig.add_subplot(grid[1, :])
    _draw_metric_curve(ax_curve, metrics, upto_round=int(state["completed_round"]))

    if int(state["round"]) == 0:
        title = "Initialization: shared ordered 3D support"
    else:
        title = f"Round {state['round']}/{len(cache.rounds)}: {phase}"
    fig.suptitle(title, fontsize=20, fontweight="bold", color=phase_color, y=0.985)
    fig.text(
        0.99,
        0.02,
        f"final gap {metrics['normalized_objective_gap']:.2e} | consensus-reference distance {metrics['final_consensus_reference_distance']:.3f}",
        ha="right",
        va="bottom",
        fontsize=10,
        color="#475569",
    )
    image = _canvas_to_image(fig)
    plt.close(fig)
    return image


def save_animation_gif(
    cache: CachedSimulation,
    reference: CentralizedVehicleReference,
    metrics: dict[str, Any],
    output_dir: Path,
    *,
    dpi: int,
    fps: int,
    camera_orbit: bool,
    show_reference_overlay: bool,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "vehicle_world_barycenter.gif"
    states = _animation_states(cache, reference)
    base_duration = max(1, int(round(1000.0 / max(1, int(fps)))))
    frames = [
        _render_animation_frame(
            cache,
            state,
            metrics,
            reference=reference,
            dpi=int(dpi),
            frame_idx=idx,
            camera_orbit=bool(camera_orbit),
            show_reference_overlay=bool(show_reference_overlay),
        )
        for idx, state in enumerate(states)
    ]
    durations = [max(base_duration, int(state["duration"])) for state in states]
    _write_gif(path, frames, durations)
    return path


def write_metrics_json(
    output_dir: Path,
    *,
    config: dict[str, Any],
    metrics: dict[str, Any],
    final_png: Path,
    local_observations_png: Path,
    animation_gif: Path | None,
    dataset: VehicleWorldDataset,
) -> Path:
    path = output_dir / "metrics.json"
    payload = {
        **metrics,
        "config": config,
        "num_nodes": int(config["num_nodes"]),
        "num_support": int(config["num_support"]),
        "local_measure_size": int(config["local_measure_size"]),
        "local_data_description": dataset.description,
        "centralized_reference": "POT ot.lp.free_support_barycenter",
        "outputs": {
            "final_png": _relative_path(final_png),
            "local_observations_png": _relative_path(local_observations_png),
            "animation_gif": _relative_path(animation_gif) if animation_gif is not None else None,
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a 3D vehicle world-model barycenter demo.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "vehicle_world_barycenter")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-nodes", type=int, default=DEFAULT_NUM_NODES)
    parser.add_argument("--num-support", type=int, default=DEFAULT_NUM_SUPPORT)
    parser.add_argument("--local-measure-size", type=int, default=DEFAULT_LOCAL_MEASURE_SIZE)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--gossip-steps", type=int, default=DEFAULT_GOSSIP_STEPS)
    parser.add_argument("--centralized-rounds", type=int, default=16)
    parser.add_argument("--eta", type=float, default=DEFAULT_ETA)
    parser.add_argument("--topology", default=DEFAULT_TOPOLOGY)
    parser.add_argument("--solver", choices=["sinkhorn", "emd"], default=DEFAULT_SOLVER)
    parser.add_argument("--sinkhorn-reg", type=float, default=DEFAULT_SINKHORN_REG)
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--camera-orbit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show-reference-overlay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-animation", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = make_vehicle_world_dataset(
        num_nodes=args.num_nodes,
        local_measure_size=args.local_measure_size,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache, _ = run_vehicle_world_simulation(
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
    reference = compute_centralized_vehicle_reference(
        dataset.measures,
        initial_support=cache.initial_supports[0],
        weights=cache.weights,
        rounds=args.centralized_rounds,
        objective_solver="emd",
        sinkhorn_reg=args.sinkhorn_reg,
    )
    metrics = compute_vehicle_world_metrics(
        cache,
        dataset.measures,
        reference,
        solver="emd",
        sinkhorn_reg=args.sinkhorn_reg,
    )
    local_observations_png = save_local_observations_png(dataset, args.output_dir, dpi=args.dpi)
    final_png = save_final_png(
        cache,
        dataset,
        reference,
        metrics,
        args.output_dir,
        dpi=args.dpi,
        show_reference_overlay=bool(args.show_reference_overlay),
    )
    animation_gif: Path | None = None
    stale_gif = args.output_dir / "vehicle_world_barycenter.gif"
    if args.skip_animation and stale_gif.exists():
        stale_gif.unlink()
    if not args.skip_animation:
        animation_gif = save_animation_gif(
            cache,
            reference,
            metrics,
            args.output_dir,
            dpi=args.dpi,
            fps=args.fps,
            camera_orbit=bool(args.camera_orbit),
            show_reference_overlay=bool(args.show_reference_overlay),
        )
    config: dict[str, Any] = {
        "seed": int(args.seed),
        "num_nodes": int(args.num_nodes),
        "num_support": int(args.num_support),
        "local_measure_size": int(args.local_measure_size),
        "rounds": int(args.rounds),
        "gossip_steps": int(args.gossip_steps),
        "centralized_rounds": int(args.centralized_rounds),
        "eta": float(args.eta),
        "topology": str(args.topology),
        "solver": str(args.solver),
        "sinkhorn_reg": float(args.sinkhorn_reg),
        "dpi": int(args.dpi),
        "fps": int(args.fps),
        "camera_orbit": bool(args.camera_orbit),
        "show_reference_overlay": bool(args.show_reference_overlay),
        "skip_animation": bool(args.skip_animation),
    }
    metrics_path = write_metrics_json(
        args.output_dir,
        config=config,
        metrics=metrics,
        final_png=final_png,
        local_observations_png=local_observations_png,
        animation_gif=animation_gif,
        dataset=dataset,
    )
    print(
        json.dumps(
            {
                "animation_gif": str(animation_gif) if animation_gif is not None else None,
                "final_png": str(final_png),
                "local_observations_png": str(local_observations_png),
                "metrics": str(metrics_path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
