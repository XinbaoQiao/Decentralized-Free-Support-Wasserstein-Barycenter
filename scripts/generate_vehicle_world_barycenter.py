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
DEFAULT_TOPOLOGY = "exponential"
DEFAULT_SOLVER = "sinkhorn"
DEFAULT_SINKHORN_REG = 0.06
DEFAULT_ETA = 0.10
DEFAULT_FINAL_ORBIT_FRAMES = 28

PALETTE = {
    "ink": "#111827",
    "muted": "#475569",
    "light": "#e5e7eb",
    "panel": "#f8fafc",
    "edge_idle": "#cbd5e1",
    "blue": "#2563eb",
    "orange": "#f59e0b",
    "rust": "#7c2d12",
    "shadow": "#0f172a",
}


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
            "axes.titleweight": "bold",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )
    return plt


def _hex_to_rgb(color: str) -> np.ndarray:
    from matplotlib.colors import to_rgb

    return np.asarray(to_rgb(color), dtype=np.float64)


def _rgb_to_hex(rgb: np.ndarray) -> str:
    values = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return "#{:02x}{:02x}{:02x}".format(*(int(round(255.0 * value)) for value in values))


def _shade_color(color: str, intensity: float) -> str:
    base = _hex_to_rgb(color)
    light = np.ones(3, dtype=np.float64)
    dark = _hex_to_rgb("#020617")
    value = float(np.clip(intensity, 0.0, 1.0))
    if value >= 0.62:
        mix = (value - 0.62) / 0.38
        return _rgb_to_hex((1.0 - mix) * base + mix * light)
    mix = value / 0.62
    return _rgb_to_hex((1.0 - mix) * dark + mix * base)


def _camera_basis(*, azim: float, elev: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    az = np.deg2rad(float(azim))
    el = np.deg2rad(float(elev))
    forward = np.asarray([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)
    right = np.asarray([-np.sin(az), np.cos(az), 0.0], dtype=np.float64)
    right = right / max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(right, forward)
    up = up / max(float(np.linalg.norm(up)), 1e-12)
    return right, up, forward


def _project_vehicle_points(points: np.ndarray, *, azim: float, elev: float) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(points, dtype=np.float64)
    center = np.asarray([0.0, 0.0, 0.52], dtype=np.float64)
    right, up, forward = _camera_basis(azim=float(azim), elev=float(elev))
    shifted = values - center
    projected = np.column_stack([shifted @ right, shifted @ up])
    depth = shifted @ forward
    return projected, depth


def _vehicle_projection_limits(*, azim: float, elev: float) -> tuple[float, float, float, float]:
    xs = [-1.34, 1.34]
    ys = [-0.76, 0.76]
    zs = [-0.06, 1.24]
    corners = np.asarray([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64)
    projected, _ = _project_vehicle_points(corners, azim=float(azim), elev=float(elev))
    xmin, ymin = projected.min(axis=0)
    xmax, ymax = projected.max(axis=0)
    xpad = 0.055 * max(float(xmax - xmin), 1e-6)
    ypad = 0.080 * max(float(ymax - ymin), 1e-6)
    return float(xmin - xpad), float(xmax + xpad), float(ymin - ypad), float(ymax + ypad)


def _style_projection_axis(
    ax: Any,
    *,
    title: str,
    title_color: str = PALETTE["ink"],
    azim: float = -55.0,
    elev: float = 22.0,
    frame_color: str | None = None,
) -> None:
    xmin, xmax, ymin, ymax = _vehicle_projection_limits(azim=float(azim), elev=float(elev))
    ax.set_title(title, loc="left", pad=10, fontsize=17, fontweight="bold", color=title_color)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    if frame_color is None:
        for spine in ax.spines.values():
            spine.set_visible(False)
        return
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(2.3)
        spine.set_edgecolor(frame_color)


def _draw_lit_vehicle_cloud(
    ax: Any,
    support: np.ndarray,
    *,
    color: str,
    alpha: float = 0.92,
    size: float = 0.020,
    shadow: bool = True,
    azim: float = -55.0,
    elev: float = 22.0,
    max_points: int | None = None,
) -> None:
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Circle, Ellipse

    points = np.asarray(support, dtype=np.float64)
    if points.size == 0:
        return
    if max_points is not None and points.shape[0] > int(max_points):
        ids = np.linspace(0, points.shape[0] - 1, int(max_points), dtype=int)
        points = points[ids]

    projected, depth = _project_vehicle_points(points, azim=float(azim), elev=float(elev))
    order = np.argsort(depth)
    projected = projected[order]
    depth = depth[order]

    depth_norm = (depth - float(depth.min())) / max(float(depth.max() - depth.min()), 1e-9)
    ball_patches = []
    ball_colors = []
    highlight_patches = []
    shadow_patches = []
    radius_base = float(size)
    for (x_value, y_value), value in zip(projected, depth_norm, strict=False):
        radius = radius_base * (0.80 + 0.34 * float(value))
        intensity = 0.50 + 0.38 * float(value)
        ball_patches.append(Circle((float(x_value), float(y_value)), radius))
        ball_colors.append(_shade_color(color, intensity))
        highlight_patches.append(
            Circle((float(x_value) - 0.27 * radius, float(y_value) + 0.28 * radius), 0.34 * radius)
        )
        if shadow:
            shadow_patches.append(
                Ellipse(
                    (float(x_value) + 0.15 * radius, float(y_value) - 0.38 * radius),
                    width=1.50 * radius,
                    height=0.52 * radius,
                    angle=-12.0,
                )
            )

    if shadow_patches:
        shadows = PatchCollection(
            shadow_patches,
            facecolor=PALETTE["shadow"],
            edgecolor="none",
            alpha=0.075,
            zorder=1,
        )
        ax.add_collection(shadows)
    balls = PatchCollection(
        ball_patches,
        facecolors=ball_colors,
        edgecolors="#0f172a",
        linewidths=0.18,
        alpha=float(alpha),
        zorder=3,
    )
    ax.add_collection(balls)
    highlights = PatchCollection(
        highlight_patches,
        facecolor="white",
        edgecolor="none",
        alpha=0.34 * float(alpha),
        zorder=4,
    )
    ax.add_collection(highlights)


def _graph_layout(num_nodes: int) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, int(num_nodes), endpoint=False)
    return np.column_stack([0.5 + 0.36 * np.cos(angles), 0.5 + 0.36 * np.sin(angles)])


def _draw_network_panel(ax: Any, adjacency: np.ndarray, *, phase: str) -> None:
    positions = _graph_layout(adjacency.shape[0])
    is_gossip = "gossip" in phase.lower()
    edge_color = PALETTE["blue"] if is_gossip else PALETTE["edge_idle"]
    ax.set_title("A  Exponential topology", loc="left", pad=10, fontsize=17, fontweight="bold", color=PALETTE["ink"])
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
                    linewidth=3.0 if is_gossip else 2.3,
                    alpha=0.86 if is_gossip else 0.78,
                    zorder=1,
                )
    node_color = PALETTE["orange"] if "local" in phase.lower() else PALETTE["ink"]
    ax.scatter(positions[:, 0], positions[:, 1], s=360, color="white", edgecolors=node_color, linewidths=2.6, zorder=3)
    ax.scatter(positions[:, 0], positions[:, 1], s=98, color=node_color, zorder=4)
    ax.text(
        0.5,
        0.035,
        "ordered 3D support identities",
        ha="center",
        va="bottom",
        fontsize=11,
        color=PALETTE["muted"],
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
    ax.semilogy(rounds, gap, color=PALETTE["edge_idle"], linewidth=2.4)
    ax.semilogy(rounds[:visible], gap[:visible], color=PALETTE["blue"], linewidth=3.4)
    ax.scatter([rounds[visible - 1]], [gap[visible - 1]], color=PALETTE["blue"], s=46, zorder=3)
    ax.set_title("D  Normalized WB objective gap", loc="left", fontsize=15, fontweight="bold", color=PALETTE["ink"])
    ax.set_xlabel("Round", fontsize=12, color=PALETTE["muted"])
    ax.set_ylabel("Gap", fontsize=12, color=PALETTE["muted"])
    ax.grid(True, color=PALETTE["light"], linewidth=1.0)
    ax.tick_params(labelsize=10, colors=PALETTE["muted"])
    ax.set_xlim(1, max(1, len(gap)))
    for spine in ax.spines.values():
        spine.set_color(PALETTE["light"])


def save_local_observations_png(dataset: VehicleWorldDataset, output_dir: Path, *, dpi: int) -> Path:
    plt = _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "local_vehicle_observations.png"
    cols = min(3, len(dataset.measures))
    rows = int(np.ceil(len(dataset.measures) / float(cols)))
    fig = plt.figure(figsize=(3.35 * cols, 3.0 * rows), dpi=int(dpi), facecolor="white")
    for idx, measure in enumerate(dataset.measures):
        ax = fig.add_subplot(rows, cols, idx + 1)
        azim = -55.0 + 360.0 * idx / max(len(dataset.measures), 1)
        _style_projection_axis(ax, title=f"Agent {idx + 1}", azim=azim)
        _draw_lit_vehicle_cloud(
            ax,
            measure.support,
            color=PALETTE["ink"],
            alpha=0.82,
            size=0.024,
            azim=azim,
            max_points=520,
        )
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.035, top=0.93, wspace=0.08, hspace=0.18)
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
    azim = -58.0
    fig = plt.figure(figsize=(16.6, 7.8), dpi=int(dpi), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[3.45, 1.05], width_ratios=[0.92, 1.22, 1.22], wspace=0.12, hspace=0.24)
    ax_graph = fig.add_subplot(grid[0, 0])
    _draw_network_panel(ax_graph, cache.adjacency, phase="Final consensus")

    ax_reference = fig.add_subplot(grid[0, 1])
    _style_projection_axis(
        ax_reference,
        title="B  Centralized WB reference",
        title_color=PALETTE["blue"],
        azim=azim,
    )
    _draw_lit_vehicle_cloud(ax_reference, reference.support, color=PALETTE["blue"], alpha=0.90, size=0.030, azim=azim)

    ax_consensus = fig.add_subplot(grid[0, 2])
    _style_projection_axis(
        ax_consensus,
        title="C  Network consensus estimate",
        title_color=PALETTE["blue"],
        azim=azim,
    )
    _draw_lit_vehicle_cloud(ax_consensus, final_consensus, color=PALETTE["blue"], alpha=0.90, size=0.030, azim=azim)

    ax_curve = fig.add_subplot(grid[1, :])
    _draw_metric_curve(ax_curve, metrics)
    fig.suptitle("Vehicle World-Model Wasserstein Barycenter", fontsize=24, fontweight="bold", color=PALETTE["ink"], y=0.985)
    fig.text(
        0.985,
        0.018,
        f"final gap {metrics['normalized_objective_gap']:.2e} | consensus-reference distance {metrics['final_consensus_reference_distance']:.3f}",
        ha="right",
        va="bottom",
        fontsize=11,
        color=PALETTE["muted"],
    )
    fig.subplots_adjust(left=0.062, right=0.985, bottom=0.085, top=0.90, wspace=0.12, hspace=0.24)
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


def _animation_states(cache: CachedSimulation, reference: CentralizedVehicleReference, *, final_orbit_frames: int) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = [
        {
            "phase": "Initialization",
            "round": 0,
            "completed_round": 0,
            "supports": cache.initial_supports,
            "consensus": cache.initial_supports.mean(axis=0),
            "azim": -58.0,
            "duration": 1800,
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
                "azim": -58.0,
                "duration": 560,
            }
        )
        states.append(
            {
                "phase": "Neighbor gossip",
                "round": idx,
                "completed_round": idx,
                "supports": item.after_gossip,
                "consensus": item.consensus_support,
                "azim": -58.0,
                "duration": 660,
            }
        )
    frames = max(1, int(final_orbit_frames))
    for orbit_idx in range(frames):
        angle = -58.0 + 360.0 * float(orbit_idx) / float(frames)
        states.append(
            {
                "phase": "Final synchronized rotation",
                "round": len(cache.rounds),
                "completed_round": len(cache.rounds),
                "supports": cache.rounds[-1].after_gossip,
                "consensus": cache.rounds[-1].consensus_support,
                "azim": angle,
                "duration": 95 if orbit_idx < frames - 1 else 1500,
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
    phase_color = PALETTE["orange"] if "local" in phase.lower() else PALETTE["blue"] if "gossip" in phase.lower() else PALETTE["ink"]
    if "rotation" in phase.lower():
        phase_color = PALETTE["blue"]
    azim = float(state.get("azim", -58.0))
    if not camera_orbit and "rotation" in phase.lower():
        azim = -58.0
    fig = plt.figure(figsize=(16.6, 7.8), dpi=int(dpi), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[3.45, 1.05], width_ratios=[0.92, 1.22, 1.22], wspace=0.12, hspace=0.24)

    ax_graph = fig.add_subplot(grid[0, 0])
    _draw_network_panel(ax_graph, cache.adjacency, phase=phase)

    ax_reference = fig.add_subplot(grid[0, 1])
    _style_projection_axis(
        ax_reference,
        title="B  Centralized WB reference",
        title_color=PALETTE["blue"],
        azim=azim,
    )
    _draw_lit_vehicle_cloud(ax_reference, reference.support, color=PALETTE["blue"], alpha=0.90, size=0.030, azim=azim)

    frame_color = PALETTE["orange"] if "local" in phase.lower() else None
    ax_consensus = fig.add_subplot(grid[0, 2])
    _style_projection_axis(
        ax_consensus,
        title="C  Network consensus estimate",
        title_color=PALETTE["blue"],
        azim=azim,
        frame_color=frame_color,
    )
    _draw_lit_vehicle_cloud(ax_consensus, state["consensus"], color=PALETTE["blue"], alpha=0.90, size=0.030, azim=azim)

    ax_curve = fig.add_subplot(grid[1, :])
    _draw_metric_curve(ax_curve, metrics, upto_round=int(state["completed_round"]))

    if int(state["round"]) == 0:
        title = "Initialization: shared ordered 3D support"
    elif "rotation" in phase.lower():
        title = "Final synchronized rotation"
    else:
        title = f"Round {state['round']}/{len(cache.rounds)}: {phase}"
    fig.suptitle(title, fontsize=24, fontweight="bold", color=phase_color, y=0.985)
    fig.text(
        0.985,
        0.018,
        f"final gap {metrics['normalized_objective_gap']:.2e} | consensus-reference distance {metrics['final_consensus_reference_distance']:.3f}",
        ha="right",
        va="bottom",
        fontsize=11,
        color=PALETTE["muted"],
    )
    fig.subplots_adjust(left=0.062, right=0.985, bottom=0.085, top=0.90, wspace=0.12, hspace=0.24)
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
    final_orbit_frames: int,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "vehicle_world_barycenter.gif"
    states = _animation_states(
        cache,
        reference,
        final_orbit_frames=int(final_orbit_frames) if bool(camera_orbit) else 1,
    )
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
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--camera-orbit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show-reference-overlay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--final-orbit-frames", type=int, default=DEFAULT_FINAL_ORBIT_FRAMES)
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
            final_orbit_frames=int(args.final_orbit_frames),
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
        "final_orbit_frames": int(args.final_orbit_frames),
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
