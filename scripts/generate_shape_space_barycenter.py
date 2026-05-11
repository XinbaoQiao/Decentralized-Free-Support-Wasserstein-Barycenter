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
DEFAULT_OBJECT = "chair"
DEFAULT_NUM_NODES = 6
DEFAULT_NUM_SUPPORT = 320
DEFAULT_LOCAL_MEASURE_SIZE = 720
DEFAULT_ROUNDS = 24
DEFAULT_GOSSIP_STEPS = 4
DEFAULT_TOPOLOGY = "exponential"
DEFAULT_SOLVER = "sinkhorn"
DEFAULT_SINKHORN_REG = 0.055
DEFAULT_ETA = 0.22
DEFAULT_DPI = 150
DEFAULT_FPS = 8
DEFAULT_FINAL_ORBIT_FRAMES = 24

PALETTE = {
    "ink": "#111827",
    "muted": "#475569",
    "light": "#e5e7eb",
    "edge": "#cbd5e1",
    "blue": "#2563eb",
    "blue_soft": "#93c5fd",
    "orange": "#f59e0b",
    "gray": "#6b7280",
    "shadow": "#0f172a",
}


@dataclass(frozen=True)
class ShapeSpaceDataset:
    measures: list[DiscreteMeasure]
    base_support: np.ndarray
    object_name: str
    view_labels: list[str]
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


def sample_chair_point_cloud(num_points: int, *, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Sample a clear synthetic chair point cloud in R^3."""

    n = int(num_points)
    if n <= 0:
        raise ValueError("num_points must be positive")
    rng = np.random.default_rng(int(seed))
    part_counts = {
        "seat": int(round(0.28 * n)),
        "back": int(round(0.26 * n)),
        "legs": int(round(0.30 * n)),
        "arms": int(round(0.10 * n)),
    }
    used = sum(part_counts.values())
    part_counts["bars"] = max(0, n - used)
    parts = [
        _sample_cuboid_surface(rng, part_counts["seat"], center=(0.0, 0.0, 0.66), size=(1.35, 1.10, 0.16)),
        _sample_cuboid_surface(rng, part_counts["back"], center=(0.0, 0.53, 1.18), size=(1.35, 0.14, 1.06)),
    ]
    leg_centers = [(-0.54, -0.40, 0.34), (0.54, -0.40, 0.34), (-0.54, 0.40, 0.34), (0.54, 0.40, 0.34)]
    per_leg = max(1, part_counts["legs"] // 4)
    leg_counts = [per_leg] * 4
    for idx in range(part_counts["legs"] - per_leg * 4):
        leg_counts[idx] += 1
    parts.extend(
        _sample_cuboid_surface(rng, count, center=center, size=(0.12, 0.12, 0.68))
        for count, center in zip(leg_counts, leg_centers, strict=True)
    )
    arm_counts = [part_counts["arms"] // 2, part_counts["arms"] - part_counts["arms"] // 2]
    parts.extend(
        [
            _sample_cuboid_surface(rng, arm_counts[0], center=(-0.76, 0.02, 0.92), size=(0.11, 1.06, 0.12)),
            _sample_cuboid_surface(rng, arm_counts[1], center=(0.76, 0.02, 0.92), size=(0.11, 1.06, 0.12)),
        ]
    )
    bar_counts = [part_counts["bars"] // 2, part_counts["bars"] - part_counts["bars"] // 2]
    parts.extend(
        [
            _sample_cuboid_surface(rng, bar_counts[0], center=(-0.54, 0.00, 0.42), size=(0.08, 0.86, 0.08)),
            _sample_cuboid_surface(rng, bar_counts[1], center=(0.54, 0.00, 0.42), size=(0.08, 0.86, 0.08)),
        ]
    )
    cloud = np.concatenate([part for part in parts if part.size > 0], axis=0)
    if cloud.shape[0] > n:
        cloud = cloud[:n]
    if cloud.shape[0] < n:
        extra = cloud[rng.integers(0, cloud.shape[0], size=n - cloud.shape[0])]
        cloud = np.concatenate([cloud, extra], axis=0)
    return cloud.astype(np.float64, copy=False)


def _rotate_z(points: np.ndarray, angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    matrix = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return np.asarray(points, dtype=np.float64) @ matrix.T


def _partial_observation(
    base_support: np.ndarray,
    *,
    node_idx: int,
    num_nodes: int,
    local_measure_size: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed) + 1543 * int(node_idx))
    angle = 2.0 * np.pi * float(node_idx) / max(float(num_nodes), 1.0)
    view_direction = np.asarray([np.cos(angle), np.sin(angle)], dtype=np.float64)
    scores = np.asarray(base_support[:, :2] @ view_direction, dtype=np.float64)
    # Keep the object mostly visible. Strong occlusion is visually interesting,
    # but the barycenter of heavily incomplete local measures is an average
    # partial shape rather than a clean semantic reconstruction.
    visible = base_support[scores >= float(np.quantile(scores, 0.12))]
    if visible.shape[0] < 16:
        visible = base_support
    points = np.asarray(visible[rng.integers(0, visible.shape[0], size=int(local_measure_size))], dtype=np.float64, copy=True)
    yaw = rng.normal(0.0, 0.035)
    scale = 1.0 + rng.normal(0.0, 0.020)
    stretch = np.asarray([1.0 + rng.normal(0.0, 0.018), 1.0 + rng.normal(0.0, 0.018), 1.0 + rng.normal(0.0, 0.025)])
    translation = rng.normal(0.0, (0.030, 0.030, 0.018), size=3)
    points = _rotate_z(points * stretch, yaw) * scale + translation
    points += rng.normal(0.0, (0.018, 0.018, 0.014), size=points.shape)
    return points.astype(np.float64, copy=False)


def make_shape_space_dataset(
    *,
    object_name: str = DEFAULT_OBJECT,
    num_nodes: int = DEFAULT_NUM_NODES,
    local_measure_size: int = DEFAULT_LOCAL_MEASURE_SIZE,
    seed: int = DEFAULT_SEED,
) -> ShapeSpaceDataset:
    if str(object_name).lower().strip() != "chair":
        raise ValueError("only object_name='chair' is implemented in this demo")
    if int(num_nodes) <= 0:
        raise ValueError("num_nodes must be positive")
    base = sample_chair_point_cloud(max(4096, 7 * int(local_measure_size)), seed=int(seed))
    measures: list[DiscreteMeasure] = []
    labels: list[str] = []
    for node_idx in range(int(num_nodes)):
        support = _partial_observation(
            base,
            node_idx=node_idx,
            num_nodes=int(num_nodes),
            local_measure_size=int(local_measure_size),
            seed=int(seed),
        )
        measures.append(DiscreteMeasure(support=support, weights=_uniform_weights(support.shape[0])))
        labels.append(f"node {node_idx + 1}")
    return ShapeSpaceDataset(
        measures=measures,
        base_support=base,
        object_name="chair",
        view_labels=labels,
        description="Partial chair observations with heterogeneous viewpoints, occlusion, and small deformations.",
    )


def make_initial_shape_support(*, seed: int, num_support: int) -> np.ndarray:
    if int(num_support) <= 0:
        raise ValueError("num_support must be positive")
    rng = np.random.default_rng(int(seed))
    support = rng.normal(loc=(0.0, 0.0, 0.76), scale=(0.46, 0.38, 0.30), size=(int(num_support), 3))
    support[:, 0] = np.clip(support[:, 0], -0.95, 0.95)
    support[:, 1] = np.clip(support[:, 1], -0.74, 0.74)
    support[:, 2] = np.clip(support[:, 2], 0.05, 1.48)
    return support.astype(np.float64, copy=False)


def run_shape_space_simulation(
    dataset: ShapeSpaceDataset,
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
        initial_support=make_initial_shape_support(seed=int(seed), num_support=int(num_support)),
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
        "concept": "shape_space_pointcloud_barycenter",
        "object": "chair",
        "dimension": 3,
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


def _project_points(points: np.ndarray, *, azim: float, elev: float) -> tuple[np.ndarray, np.ndarray]:
    center = np.asarray([0.0, 0.0, 0.78], dtype=np.float64)
    right, up, forward = _camera_basis(azim=float(azim), elev=float(elev))
    shifted = np.asarray(points, dtype=np.float64) - center
    projected = np.column_stack([shifted @ right, shifted @ up])
    depth = shifted @ forward
    return projected, depth


def _projection_limits(*, azim: float, elev: float) -> tuple[float, float, float, float]:
    xs = [-1.10, 1.10]
    ys = [-0.88, 0.88]
    zs = [-0.05, 1.58]
    corners = np.asarray([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64)
    projected, _ = _project_points(corners, azim=float(azim), elev=float(elev))
    xmin, ymin = projected.min(axis=0)
    xmax, ymax = projected.max(axis=0)
    xpad = 0.050 * max(float(xmax - xmin), 1e-6)
    ypad = 0.070 * max(float(ymax - ymin), 1e-6)
    return float(xmin - xpad), float(xmax + xpad), float(ymin - ypad), float(ymax + ypad)


def _style_cloud_axis(
    ax: Any,
    *,
    title: str,
    azim: float,
    elev: float = 22.0,
    title_color: str = PALETTE["ink"],
    border_color: str | None = None,
    fontsize: int = 13,
) -> None:
    xmin, xmax, ymin, ymax = _projection_limits(azim=float(azim), elev=float(elev))
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("white")
    ax.set_title(title, loc="left", fontsize=fontsize, fontweight="bold", color=title_color, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(border_color is not None)
        if border_color is not None:
            spine.set_linewidth(2.0)
            spine.set_edgecolor(border_color)


def _draw_lit_cloud(
    ax: Any,
    support: np.ndarray,
    *,
    color: str,
    azim: float,
    elev: float = 22.0,
    size: float = 0.022,
    alpha: float = 0.92,
    max_points: int | None = None,
) -> None:
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Circle, Ellipse

    points = np.asarray(support, dtype=np.float64)
    if max_points is not None and points.shape[0] > int(max_points):
        ids = np.linspace(0, points.shape[0] - 1, int(max_points), dtype=int)
        points = points[ids]
    projected, depth = _project_points(points, azim=float(azim), elev=float(elev))
    order = np.argsort(depth)
    projected = projected[order]
    depth = depth[order]
    depth_norm = (depth - float(depth.min())) / max(float(depth.max() - depth.min()), 1e-9)
    balls = []
    highlights = []
    shadows = []
    colors = []
    for (x_value, y_value), value in zip(projected, depth_norm, strict=False):
        radius = float(size) * (0.78 + 0.34 * float(value))
        balls.append(Circle((float(x_value), float(y_value)), radius))
        colors.append(_shade_color(color, 0.48 + 0.40 * float(value)))
        highlights.append(Circle((float(x_value) - 0.27 * radius, float(y_value) + 0.30 * radius), 0.34 * radius))
        shadows.append(
            Ellipse(
                (float(x_value) + 0.16 * radius, float(y_value) - 0.38 * radius),
                width=1.45 * radius,
                height=0.50 * radius,
                angle=-12.0,
            )
        )
    if shadows:
        ax.add_collection(PatchCollection(shadows, facecolor=PALETTE["shadow"], edgecolor="none", alpha=0.055, zorder=1))
    ax.add_collection(
        PatchCollection(balls, facecolors=colors, edgecolors="#0f172a", linewidths=0.13, alpha=float(alpha), zorder=3)
    )
    ax.add_collection(PatchCollection(highlights, facecolor="white", edgecolor="none", alpha=0.30 * float(alpha), zorder=4))


def _draw_graph(ax: Any, adjacency: np.ndarray, *, phase: str) -> None:
    n = int(adjacency.shape[0])
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    positions = np.column_stack([0.5 + 0.35 * np.cos(angles), 0.5 + 0.35 * np.sin(angles)])
    is_gossip = "gossip" in phase.lower()
    edge_color = PALETTE["blue"] if is_gossip else PALETTE["edge"]
    node_color = PALETTE["orange"] if "local" in phase.lower() else PALETTE["ink"]
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Network", loc="left", fontsize=12, fontweight="bold", color=PALETTE["ink"], pad=6)
    for i in range(n):
        for j in range(i + 1, n):
            if adjacency[i, j] > 0:
                ax.plot(
                    [positions[i, 0], positions[j, 0]],
                    [positions[i, 1], positions[j, 1]],
                    color=edge_color,
                    linewidth=2.0 if is_gossip else 1.5,
                    alpha=0.84 if is_gossip else 0.70,
                )
    ax.scatter(positions[:, 0], positions[:, 1], s=150, color="white", edgecolors=node_color, linewidths=2.0, zorder=3)
    ax.scatter(positions[:, 0], positions[:, 1], s=38, color=node_color, zorder=4)


def _draw_curve(ax: Any, metrics: dict[str, Any], *, upto_round: int | None = None) -> None:
    values = np.asarray(metrics["decentralized_objective_history"], dtype=np.float64)
    ref = float(metrics["centralized_reference_objective"])
    gap = np.maximum((values - ref) / max(abs(ref), 1e-12), 1e-8)
    rounds = np.arange(1, len(gap) + 1)
    visible = len(gap) if upto_round is None else max(1, min(int(upto_round), len(gap)))
    ax.semilogy(rounds, gap, color=PALETTE["edge"], linewidth=2.0)
    ax.semilogy(rounds[:visible], gap[:visible], color=PALETTE["blue"], linewidth=3.0)
    ax.scatter([rounds[visible - 1]], [gap[visible - 1]], s=36, color=PALETTE["blue"], zorder=4)
    ax.set_title("Normalized WB objective gap", loc="left", fontsize=12, fontweight="bold", color=PALETTE["ink"])
    ax.set_xlabel("Round", fontsize=10, color=PALETTE["muted"])
    ax.set_ylabel("Gap", fontsize=10, color=PALETTE["muted"])
    ax.tick_params(labelsize=9, colors=PALETTE["muted"])
    ax.grid(True, color=PALETTE["light"], linewidth=0.9)
    for spine in ax.spines.values():
        spine.set_color(PALETTE["light"])


def _consensus_at(cache: CachedSimulation, round_idx: int) -> np.ndarray:
    if int(round_idx) <= 0:
        return cache.initial_supports.mean(axis=0)
    return cache.rounds[min(int(round_idx), len(cache.rounds)) - 1].consensus_support


def save_filmstrip_png(
    cache: CachedSimulation,
    reference: CentralizedReference,
    output_dir: Path,
    *,
    dpi: int,
) -> Path:
    plt = _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "barycenter_filmstrip.png"
    checkpoints = [0, 1, 4, 8, 12, len(cache.rounds)]
    checkpoints = sorted({item for item in checkpoints if 0 <= item <= len(cache.rounds)})
    labels = ["Initialization" if item == 0 else f"Round {item}" for item in checkpoints]
    supports = [_consensus_at(cache, item) for item in checkpoints]
    labels.append("Centralized WB reference")
    supports.append(reference.support)
    fig = plt.figure(figsize=(2.55 * len(supports), 3.00), dpi=int(dpi), facecolor="white")
    for idx, (label, support) in enumerate(zip(labels, supports, strict=True), start=1):
        ax = fig.add_subplot(1, len(supports), idx)
        _style_cloud_axis(ax, title=label, azim=-52.0, fontsize=11, title_color=PALETTE["blue"] if idx == len(supports) else PALETTE["ink"])
        _draw_lit_cloud(ax, support, color=PALETTE["blue"], azim=-52.0, size=0.022, max_points=420)
    fig.suptitle("Chair Wasserstein Barycenter Filmstrip", fontsize=18, fontweight="bold", color=PALETTE["ink"], y=0.99)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.03, top=0.80, wspace=0.06)
    fig.savefig(path, dpi=int(dpi), facecolor="white")
    plt.close(fig)
    return path


def save_critical_supports_png(
    dataset: ShapeSpaceDataset,
    cache: CachedSimulation,
    reference: CentralizedReference,
    output_dir: Path,
    *,
    dpi: int,
) -> Path:
    plt = _configure_matplotlib()
    path = output_dir / "critical_supports.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    final_support = cache.rounds[-1].consensus_support
    fig = plt.figure(figsize=(12.6, 3.6), dpi=int(dpi), facecolor="white")
    titles = ["Local partial input", "All local views", "Decentralized consensus", "Centralized WB reference"]
    supports = [dataset.measures[0].support, None, final_support, reference.support]
    colors = [PALETTE["gray"], PALETTE["gray"], PALETTE["blue"], PALETTE["blue"]]
    for idx, title in enumerate(titles, start=1):
        ax = fig.add_subplot(1, 4, idx)
        _style_cloud_axis(ax, title=title, azim=-54.0, fontsize=12, title_color=PALETTE["blue"] if idx >= 3 else PALETTE["ink"])
        if supports[idx - 1] is None:
            for measure in dataset.measures:
                _draw_lit_cloud(ax, measure.support, color=PALETTE["gray"], azim=-54.0, size=0.010, alpha=0.30, max_points=180)
        else:
            _draw_lit_cloud(ax, supports[idx - 1], color=colors[idx - 1], azim=-54.0, size=0.021, max_points=420)
    fig.suptitle("Support Geometry Captured In Wasserstein Space", fontsize=18, fontweight="bold", color=PALETTE["ink"], y=0.99)
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.04, top=0.78, wspace=0.08)
    fig.savefig(path, dpi=int(dpi), facecolor="white")
    plt.close(fig)
    return path


def _animation_states(cache: CachedSimulation, *, final_orbit_frames: int) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = [
        {"phase": "Initialization", "round": 0, "completed": 0, "support": cache.initial_supports.mean(axis=0), "azim": -54.0, "duration": 1600}
    ]
    for idx, item in enumerate(cache.rounds, start=1):
        states.append(
            {
                "phase": "Local interpolation",
                "round": idx,
                "completed": idx,
                "support": item.after_local.mean(axis=0),
                "azim": -54.0,
                "duration": 480,
            }
        )
        states.append(
            {
                "phase": "Neighbor gossip",
                "round": idx,
                "completed": idx,
                "support": item.consensus_support,
                "azim": -54.0,
                "duration": 560,
            }
        )
    for orbit_idx in range(max(1, int(final_orbit_frames))):
        states.append(
            {
                "phase": "Final rotation",
                "round": len(cache.rounds),
                "completed": len(cache.rounds),
                "support": cache.rounds[-1].consensus_support,
                "azim": -54.0 + 360.0 * float(orbit_idx) / max(1.0, float(final_orbit_frames)),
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
    dataset: ShapeSpaceDataset,
    cache: CachedSimulation,
    reference: CentralizedReference,
    metrics: dict[str, Any],
    state: dict[str, Any],
    *,
    dpi: int,
) -> Any:
    plt = _configure_matplotlib()
    phase = str(state["phase"])
    phase_color = PALETTE["orange"] if "local" in phase.lower() else PALETTE["blue"] if "gossip" in phase.lower() else PALETTE["ink"]
    border = PALETTE["orange"] if "local" in phase.lower() else None
    fig = plt.figure(figsize=(15.6, 8.8), dpi=int(dpi), facecolor="white")
    grid = fig.add_gridspec(3, 4, height_ratios=[0.92, 3.00, 1.08], width_ratios=[0.88, 1.28, 1.28, 1.12], hspace=0.26, wspace=0.13)
    local_grid = grid[0, :].subgridspec(1, len(dataset.measures), wspace=0.05)
    for idx, measure in enumerate(dataset.measures):
        ax_local = fig.add_subplot(local_grid[0, idx])
        _style_cloud_axis(ax_local, title=f"Local {idx + 1}", azim=-48.0 + 16.0 * idx, fontsize=9, title_color=PALETTE["muted"])
        _draw_lit_cloud(ax_local, measure.support, color=PALETTE["gray"], azim=-48.0 + 16.0 * idx, size=0.011, alpha=0.72, max_points=120)

    ax_graph = fig.add_subplot(grid[1, 0])
    _draw_graph(ax_graph, cache.adjacency, phase=phase)

    ax_current = fig.add_subplot(grid[1, 1:3])
    _style_cloud_axis(
        ax_current,
        title="Network consensus chair estimate",
        azim=float(state["azim"]),
        title_color=PALETTE["blue"],
        border_color=border,
        fontsize=15,
    )
    _draw_lit_cloud(ax_current, state["support"], color=PALETTE["blue"], azim=float(state["azim"]), size=0.026, max_points=460)

    ax_ref = fig.add_subplot(grid[1, 3])
    _style_cloud_axis(ax_ref, title="Centralized WB reference", azim=float(state["azim"]), title_color=PALETTE["blue"], fontsize=13)
    _draw_lit_cloud(ax_ref, reference.support, color=PALETTE["blue"], azim=float(state["azim"]), size=0.022, max_points=420)

    ax_curve = fig.add_subplot(grid[2, :])
    _draw_curve(ax_curve, metrics, upto_round=int(state["completed"]))
    title = "Initialization: shared ordered support" if int(state["round"]) == 0 else f"Round {state['round']}/{len(cache.rounds)}: {phase}"
    if "rotation" in phase.lower():
        title = "Final synchronized rotation"
        phase_color = PALETTE["blue"]
    fig.suptitle(title, fontsize=22, fontweight="bold", color=phase_color, y=0.985)
    fig.subplots_adjust(left=0.050, right=0.985, bottom=0.065, top=0.91)
    image = _canvas_to_image(fig)
    plt.close(fig)
    return image


def save_animation_gif(
    dataset: ShapeSpaceDataset,
    cache: CachedSimulation,
    reference: CentralizedReference,
    metrics: dict[str, Any],
    output_dir: Path,
    *,
    dpi: int,
    fps: int,
    final_orbit_frames: int,
) -> Path:
    path = output_dir / "decentralized_shape_barycenter.gif"
    states = _animation_states(cache, final_orbit_frames=int(final_orbit_frames))
    frames = [
        _render_animation_frame(dataset, cache, reference, metrics, state, dpi=int(dpi))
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
    filmstrip_png: Path,
    critical_supports_png: Path,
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
            "filmstrip_png": _relative_path(filmstrip_png),
            "critical_supports_png": _relative_path(critical_supports_png),
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a ShapeNet-style 3D point-cloud barycenter demo.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "shape_space_barycenter")
    parser.add_argument("--object", dest="object_name", default=DEFAULT_OBJECT, choices=["chair"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-nodes", type=int, default=DEFAULT_NUM_NODES)
    parser.add_argument("--num-support", type=int, default=DEFAULT_NUM_SUPPORT)
    parser.add_argument("--local-measure-size", type=int, default=DEFAULT_LOCAL_MEASURE_SIZE)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--gossip-steps", type=int, default=DEFAULT_GOSSIP_STEPS)
    parser.add_argument("--centralized-rounds", type=int, default=18)
    parser.add_argument("--topology", default=DEFAULT_TOPOLOGY)
    parser.add_argument("--solver", choices=["sinkhorn", "emd"], default=DEFAULT_SOLVER)
    parser.add_argument("--sinkhorn-reg", type=float, default=DEFAULT_SINKHORN_REG)
    parser.add_argument("--eta", type=float, default=DEFAULT_ETA)
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--final-orbit-frames", type=int, default=DEFAULT_FINAL_ORBIT_FRAMES)
    parser.add_argument("--skip-animation", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = make_shape_space_dataset(
        object_name=args.object_name,
        num_nodes=args.num_nodes,
        local_measure_size=args.local_measure_size,
        seed=args.seed,
    )
    cache = run_shape_space_simulation(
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
    filmstrip_png = save_filmstrip_png(cache, reference, args.output_dir, dpi=args.dpi)
    critical_supports_png = save_critical_supports_png(dataset, cache, reference, args.output_dir, dpi=args.dpi)
    animation_gif: Path | None = None
    stale_gif = args.output_dir / "decentralized_shape_barycenter.gif"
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
            final_orbit_frames=args.final_orbit_frames,
        )
    config: dict[str, Any] = {
        "object": str(args.object_name),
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
        "dpi": int(args.dpi),
        "fps": int(args.fps),
        "final_orbit_frames": int(args.final_orbit_frames),
        "skip_animation": bool(args.skip_animation),
    }
    metrics_path = write_metrics_json(
        args.output_dir,
        config=config,
        metrics=metrics,
        filmstrip_png=filmstrip_png,
        critical_supports_png=critical_supports_png,
        animation_gif=animation_gif,
    )
    print(
        json.dumps(
            {
                "animation_gif": str(animation_gif) if animation_gif is not None else None,
                "filmstrip_png": str(filmstrip_png),
                "critical_supports_png": str(critical_supports_png),
                "metrics": str(metrics_path),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
