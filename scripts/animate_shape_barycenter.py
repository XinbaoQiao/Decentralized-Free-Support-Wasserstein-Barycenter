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

from decentralized_wb.metrics import (  # noqa: E402
    estimated_consensus_barycenter_objective,
    estimated_global_barycenter_objective,
)
from decentralized_wb.visualization import (  # noqa: E402
    CachedSimulation,
    DEFAULT_IMAGE_EXTENT,
    DEFAULT_SEED,
    build_demo_adjacency,
    default_splat_bandwidth,
    default_support_count,
    make_shape_dataset,
    naive_pixel_average,
    render_support_to_image,
    run_cached_interpolate_then_gossip,
)


TOPOLOGY_ORDER = ["fully-connected", "ring", "grid", "star", "exponential", "random-geometric"]
TOPOLOGY_LABELS = {
    "fully-connected": "Fully-connected",
    "ring": "Ring",
    "grid": "Grid",
    "star": "Star",
    "directed-ring": "Directed Ring",
    "exponential": "Exponential",
    "random-geometric": "Random Geometric",
}
GOSSIP_ANIMATION_SUBFRAMES = 3
LOCAL_INTERPOLATION_HOLD_MULTIPLIER = 3
TOPOLOGY_INITIALIZATION_HOLD_MULTIPLIER = 10
TOPOLOGY_GIF_MAX_FPS = 3
TOPOLOGY_EXPORT_DPI_SCALE = 1.5
TOPOLOGY_EXPORT_IMAGE_SCALE = 1.375
PAPER_BG = "#f7f7f4"
INK = "#171717"
MUTED = "#4b5563"
CONSENSUS_BLUE = "#2563eb"
LOCAL_GOLD = "#b45309"
LIGHT_EDGE = "#cbd5e1"
GRID_LINE = "#e5e7eb"
TOPOLOGY_CONSENSUS_PANEL_X_SHIFT = -0.028


@dataclass(frozen=True)
class RenderedFrame:
    phase: str
    round_number: int
    completed_rounds: int
    node_images: list[np.ndarray]
    consensus_image: np.ndarray


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Animate trajectory-consistent Interpolate-then-Gossip and the "
            "network consensus barycenter estimate for synthetic shape data."
        )
    )
    parser.add_argument(
        "--shape",
        choices=["crescent", "star", "ring-parts", "target-parts", "flower-parts", "point-cloud"],
        default="crescent",
    )
    parser.add_argument(
        "--topology",
        choices=["fully-connected", "ring", "grid", "star", "directed-ring", "exponential", "ring-plus-shortcuts", "random-geometric"],
        default="ring",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-nodes", type=int, default=9)
    parser.add_argument(
        "--num-support",
        type=int,
        default=None,
        help="Defaults to 160 for crescent, 224 for star/ring/target/flower parts, and 128 for point-cloud.",
    )
    parser.add_argument("--local-measure-size", type=int, default=None)
    parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Defaults to 16 for part-based shapes and 30 otherwise.",
    )
    parser.add_argument(
        "--gossip-steps",
        type=int,
        default=None,
        help="Defaults to 3 for all visualization shapes.",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=None,
        help="Local interpolation step size. Defaults to 0.9 for all visualization shapes.",
    )
    parser.add_argument("--solver", choices=["sinkhorn", "emd"], default="emd")
    parser.add_argument(
        "--sinkhorn-reg",
        type=float,
        default=None,
        help="Defaults to 0.18 for part-based shapes and 0.08 otherwise.",
    )
    parser.add_argument("--shortcut-count", type=int, default=None)
    parser.add_argument("--geometric-radius", type=float, default=None)
    parser.add_argument("--grid-shape", type=int, nargs=2, metavar=("ROWS", "COLS"), default=None)
    parser.add_argument("--image-size", type=int, default=72)
    parser.add_argument("--bandwidth", type=float, default=None)
    parser.add_argument(
        "--dpi",
        type=int,
        default=160,
        help=(
            "Export DPI. Default produces 2560x1440 GIF frames for the 16:9 animation; "
            "topology animations are exported at 1.5x this DPI for sharper viewing."
        ),
    )
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "demo_crescent")
    parser.add_argument(
        "--include-pixel-average",
        action="store_true",
        help="Add a compact final-frame comparison against a naive average of rendered local samples.",
    )
    parser.add_argument(
        "--show-local-data",
        action="store_true",
        help="Show a compact strip of each client's fixed local data distribution.",
    )
    parser.add_argument(
        "--hide-local-data",
        action="store_true",
        help="Deprecated compatibility flag; local data is hidden by default unless --show-local-data is used.",
    )
    parser.add_argument("--skip-mp4", action="store_true", help="Only write GIF/PNG/JSON outputs.")
    parser.add_argument(
        "--skip-main-animation",
        action="store_true",
        help="Skip the root decentralized_barycenter_<shape>.gif and only write comparison/topology animations.",
    )
    return parser


def _resolve_num_support(shape: str, requested: int | None) -> int:
    return default_support_count(shape) if requested is None else int(requested)


def _resolve_local_measure_size(shape: str, num_support: int, requested: int | None) -> int:
    if requested is not None:
        return int(requested)
    if shape in {"ring-parts", "target-parts", "flower-parts"}:
        return max(448, int(round(2.0 * float(num_support))))
    if shape == "star":
        return max(256, int(round(1.2 * float(num_support))))
    if shape == "point-cloud":
        return max(160, int(round(1.25 * float(num_support))))
    return max(192, int(round(1.2 * float(num_support))))


def _resolve_rounds(shape: str, requested: int | None) -> int:
    if requested is not None:
        return int(requested)
    return 16 if shape in {"ring-parts", "target-parts", "flower-parts"} else 30


def _resolve_dynamics(shape: str, eta: float | None, gossip_steps: int | None, sinkhorn_reg: float | None) -> tuple[float, int, float]:
    if shape in {"ring-parts", "target-parts", "flower-parts"}:
        return (
            0.9 if eta is None else float(eta),
            3 if gossip_steps is None else int(gossip_steps),
            0.18 if sinkhorn_reg is None else float(sinkhorn_reg),
        )
    return (
        0.9 if eta is None else float(eta),
        3 if gossip_steps is None else int(gossip_steps),
        0.08 if sinkhorn_reg is None else float(sinkhorn_reg),
    )


def _graph_layout(num_nodes: int) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, int(num_nodes), endpoint=False)
    radius = 0.35
    center = np.array([0.5, 0.5], dtype=np.float64)
    return np.column_stack([center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles)])


def _factor_grid_shape(num_nodes: int) -> tuple[int, int]:
    n = int(num_nodes)
    best_rows = 1
    best_cols = n
    for rows in range(1, int(np.sqrt(n)) + 1):
        if n % rows == 0:
            cols = n // rows
            if abs(cols - rows) < abs(best_cols - best_rows):
                best_rows, best_cols = rows, cols
    return best_rows, best_cols


def _grid_layout(num_nodes: int, grid_shape: tuple[int, int]) -> np.ndarray:
    rows, cols = int(grid_shape[0]), int(grid_shape[1])
    xs = np.linspace(0.18, 0.82, cols, dtype=np.float64) if cols > 1 else np.array([0.5], dtype=np.float64)
    ys = np.linspace(0.82, 0.18, rows, dtype=np.float64) if rows > 1 else np.array([0.5], dtype=np.float64)
    return np.array([[x, y] for y in ys for x in xs], dtype=np.float64)[: int(num_nodes)]


def _topology_positions(topology: str, num_nodes: int, *, seed: int, grid_shape: tuple[int, int] | None = None) -> np.ndarray:
    topology_key = str(topology).lower().strip().replace("_", "-")
    if topology_key == "grid":
        return _grid_layout(int(num_nodes), _factor_grid_shape(num_nodes) if grid_shape is None else grid_shape)
    if topology_key == "star":
        leaves = max(0, int(num_nodes) - 1)
        if leaves == 0:
            return np.array([[0.5, 0.5]], dtype=np.float64)
        angles = np.linspace(0.0, 2.0 * np.pi, leaves, endpoint=False)
        outer = np.column_stack([0.5 + 0.36 * np.cos(angles), 0.5 + 0.36 * np.sin(angles)])
        return np.vstack([np.array([[0.5, 0.5]], dtype=np.float64), outer])
    if topology_key == "exponential" and int(num_nodes) == 6:
        return np.array(
            [
                [0.20, 0.78],
                [0.50, 0.82],
                [0.80, 0.78],
                [0.20, 0.22],
                [0.50, 0.18],
                [0.80, 0.22],
            ],
            dtype=np.float64,
        )
    if topology_key == "random-geometric":
        rng = np.random.default_rng(int(seed))
        points = rng.uniform(0.0, 1.0, size=(int(num_nodes), 2))
        span = np.maximum(points.max(axis=0) - points.min(axis=0), 1e-9)
        return 0.14 + 0.72 * (points - points.min(axis=0)) / span
    return _graph_layout(int(num_nodes))


def _gallery_adjacency(topology: str, num_nodes: int, *, seed: int) -> np.ndarray:
    grid_shape = _factor_grid_shape(num_nodes) if topology == "grid" else None
    return build_demo_adjacency(int(num_nodes), topology, seed=int(seed), grid_shape=grid_shape)


def _comparison_adjacency(
    topology: str,
    num_nodes: int,
    *,
    seed: int,
    grid_shape: tuple[int, int] | None,
    shortcut_count: int | None,
    geometric_radius: float | None,
) -> np.ndarray:
    topology_key = str(topology).lower().strip().replace("_", "-")
    resolved_grid_shape = _factor_grid_shape(num_nodes) if topology_key == "grid" and grid_shape is None else grid_shape
    return build_demo_adjacency(
        int(num_nodes),
        topology_key,
        seed=int(seed),
        grid_shape=resolved_grid_shape,
        shortcut_count=shortcut_count,
        geometric_radius=geometric_radius,
    )


def _draw_plain_graph(
    ax: Any,
    adjacency: np.ndarray,
    positions: np.ndarray,
    *,
    node_size: float,
    edge_color: str,
    node_color: str = INK,
    edge_width: float = 2.0,
    node_edge_color: str | None = None,
    node_edge_width: float = 0.0,
) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    directed = not np.allclose(adjacency, adjacency.T, atol=1e-12)
    if directed:
        for i in range(adjacency.shape[0]):
            for j in np.flatnonzero(adjacency[i] > 0.0):
                start = positions[int(j)]
                end = positions[int(i)]
                delta = end - start
                ax.annotate(
                    "",
                    xy=start + 0.82 * delta,
                    xytext=start + 0.18 * delta,
                    arrowprops={
                        "arrowstyle": "->",
                        "color": edge_color,
                        "lw": float(edge_width),
                        "alpha": 0.78,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                    zorder=1,
                )
    else:
        for i in range(adjacency.shape[0]):
            for j in range(i + 1, adjacency.shape[1]):
                if adjacency[i, j] > 0.0:
                    ax.plot(
                        [positions[i, 0], positions[j, 0]],
                        [positions[i, 1], positions[j, 1]],
                        color=edge_color,
                        linewidth=float(edge_width),
                        alpha=0.78,
                        zorder=1,
                    )
    scatter_kwargs: dict[str, Any] = {
        "s": node_size,
        "color": node_color,
        "zorder": 2,
    }
    if node_edge_color is not None:
        scatter_kwargs["edgecolors"] = node_edge_color
        scatter_kwargs["linewidths"] = float(node_edge_width)
    ax.scatter(positions[:, 0], positions[:, 1], **scatter_kwargs)


def _draw_topology_gallery(ax: Any, *, num_nodes: int, seed: int, active_topology: str) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_facecolor("white")
    ax.axis("off")
    width = 1.0 / float(len(TOPOLOGY_ORDER))
    for idx, topology in enumerate(TOPOLOGY_ORDER):
        left = idx * width
        inset = ax.inset_axes([left, 0.005, width, 0.82], transform=ax.transAxes)
        inset.set_facecolor("white")
        adjacency = _gallery_adjacency(topology, num_nodes, seed=seed)
        positions = _topology_positions(topology, num_nodes, seed=seed)
        positions = np.clip(0.5 + 1.30 * (positions - 0.5), 0.025, 0.975)
        _draw_plain_graph(
            inset,
            adjacency,
            positions,
            node_size=70.0,
            edge_color=CONSENSUS_BLUE,
            node_color="#f8fafc",
            edge_width=2.25,
            node_edge_color=INK,
            node_edge_width=0.9,
        )
        title_size = 16 if topology == "random-geometric" else 17
        title_x = left + 0.5 * width
        title_ha = "center"
        if idx == len(TOPOLOGY_ORDER) - 1:
            title_x = 0.996
            title_ha = "right"
        ax.text(
            title_x,
            0.94,
            TOPOLOGY_LABELS[topology],
            ha=title_ha,
            va="center",
            fontsize=title_size,
            color=INK,
            fontweight="semibold",
            transform=ax.transAxes,
        )


def _draw_network_snapshot(
    ax: Any,
    *,
    cache: CachedSimulation,
    topology: str,
    seed: int,
    image_size: int,
    bandwidth: float,
    title: str,
    supports: np.ndarray | None = None,
    edge_color: str = LIGHT_EDGE,
    title_color: str = INK,
    thumbnail_edge_color: str = INK,
    thumbnail_edge_width: float = 1.0,
) -> None:
    positions = _topology_positions(topology, cache.adjacency.shape[0], seed=int(seed))
    _draw_plain_graph(ax, cache.adjacency, positions, node_size=56.0, edge_color=edge_color)
    ax.set_title(title, loc="left", pad=5, fontsize=19, color=title_color, fontweight="semibold")
    if supports is None:
        supports = cache.rounds[-1].after_gossip if cache.rounds else cache.initial_supports
    thumb_size = 0.205 if cache.adjacency.shape[0] <= 8 else 0.165
    for support, position in zip(supports, positions, strict=True):
        ax_thumb = ax.inset_axes(
            [position[0] - thumb_size / 2.0, position[1] - thumb_size / 2.0, thumb_size, thumb_size],
            transform=ax.transAxes,
            zorder=3,
        )
        weights = cache.weights if support.shape[0] == cache.weights.shape[0] else None
        image = render_support_to_image(support, weights=weights, image_size=int(image_size), bandwidth=float(bandwidth))
        ax_thumb.imshow(image, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
        ax_thumb.set_xticks([])
        ax_thumb.set_yticks([])
        for spine in ax_thumb.spines.values():
            spine.set_edgecolor(thumbnail_edge_color)
            spine.set_linewidth(float(thumbnail_edge_width))


def _set_adaptive_objective_ylim(
    ax: Any,
    *series: np.ndarray,
    lower: float | None = None,
    upper: float | None = None,
) -> None:
    arrays = [np.asarray(values, dtype=np.float64).ravel() for values in series if np.asarray(values).size]
    if not arrays:
        return
    values = np.concatenate(arrays)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    raw_min = float(lower) if lower is not None else float(np.min(values))
    raw_max = float(upper) if upper is not None else float(np.max(values))
    if raw_max < raw_min:
        raw_min, raw_max = raw_max, raw_min
    span = max(raw_max - raw_min, max(abs(raw_max), 1.0) * 1e-3)
    margin = 0.10 * span
    ymin = max(0.0, raw_min - margin)
    ymax = raw_max + margin
    if ymax <= ymin:
        ymax = ymin + span
    ax.set_ylim(ymin, ymax)


def _cache_consensus_objectives(
    cache: CachedSimulation,
    measures: list[Any],
    *,
    solver: str,
    sinkhorn_reg: float,
) -> np.ndarray:
    initial_support = np.asarray(cache.initial_supports, dtype=np.float64).mean(axis=0)
    initial_value = estimated_consensus_barycenter_objective(
        initial_support,
        cache.weights,
        measures,
        solver=str(solver),
        sinkhorn_reg=float(sinkhorn_reg),
    )
    return np.asarray(
        [float(initial_value)]
        + [
            estimated_consensus_barycenter_objective(
                item.consensus_support,
                cache.weights,
                measures,
                solver=str(solver),
                sinkhorn_reg=float(sinkhorn_reg),
            )
            for item in cache.rounds
        ],
        dtype=np.float64,
    )


def _best_so_far_objective(objectives: np.ndarray) -> np.ndarray:
    values = np.asarray(objectives, dtype=np.float64)
    if values.size == 0:
        return values
    return np.minimum.accumulate(values)


def _cache_decentralized_runner_objectives(
    cache: CachedSimulation,
    measures: list[Any],
    *,
    solver: str,
    sinkhorn_reg: float,
) -> np.ndarray:
    values: list[float] = [
        estimated_global_barycenter_objective(
            np.asarray(cache.initial_supports, dtype=np.float64),
            cache.weights,
            measures,
            solver=str(solver),
            sinkhorn_reg=float(sinkhorn_reg),
        )
    ]
    for item in cache.rounds:
        values.append(
            estimated_global_barycenter_objective(
                np.asarray(item.after_gossip, dtype=np.float64),
                cache.weights,
                measures,
                solver=str(solver),
                sinkhorn_reg=float(sinkhorn_reg),
            )
        )
    return np.asarray(values, dtype=np.float64)


def _run_centralized_reference_history(
    measures: list[Any],
    initial_support: np.ndarray,
    weights: np.ndarray,
    *,
    rounds: int,
) -> list[np.ndarray]:
    import ot

    support = np.asarray(initial_support, dtype=np.float64).copy()
    support_weights = np.asarray(weights, dtype=np.float64)
    support_weights = support_weights / max(float(support_weights.sum()), 1e-12)
    locations = [np.asarray(measure.support, dtype=np.float64) for measure in measures]
    measure_weights = [
        np.asarray(measure.weights, dtype=np.float64) / max(float(np.sum(measure.weights)), 1e-12)
        for measure in measures
    ]
    barycenter_weights = np.full(len(locations), 1.0 / float(len(locations)), dtype=np.float64)
    history = [support.copy()]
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
    return history


def _centralized_reference_objectives(
    measures: list[Any],
    weights: np.ndarray,
    centralized_history: list[np.ndarray],
    *,
    total_rounds: int,
    solver: str,
    sinkhorn_reg: float,
) -> np.ndarray:
    if not centralized_history:
        return np.asarray([], dtype=np.float64)
    values: list[float] = []
    for round_idx in range(0, int(total_rounds) + 1):
        progress = float(round_idx) / max(float(total_rounds), 1.0)
        history_idx = int(round(progress * float(len(centralized_history) - 1)))
        support = centralized_history[min(max(history_idx, 0), len(centralized_history) - 1)]
        values.append(
            estimated_consensus_barycenter_objective(
                support,
                weights,
                measures,
                solver=str(solver),
                sinkhorn_reg=float(sinkhorn_reg),
            )
        )
    return np.asarray(values, dtype=np.float64)


def _normalized_residual(residuals: np.ndarray) -> np.ndarray:
    values = np.asarray(residuals, dtype=np.float64)
    if values.size == 0:
        return values
    denominator = max(float(np.max(np.abs(values))), 1e-12)
    return values / denominator


def _draw_objective_curve(
    ax: Any,
    objectives: np.ndarray,
    *,
    title: str,
    completed_rounds: int | None = None,
    centralized_objectives: np.ndarray | None = None,
    residuals: np.ndarray | None = None,
    show_xlabel: bool = True,
    show_best_so_far: bool = False,
) -> None:
    all_values = np.asarray(objectives, dtype=np.float64)
    centralized_values = np.asarray([] if centralized_objectives is None else centralized_objectives, dtype=np.float64)
    display_values = _best_so_far_objective(all_values) if bool(show_best_so_far) else all_values
    visible_count = len(all_values) if completed_rounds is None else max(0, min(int(completed_rounds) + 1, len(all_values)))
    rounds = np.arange(0, len(all_values))
    ax.set_title(title, loc="left", pad=6, fontsize=21, color=INK, fontweight="semibold")
    if display_values.size:
        ax.plot(rounds, display_values, color=LIGHT_EDGE, linewidth=2.0)
        if centralized_values.size:
            centralized_rounds = np.arange(0, len(centralized_values))
            ax.plot(
                centralized_rounds,
                centralized_values,
                color=LOCAL_GOLD,
                linewidth=2.4,
                alpha=0.88,
                label="Centralized WB",
            )
        if visible_count > 0:
            visible_rounds = np.arange(0, visible_count)
            visible_values = display_values[:visible_count]
            ax.plot(visible_rounds, visible_values, color=CONSENSUS_BLUE, linewidth=3.0, label="Decentralized WB")
            ax.scatter([visible_rounds[-1]], [visible_values[-1]], s=36, color=CONSENSUS_BLUE, zorder=3)
        _set_adaptive_objective_ylim(ax, display_values, centralized_values)
        if centralized_values.size and visible_count > 0:
            ax.legend(loc="upper right", fontsize=15, frameon=False)
    if len(all_values) == 1:
        ax.set_xlim(0.5, 1.5)
    else:
        ax.set_xlim(0, max(1, len(all_values) - 1))
    ax.set_xlabel("Round" if show_xlabel else "", fontsize=16)
    ax.set_ylabel("WB Objective", fontsize=15, color=MUTED)
    ax.tick_params(axis="both", labelsize=15, pad=2, colors=MUTED)
    ax.grid(True, color=GRID_LINE, linewidth=0.9, alpha=0.90)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _draw_residual_curve(
    ax: Any,
    residuals: np.ndarray,
    *,
    title: str,
    completed_rounds: int | None = None,
    show_xlabel: bool = True,
    y_max: float | None = None,
) -> None:
    values = np.asarray(residuals, dtype=np.float64)
    visible_count = len(values) if completed_rounds is None else max(0, min(int(completed_rounds), len(values)))
    rounds = np.arange(1, len(values) + 1)
    ax.set_title(title, loc="left", pad=5, fontsize=16, color=INK, fontweight="semibold")
    if values.size:
        ax.plot(rounds, values, color=LIGHT_EDGE, linewidth=2.0)
        if visible_count > 0:
            visible_rounds = np.arange(1, visible_count + 1)
            ax.plot(visible_rounds, values[:visible_count], color=CONSENSUS_BLUE, linewidth=3.0)
            ax.scatter([visible_rounds[-1]], [values[visible_count - 1]], s=32, color=CONSENSUS_BLUE, zorder=3)
    if len(values) == 1:
        ax.set_xlim(0.5, 1.5)
    else:
        ax.set_xlim(1, len(values))
    upper = float(y_max) if y_max is not None else (float(np.max(values)) if values.size else 1.0)
    ax.set_ylim(-0.03 * max(upper, 1e-12), 1.10 * max(upper, 1e-12))
    ax.set_xlabel("Round" if show_xlabel else "", fontsize=11)
    ax.set_ylabel("residual", fontsize=10)
    ax.tick_params(axis="both", labelsize=10, pad=2, colors=MUTED)
    ax.grid(True, color=GRID_LINE, linewidth=0.9, alpha=0.90)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _topology_frame_state(cache: CachedSimulation, frame_idx: int) -> tuple[str, int, int, np.ndarray, np.ndarray]:
    if int(frame_idx) <= 0 or not cache.rounds:
        supports = cache.initial_supports
        return "Shared initialization", 0, 0, supports, supports.mean(axis=0)
    round_offset = int(frame_idx) - 1
    round_idx = min(round_offset // 2, len(cache.rounds) - 1)
    item = cache.rounds[round_idx]
    if round_offset % 2 == 0:
        return "Local interpolation", int(item.round_idx) + 1, int(item.round_idx), item.after_local, item.after_local.mean(axis=0)
    return "Neighbor gossip", int(item.round_idx) + 1, int(item.round_idx) + 1, item.after_gossip, item.consensus_support


def _single_topology_frame_states(cache: CachedSimulation) -> list[tuple[str, int, int, np.ndarray, np.ndarray, float, int]]:
    initial = cache.initial_supports
    states: list[tuple[str, int, int, np.ndarray, np.ndarray, float, int]] = [
        (
            "Shared ordered initialization",
            0,
            0,
            initial,
            initial.mean(axis=0),
            0.0,
            TOPOLOGY_INITIALIZATION_HOLD_MULTIPLIER,
        )
    ]
    for item in cache.rounds:
        round_number = int(item.round_idx) + 1
        states.append(
            (
                "Local interpolation",
                round_number,
                int(item.round_idx),
                item.after_local,
                item.after_local.mean(axis=0),
                0.0,
                LOCAL_INTERPOLATION_HOLD_MULTIPLIER,
            )
        )
        local_consensus = item.after_local.mean(axis=0)
        for subframe in range(1, GOSSIP_ANIMATION_SUBFRAMES + 1):
            alpha = float(subframe) / float(GOSSIP_ANIMATION_SUBFRAMES)
            supports = (1.0 - alpha) * item.after_local + alpha * item.after_gossip
            consensus_support = (1.0 - alpha) * local_consensus + alpha * item.consensus_support
            completed_rounds = round_number if subframe == GOSSIP_ANIMATION_SUBFRAMES else int(item.round_idx)
            states.append(
                (
                    f"Neighbor gossip {subframe}/{GOSSIP_ANIMATION_SUBFRAMES}",
                    round_number,
                    completed_rounds,
                    supports,
                    consensus_support,
                    alpha,
                    1,
                )
            )
            states.append(
                (
                    f"Communication pause {subframe}/{GOSSIP_ANIMATION_SUBFRAMES}",
                    round_number,
                    completed_rounds,
                    supports,
                    consensus_support,
                    0.0,
                    1,
                )
            )
    return states


def _canvas_to_image(fig: Any) -> Any:
    from PIL import Image

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba).convert("RGB")


def _write_gif(
    path: Path,
    frames: list[Any],
    *,
    fps: int,
    end_hold_frames: int = 0,
    frame_durations: list[int] | None = None,
) -> None:
    if not frames:
        return
    frame_duration = max(1, int(round(1000.0 / max(1, int(fps)))))
    durations = [frame_duration] * len(frames) if frame_durations is None else list(frame_durations)
    if len(durations) != len(frames):
        raise ValueError("frame_durations must match the number of GIF frames")
    if durations and int(end_hold_frames) > 0:
        durations[-1] += frame_duration * int(end_hold_frames)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )


def _render_frames(
    cache: CachedSimulation,
    *,
    image_size: int,
    bandwidth: float,
) -> list[RenderedFrame]:
    frames: list[RenderedFrame] = [
        RenderedFrame(
            phase="Shared initialization",
            round_number=0,
            completed_rounds=0,
            node_images=[
                render_support_to_image(support, weights=cache.weights, image_size=image_size, bandwidth=bandwidth)
                for support in cache.initial_supports
            ],
            consensus_image=render_support_to_image(
                cache.initial_supports.mean(axis=0),
                weights=cache.weights,
                image_size=image_size,
                bandwidth=bandwidth,
            ),
        )
    ]
    for item in cache.rounds:
        round_number = int(item.round_idx) + 1
        local_consensus = item.after_local.mean(axis=0)
        frames.append(
            RenderedFrame(
                phase="Local interpolation",
                round_number=round_number,
                completed_rounds=round_number - 1,
                node_images=[
                    render_support_to_image(support, weights=cache.weights, image_size=image_size, bandwidth=bandwidth)
                    for support in item.after_local
                ],
                consensus_image=render_support_to_image(
                    local_consensus,
                    weights=cache.weights,
                    image_size=image_size,
                    bandwidth=bandwidth,
                ),
            )
        )
        frames.append(
            RenderedFrame(
                phase="Neighbor gossip",
                round_number=round_number,
                completed_rounds=round_number,
                node_images=[
                    render_support_to_image(support, weights=cache.weights, image_size=image_size, bandwidth=bandwidth)
                    for support in item.after_gossip
                ],
                consensus_image=render_support_to_image(
                    item.consensus_support,
                    weights=cache.weights,
                    image_size=image_size,
                    bandwidth=bandwidth,
                ),
            )
        )
    return frames


def _configure_paper_style(plt: Any) -> None:
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    font_family: list[str] = ["DejaVu Sans"]
    for family in ["Noto Sans CJK SC", "Noto Sans CJK JP", "Source Han Sans SC", "WenQuanYi Zen Hei", "SimHei"]:
        if family in available:
            font_family = [family, "DejaVu Sans"]
            break
    plt.rcParams.update(
        {
            "figure.facecolor": PAPER_BG,
            "axes.facecolor": PAPER_BG,
            "savefig.facecolor": PAPER_BG,
            "font.family": font_family,
            "mathtext.fontset": "dejavusans",
            "font.size": 16,
            "axes.titlesize": 19,
            "axes.labelsize": 17,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "axes.linewidth": 1.1,
            "axes.edgecolor": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "legend.frameon": False,
        }
    )


def _draw_image_panel(ax: Any, image: np.ndarray, title: str, *, title_loc: str = "left") -> None:
    ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
    ax.set_title(title, loc=title_loc, pad=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(INK)
        spine.set_linewidth(1.2)


def _draw_local_data_strip(ax: Any, sample_images: list[np.ndarray]) -> None:
    ax.set_title("Local client data distributions", loc="left", pad=6, color=INK, fontweight="semibold")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    count = len(sample_images)
    if count == 0:
        return
    margin = 0.035
    gap = 0.014
    width = min(0.105, (1.0 - 2.0 * margin - gap * (count - 1)) / float(count))
    total_width = count * width + (count - 1) * gap
    start = 0.5 - total_width / 2.0
    height = 0.72
    bottom = 0.02
    for node_id, image in enumerate(sample_images):
        left = start + node_id * (width + gap)
        ax_item = ax.inset_axes([left, bottom, width, height], transform=ax.transAxes)
        ax_item.imshow(image, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
        ax_item.set_xticks([])
        ax_item.set_yticks([])
        ax_item.set_title(f"Data {node_id}", fontsize=11, pad=1)
        for spine in ax_item.spines.values():
            spine.set_edgecolor("#d1d5db")
            spine.set_linewidth(1.0)


def _save_animation(
    *,
    cache: CachedSimulation,
    frames: list[RenderedFrame],
    local_sample_images: list[np.ndarray] | None,
    output_dir: Path,
    shape: str,
    topology: str,
    seed: int,
    fps: int,
    dpi: int,
    write_mp4: bool,
) -> tuple[Path, Path | None]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.patches import FancyArrowPatch
    from PIL import Image

    _configure_paper_style(plt)
    output_dir.mkdir(parents=True, exist_ok=True)
    positions = _topology_positions(topology, cache.adjacency.shape[0], seed=int(seed))
    show_local_data = bool(local_sample_images)
    fig = plt.figure(figsize=(16.0, 9.0), dpi=int(dpi), constrained_layout=False, facecolor=PAPER_BG)
    if show_local_data:
        grid = fig.add_gridspec(
            2,
            3,
            width_ratios=[1.06, 1.0, 0.88],
            height_ratios=[0.24, 1.0],
            left=0.045,
            right=0.985,
            top=0.855,
            bottom=0.12,
            wspace=0.22,
            hspace=0.32,
        )
        ax_local = fig.add_subplot(grid[0, :])
        ax_graph = fig.add_subplot(grid[1, 0])
        ax_consensus = fig.add_subplot(grid[1, 1])
        ax_metric = fig.add_subplot(grid[1, 2])
    else:
        grid = fig.add_gridspec(
            1,
            3,
            width_ratios=[1.06, 1.0, 0.88],
            left=0.045,
            right=0.985,
            top=0.855,
            bottom=0.12,
            wspace=0.22,
        )
        ax_local = None
        ax_graph = fig.add_subplot(grid[0, 0])
        ax_consensus = fig.add_subplot(grid[0, 1])
        ax_metric = fig.add_subplot(grid[0, 2])

    ax_graph.set_title("A  Decentralized network", loc="left", pad=10, color=INK, fontweight="semibold")
    ax_graph.set_xlim(0.0, 1.0)
    ax_graph.set_ylim(0.0, 1.0)
    ax_graph.set_aspect("equal")
    ax_graph.axis("off")

    edges = []
    directed = not np.allclose(cache.adjacency, cache.adjacency.T, atol=1e-12)
    if directed:
        for i in range(cache.adjacency.shape[0]):
            for j in np.flatnonzero(cache.adjacency[i] > 0.0):
                start = positions[int(j)]
                end = positions[int(i)]
                delta = end - start
                patch = FancyArrowPatch(
                    posA=start + 0.18 * delta,
                    posB=start + 0.82 * delta,
                    arrowstyle="->",
                    mutation_scale=13.0,
                    linewidth=1.8,
                    color="#9ca3af",
                    alpha=0.38,
                    zorder=1,
                )
                ax_graph.add_patch(patch)
                edges.append(patch)
    else:
        for i in range(cache.adjacency.shape[0]):
            for j in range(i + 1, cache.adjacency.shape[1]):
                if cache.adjacency[i, j] > 0.0:
                    (line,) = ax_graph.plot(
                        [positions[i, 0], positions[j, 0]],
                        [positions[i, 1], positions[j, 1]],
                        color="#9ca3af",
                        linewidth=1.8,
                        alpha=0.38,
                        zorder=1,
                    )
                    edges.append(line)

    ax_graph.scatter(positions[:, 0], positions[:, 1], s=120, color=INK, zorder=2)
    thumb_artists = []
    thumb_size = 0.18 if cache.adjacency.shape[0] <= 8 else 0.14
    for node_id, position in enumerate(positions):
        ax_thumb = ax_graph.inset_axes(
            [position[0] - thumb_size / 2.0, position[1] - thumb_size / 2.0, thumb_size, thumb_size],
            transform=ax_graph.transAxes,
            zorder=3,
        )
        image_artist = ax_thumb.imshow(frames[0].node_images[node_id], cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
        ax_thumb.set_xticks([])
        ax_thumb.set_yticks([])
        for spine in ax_thumb.spines.values():
            spine.set_edgecolor(INK)
            spine.set_linewidth(1.1)
        thumb_artists.append(image_artist)

    consensus_artist = ax_consensus.imshow(frames[0].consensus_image, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
    ax_consensus.set_title("B  WB consensus", loc="left", pad=10, color=INK, fontweight="semibold")
    ax_consensus.set_xticks([])
    ax_consensus.set_yticks([])
    for spine in ax_consensus.spines.values():
        spine.set_edgecolor(INK)
        spine.set_linewidth(1.2)

    if ax_local is not None and local_sample_images is not None:
        _draw_local_data_strip(ax_local, local_sample_images)

    objectives = cache.estimated_consensus_objectives
    rounds = np.arange(1, len(objectives) + 1)
    ax_metric.set_title("C  WB Objective", loc="left", pad=8, fontsize=18, color=INK, fontweight="semibold")
    ax_metric.set_xlabel("Round", fontsize=13)
    ax_metric.set_ylabel("WB Objective", fontsize=12, color=MUTED)
    ax_metric.tick_params(axis="both", labelsize=11, pad=3)
    if objectives.size:
        ax_metric.plot(rounds, objectives, color=LIGHT_EDGE, linewidth=2.0)
    ax_metric.set_xlim(0, max(1, len(objectives)))
    if objectives.size:
        _set_adaptive_objective_ylim(ax_metric, objectives)
    ax_metric.grid(True, color=GRID_LINE, linewidth=0.9, alpha=0.85)
    ax_metric.spines["top"].set_visible(False)
    ax_metric.spines["right"].set_visible(False)
    (metric_line,) = ax_metric.plot([], [], color=CONSENSUS_BLUE, linewidth=3.0)
    (metric_marker,) = ax_metric.plot([], [], "o", color=CONSENSUS_BLUE, markersize=7)

    title = fig.text(0.5, 0.965, "", ha="center", va="top", fontsize=22, fontweight="semibold")

    def update(frame_idx: int) -> list[Any]:
        frame = frames[int(frame_idx)]
        for artist, image in zip(thumb_artists, frame.node_images, strict=True):
            artist.set_data(image)
        consensus_artist.set_data(frame.consensus_image)
        if frame.completed_rounds > 0:
            x_values = rounds[: frame.completed_rounds]
            y_values = objectives[: frame.completed_rounds]
            metric_line.set_data(x_values, y_values)
            metric_marker.set_data([x_values[-1]], [y_values[-1]])
        else:
            metric_line.set_data([], [])
            metric_marker.set_data([], [])
        gossip_phase = frame.phase == "Neighbor gossip"
        for line in edges:
            line.set_alpha(0.88 if gossip_phase else 0.32)
            line.set_linewidth(3.0 if gossip_phase else 1.8)
            line.set_color(CONSENSUS_BLUE if gossip_phase else MUTED)
        if frame.round_number == 0:
            title.set_text("Shared ordered initialization")
        else:
            title.set_text(f"Round {frame.round_number}/{len(cache.rounds)}: {frame.phase}")
        return [*thumb_artists, consensus_artist, metric_line, metric_marker, *edges, title]

    gif_path = output_dir / f"decentralized_barycenter_{shape}.gif"
    pil_frames: list[Image.Image] = []
    for frame_idx in range(len(frames)):
        update(frame_idx)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        pil_frames.append(Image.fromarray(rgba).convert("RGB"))
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=max(1, int(round(1000.0 / max(1, int(fps))))),
        loop=0,
    )

    mp4_path: Path | None = None
    if write_mp4 and animation.writers.is_available("ffmpeg"):
        mp4_path = output_dir / f"decentralized_barycenter_{shape}.mp4"
        writer = animation.FFMpegWriter(fps=max(1, int(fps)), bitrate=1800)
        with writer.saving(fig, str(mp4_path), dpi=int(dpi)):
            for frame_idx in range(len(frames)):
                update(frame_idx)
                writer.grab_frame()

    plt.close(fig)
    return gif_path, mp4_path


def _save_final_png(
    *,
    final_consensus: np.ndarray,
    output_dir: Path,
    pixel_average: np.ndarray | None,
    local_sample_images: list[np.ndarray] | None,
    dpi: int,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_paper_style(plt)
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "final_consensus_estimate.png"
    show_local_data = bool(local_sample_images)
    if pixel_average is None and not show_local_data:
        fig, ax = plt.subplots(figsize=(6.0, 5.4), dpi=int(dpi), constrained_layout=True)
        _draw_image_panel(ax, final_consensus, "WB consensus")
    elif pixel_average is None and show_local_data and local_sample_images is not None:
        fig = plt.figure(figsize=(8.2, 8.4), dpi=int(dpi), constrained_layout=True, facecolor=PAPER_BG)
        grid = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.32])
        ax_consensus = fig.add_subplot(grid[0, 0])
        _draw_image_panel(ax_consensus, final_consensus, "WB consensus")
        ax_local = fig.add_subplot(grid[1, 0])
        _draw_local_data_strip(ax_local, local_sample_images)
    else:
        fig = plt.figure(
            figsize=(10.8, 7.0 if show_local_data else 4.8),
            dpi=int(dpi),
            constrained_layout=True,
            facecolor=PAPER_BG,
        )
        rows = 2 if show_local_data else 1
        grid = fig.add_gridspec(rows, 2, height_ratios=[1.0, 0.36] if show_local_data else None)
        ax_consensus = fig.add_subplot(grid[0, 0])
        _draw_image_panel(ax_consensus, final_consensus, "WB consensus")
        ax_compare = fig.add_subplot(grid[0, 1])
        _draw_image_panel(ax_compare, pixel_average, "Naive pixel average")
        if show_local_data and local_sample_images is not None:
            ax_local = fig.add_subplot(grid[1, :])
            _draw_local_data_strip(ax_local, local_sample_images)
    fig.savefig(png_path, dpi=int(dpi))
    plt.close(fig)
    return png_path


def _save_local_data_reference(
    *,
    sample_images: list[np.ndarray],
    output_dir: Path,
    dpi: int,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_paper_style(plt)
    local_dir = output_dir / "local_data"
    local_dir.mkdir(parents=True, exist_ok=True)
    if not sample_images:
        return local_dir

    for node_id, image in enumerate(sample_images):
        path = local_dir / f"client_{node_id:02d}.png"
        plt.imsave(path, image, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")

    count = len(sample_images)
    cols = min(4, count)
    rows = int(np.ceil(count / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.45 * rows), dpi=int(dpi), constrained_layout=True)
    axes_array = np.atleast_1d(axes).ravel()
    for node_id, ax in enumerate(axes_array):
        ax.axis("off")
        if node_id >= count:
            continue
        ax.imshow(sample_images[node_id], cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
        ax.set_title(f"Client {node_id}", fontsize=14, pad=5, color=INK, fontweight="semibold")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(INK)
            spine.set_linewidth(1.0)
    fig.suptitle("Local client data distributions", fontsize=18, fontweight="semibold", color=INK)
    fig.savefig(local_dir / "local_data_montage.png", dpi=int(dpi))
    plt.close(fig)
    return local_dir


def _consensus_support_history(cache: CachedSimulation) -> np.ndarray:
    initial = cache.initial_supports.mean(axis=0)
    if not cache.rounds:
        return initial[None, :, :]
    return np.stack([initial, *[item.consensus_support for item in cache.rounds]], axis=0)


def _save_topology_gallery_png(
    *,
    output_dir: Path,
    num_nodes: int,
    seed: int,
    active_topology: str,
    dpi: int,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_paper_style(plt)
    topology_dir = output_dir / "topology_animations"
    topology_dir.mkdir(parents=True, exist_ok=True)
    path = topology_dir / "topology_gallery.png"
    fig, ax = plt.subplots(figsize=(12.0, 2.02), dpi=int(dpi), constrained_layout=False, facecolor="white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.0, right=1.0, top=0.985, bottom=0.015)
    _draw_topology_gallery(
        ax,
        num_nodes=int(num_nodes),
        seed=int(seed),
        active_topology=str(active_topology).lower().strip().replace("_", "-"),
    )
    fig.savefig(path, dpi=int(dpi), facecolor="white", edgecolor="white")
    plt.close(fig)
    return path


def _build_topology_simulation_caches(
    *,
    dataset_measures: list[Any],
    primary_topology: str,
    primary_cache: CachedSimulation,
    num_nodes: int,
    num_support: int,
    seed: int,
    grid_shape: tuple[int, int] | None,
    shortcut_count: int | None,
    geometric_radius: float | None,
    rounds: int,
    gossip_steps: int,
    eta: float,
    solver: str,
    sinkhorn_reg: float,
) -> dict[str, CachedSimulation]:
    active_key = str(primary_topology).lower().strip().replace("_", "-")
    shared_initial_support = np.asarray(primary_cache.initial_supports[0], dtype=np.float64).copy()
    expected_initial_supports = np.repeat(shared_initial_support[None, :, :], repeats=int(num_nodes), axis=0)
    if not np.allclose(primary_cache.initial_supports, expected_initial_supports, atol=1e-12):
        raise RuntimeError("primary topology cache does not use a shared ordered initialization across nodes")

    caches: dict[str, CachedSimulation] = {}
    for topology in TOPOLOGY_ORDER:
        if topology == active_key:
            caches[topology] = primary_cache
            continue
        adjacency = _comparison_adjacency(
            topology,
            int(num_nodes),
            seed=int(seed),
            grid_shape=grid_shape,
            shortcut_count=shortcut_count,
            geometric_radius=geometric_radius,
        )
        caches[topology] = run_cached_interpolate_then_gossip(
            measures=dataset_measures,
            adjacency=adjacency,
            num_support=int(num_support),
            seed=int(seed),
            rounds=int(rounds),
            gossip_steps=int(gossip_steps),
            eta=float(eta),
            solver=str(solver),
            sinkhorn_reg=float(sinkhorn_reg),
            initial_support=shared_initial_support,
            topology=topology,
        )

    for topology, cache in caches.items():
        if not np.allclose(cache.initial_supports, expected_initial_supports, atol=1e-12):
            raise RuntimeError(f"{topology} topology cache does not reuse the shared ordered initialization")
    return caches


def _render_topology_comparison_figure(
    plt: Any,
    *,
    cache: CachedSimulation,
    topology: str,
    seed: int,
    image_size: int,
    bandwidth: float,
    dpi: int,
    rounds: int,
    network_objectives: np.ndarray,
    centralized_objectives: np.ndarray,
    phase: str,
    shown_round: int,
    completed: int,
    supports: np.ndarray,
    consensus_support: np.ndarray,
    gossip_alpha: float,
    include_round_title: bool,
) -> Any:
    is_gossip = float(gossip_alpha) > 0.0
    is_local = str(phase).startswith("Local interpolation")
    phase_color = CONSENSUS_BLUE if is_gossip else LOCAL_GOLD if is_local else MUTED
    fig = plt.figure(figsize=(10.6, 3.9), dpi=int(dpi), constrained_layout=False, facecolor=PAPER_BG)
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[0.94, 1.08, 1.12],
        left=0.032,
        right=0.982,
        top=0.800,
        bottom=0.135,
        wspace=0.105,
    )
    ax_graph = fig.add_subplot(grid[0, 0])
    _draw_network_snapshot(
        ax_graph,
        cache=cache,
        topology=topology,
        seed=int(seed),
        image_size=int(image_size),
        bandwidth=float(bandwidth),
        title=f"A  {TOPOLOGY_LABELS[topology]}",
        supports=supports,
        edge_color=CONSENSUS_BLUE if is_gossip else LIGHT_EDGE,
        title_color=INK,
        thumbnail_edge_color=LOCAL_GOLD if is_local else INK,
        thumbnail_edge_width=2.6 if is_local else 1.0,
    )
    ax_consensus = fig.add_subplot(grid[0, 1])
    box = ax_consensus.get_position()
    ax_consensus.set_position(
        [
            box.x0 + TOPOLOGY_CONSENSUS_PANEL_X_SHIFT,
            box.y0,
            box.width,
            box.height,
        ]
    )
    consensus_image = render_support_to_image(
        consensus_support,
        weights=cache.weights,
        image_size=int(image_size),
        bandwidth=float(bandwidth),
    )
    ax_consensus.imshow(consensus_image, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
    ax_consensus.set_title("B  WB consensus", loc="left", pad=5, fontsize=19, color=INK, fontweight="semibold")
    ax_consensus.set_xticks([])
    ax_consensus.set_yticks([])
    for spine in ax_consensus.spines.values():
        spine.set_edgecolor(INK)
        spine.set_linewidth(1.0)
    ax_objective = fig.add_subplot(grid[0, 2])
    _draw_objective_curve(
        ax_objective,
        network_objectives,
        title="C  WB Objective",
        completed_rounds=completed,
        centralized_objectives=centralized_objectives,
        residuals=cache.post_gossip_residuals,
        show_best_so_far=True,
    )
    if bool(include_round_title):
        title = "Shared barycenter initialization" if int(shown_round) == 0 else f"Round {shown_round}/{rounds}: {phase}"
        fig.suptitle(title, fontsize=25, fontweight="semibold", y=0.975, color=phase_color)
    return fig


def _save_topology_animation_gifs(
    *,
    dataset_measures: list[Any],
    centralized_objectives: np.ndarray,
    output_dir: Path,
    primary_topology: str,
    primary_cache: CachedSimulation,
    num_nodes: int,
    num_support: int,
    seed: int,
    grid_shape: tuple[int, int] | None,
    shortcut_count: int | None,
    geometric_radius: float | None,
    rounds: int,
    gossip_steps: int,
    eta: float,
    solver: str,
    sinkhorn_reg: float,
    image_size: int,
    bandwidth: float,
    dpi: int,
    fps: int,
) -> dict[str, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_paper_style(plt)
    animation_dir = output_dir / "topology_animations"
    animation_dir.mkdir(parents=True, exist_ok=True)
    caches = _build_topology_simulation_caches(
        dataset_measures=dataset_measures,
        primary_topology=primary_topology,
        primary_cache=primary_cache,
        num_nodes=int(num_nodes),
        num_support=int(num_support),
        seed=int(seed),
        grid_shape=grid_shape,
        shortcut_count=shortcut_count,
        geometric_radius=geometric_radius,
        rounds=int(rounds),
        gossip_steps=int(gossip_steps),
        eta=float(eta),
        solver=str(solver),
        sinkhorn_reg=float(sinkhorn_reg),
    )

    topology_animation_paths: dict[str, Path] = {}
    for topology in TOPOLOGY_ORDER:
        cache = caches[topology]
        network_objectives = _cache_decentralized_runner_objectives(
            cache,
            dataset_measures,
            solver=str(solver),
            sinkhorn_reg=float(sinkhorn_reg),
        )
        frames = []
        frame_durations: list[int] = []
        topology_fps = max(1, min(int(fps), TOPOLOGY_GIF_MAX_FPS))
        base_duration = max(1, int(round(1000.0 / topology_fps)))
        topo_path = animation_dir / f"{topology}.gif"
        for phase, shown_round, completed, supports, consensus_support, gossip_alpha, duration_multiplier in _single_topology_frame_states(cache):
            fig = _render_topology_comparison_figure(
                plt,
                cache=cache,
                topology=topology,
                seed=int(seed),
                image_size=int(image_size),
                bandwidth=float(bandwidth),
                dpi=int(dpi),
                rounds=int(rounds),
                network_objectives=network_objectives,
                centralized_objectives=centralized_objectives,
                phase=phase,
                shown_round=int(shown_round),
                completed=int(completed),
                supports=supports,
                consensus_support=consensus_support,
                gossip_alpha=float(gossip_alpha),
                include_round_title=True,
            )
            frames.append(_canvas_to_image(fig))
            frame_durations.append(base_duration * max(1, int(duration_multiplier)))
            plt.close(fig)
        if cache.rounds:
            final_state = cache.rounds[-1]
            final_supports = final_state.after_gossip
            final_consensus = final_state.consensus_support
            final_completed = len(cache.rounds)
            final_shown_round = len(cache.rounds)
        else:
            final_supports = cache.initial_supports
            final_consensus = cache.initial_supports.mean(axis=0)
            final_completed = 0
            final_shown_round = 0
        final_fig = _render_topology_comparison_figure(
            plt,
            cache=cache,
            topology=topology,
            seed=int(seed),
            image_size=int(image_size),
            bandwidth=float(bandwidth),
            dpi=int(dpi),
            rounds=int(rounds),
            network_objectives=network_objectives,
            centralized_objectives=centralized_objectives,
            phase="Neighbor gossip",
            shown_round=final_shown_round,
            completed=final_completed,
            supports=final_supports,
            consensus_support=final_consensus,
            gossip_alpha=0.0,
            include_round_title=False,
        )
        final_fig.savefig(animation_dir / f"{topology}_final.pdf", bbox_inches="tight", facecolor=PAPER_BG)
        plt.close(final_fig)
        _write_gif(
            topo_path,
            frames,
            fps=int(fps),
            end_hold_frames=max(8, 2 * topology_fps),
            frame_durations=frame_durations,
        )
        topology_animation_paths[topology] = topo_path
    return topology_animation_paths


def _save_consensus_timeline_png(
    *,
    cache: CachedSimulation,
    output_dir: Path,
    image_size: int,
    bandwidth: float,
    dpi: int,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_paper_style(plt)
    timeline_dir = output_dir / "timeline"
    timeline_dir.mkdir(parents=True, exist_ok=True)
    path = timeline_dir / "consensus_timeline.png"
    history = _consensus_support_history(cache)
    selected = np.unique(np.linspace(0, history.shape[0] - 1, min(6, history.shape[0]), dtype=int))
    fig, axes = plt.subplots(1, len(selected), figsize=(2.4 * len(selected), 2.7), dpi=int(dpi), constrained_layout=True)
    axes_array = np.atleast_1d(axes).ravel()
    for ax, idx in zip(axes_array, selected, strict=True):
        image = render_support_to_image(history[int(idx)], weights=cache.weights, image_size=int(image_size), bandwidth=float(bandwidth))
        ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
        ax.set_xticks([])
        ax.set_yticks([])
        label = "Init" if int(idx) == 0 else f"Round {int(idx)}"
        ax.set_title(label, fontsize=14, pad=5, color=INK, fontweight="semibold")
        for spine in ax.spines.values():
            spine.set_edgecolor(INK)
            spine.set_linewidth(1.0)
    fig.suptitle("WB consensus timeline", fontsize=18, fontweight="semibold", color=INK)
    fig.savefig(path, dpi=int(dpi))
    plt.close(fig)
    return path


def _save_barycentric_grid_gif(
    *,
    sample_images: list[np.ndarray],
    output_dir: Path,
    dpi: int,
    fps: int,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import ot

    _configure_paper_style(plt)
    reference_dir = output_dir / "fancy_wasserstein"
    reference_dir.mkdir(parents=True, exist_ok=True)
    path = reference_dir / "barycentric_grid.gif"
    if not sample_images:
        return path

    corners = [np.asarray(image, dtype=np.float64) for image in sample_images[:4]]
    while len(corners) < 4:
        corners.append(corners[-1].copy())
    max_size = max(corners[0].shape)
    stride = max(1, int(np.ceil(max_size / 80.0)))
    corners = [np.clip(image[::stride, ::stride], 0.0, None) for image in corners]
    normalized = []
    for image in corners:
        total = float(image.sum())
        normalized.append(image / total if total > 0.0 else np.full_like(image, 1.0 / float(image.size)))
    stack = np.stack(normalized, axis=0)

    grid_size = 5
    bary_images: list[np.ndarray] = []
    weights_grid: list[np.ndarray] = []
    for row in range(grid_size):
        v = row / float(grid_size - 1)
        for col in range(grid_size):
            u = col / float(grid_size - 1)
            weights = np.array([(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v], dtype=np.float64)
            weights_grid.append(weights)
            try:
                barycenter = ot.bregman.convolutional_barycenter2d(
                    stack,
                    reg=0.004,
                    weights=weights,
                    numItermax=350,
                    stopThr=1e-4,
                    warn=False,
                )
            except Exception:
                barycenter = np.tensordot(weights, stack, axes=(0, 0))
            barycenter = np.asarray(barycenter, dtype=np.float64)
            max_value = float(barycenter.max())
            bary_images.append(barycenter / max_value if max_value > 0.0 else barycenter)

    frames = []
    for active_idx in range(len(bary_images)):
        fig, axes = plt.subplots(grid_size, grid_size, figsize=(7.8, 7.8), dpi=int(dpi), constrained_layout=True)
        axes_array = np.asarray(axes).reshape(grid_size, grid_size)
        for idx, ax in enumerate(axes_array.ravel()):
            ax.imshow(bary_images[idx], cmap="magma", vmin=0.0, vmax=1.0, origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.8)
                spine.set_edgecolor(INK)
            if idx == active_idx:
                for spine in ax.spines.values():
                    spine.set_linewidth(2.4)
                    spine.set_edgecolor(CONSENSUS_BLUE)
        weights = weights_grid[active_idx]
        fig.suptitle(
            f"Barycentric grid  weights=({weights[0]:.2f}, {weights[1]:.2f}, {weights[2]:.2f}, {weights[3]:.2f})",
            fontsize=17,
            fontweight="semibold",
            color=INK,
        )
        frames.append(_canvas_to_image(fig))
        plt.close(fig)
    _write_gif(path, frames, fps=max(1, min(int(fps), 4)))
    return path


def _save_displacement_morph_gif(
    *,
    measures: list[Any],
    output_dir: Path,
    image_size: int,
    bandwidth: float,
    dpi: int,
    fps: int,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import ot

    _configure_paper_style(plt)
    fancy_dir = output_dir / "fancy_wasserstein"
    fancy_dir.mkdir(parents=True, exist_ok=True)
    path = fancy_dir / "displacement_morph.gif"
    if len(measures) < 2:
        return path

    source = np.asarray(measures[0].support, dtype=np.float64)
    target = np.asarray(measures[len(measures) // 2].support, dtype=np.float64)
    source_weights = np.asarray(measures[0].weights, dtype=np.float64)
    target_weights = np.asarray(measures[len(measures) // 2].weights, dtype=np.float64)
    cost = ot.dist(source, target, metric="sqeuclidean")
    plan = np.asarray(ot.emd(source_weights, target_weights, cost), dtype=np.float64)
    probabilities = np.clip(plan.ravel(), 0.0, None)
    total = float(probabilities.sum())
    if total <= 0.0:
        probabilities = np.full(plan.size, 1.0 / float(plan.size), dtype=np.float64)
    else:
        probabilities = probabilities / total

    rng = np.random.default_rng(1729)
    pair_count = min(640, max(128, int(source.shape[0])))
    flat_indices = rng.choice(plan.size, size=pair_count, replace=True, p=probabilities)
    source_idx, target_idx = np.unravel_index(flat_indices, plan.shape)
    source_image = render_support_to_image(source, weights=source_weights, image_size=int(image_size), bandwidth=float(bandwidth))
    target_image = render_support_to_image(target, weights=target_weights, image_size=int(image_size), bandwidth=float(bandwidth))

    frames = []
    for t in np.linspace(0.0, 1.0, 17):
        support = (1.0 - float(t)) * source[source_idx] + float(t) * target[target_idx]
        weights = np.full(pair_count, 1.0 / float(pair_count), dtype=np.float64)
        morph_image = render_support_to_image(
            support,
            weights=weights,
            image_size=int(image_size),
            bandwidth=float(bandwidth),
        )
        fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.55), dpi=int(dpi), constrained_layout=True, facecolor=PAPER_BG)
        _draw_image_panel(axes[0], source_image, "Source")
        _draw_image_panel(axes[1], morph_image, f"Displacement interpolation  t={t:.2f}")
        _draw_image_panel(axes[2], target_image, "Target")
        fig.suptitle("OT displacement morph", fontsize=18, fontweight="semibold", color=INK)
        frames.append(_canvas_to_image(fig))
        plt.close(fig)
    _write_gif(path, frames, fps=max(1, min(int(fps), 6)))
    return path


def _save_free_support_particles_gif(
    *,
    cache: CachedSimulation,
    output_dir: Path,
    image_size: int,
    bandwidth: float,
    dpi: int,
    fps: int,
    max_particles: int = 96,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_paper_style(plt)
    fancy_dir = output_dir / "fancy_wasserstein"
    fancy_dir.mkdir(parents=True, exist_ok=True)
    path = fancy_dir / "free_support_particles.gif"
    history = _consensus_support_history(cache)
    selected = np.unique(np.linspace(0, history.shape[1] - 1, min(int(max_particles), history.shape[1]), dtype=int))
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(selected)))

    frames = []
    for idx, support in enumerate(history):
        image = render_support_to_image(support, weights=cache.weights, image_size=int(image_size), bandwidth=float(bandwidth))
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.15), dpi=int(dpi), constrained_layout=False, facecolor=PAPER_BG)
        fig.subplots_adjust(left=0.045, right=0.985, bottom=0.065, top=0.815, wspace=0.14)
        _draw_image_panel(axes[0], image, "Splat density", title_loc="center")
        axes[1].imshow(image, cmap="gray", vmin=0.0, vmax=1.0, origin="lower", extent=DEFAULT_IMAGE_EXTENT, alpha=0.38)
        axes[1].scatter(
            support[selected, 0],
            support[selected, 1],
            s=16,
            c=colors,
            edgecolors="white",
            linewidths=0.25,
            alpha=0.92,
        )
        axes[1].set_title("Free-support particles", loc="center", pad=10, color=INK, fontweight="semibold")
        axes[1].set_xlim(DEFAULT_IMAGE_EXTENT[0], DEFAULT_IMAGE_EXTENT[1])
        axes[1].set_ylim(DEFAULT_IMAGE_EXTENT[2], DEFAULT_IMAGE_EXTENT[3])
        axes[1].set_aspect("equal")
        axes[1].set_xticks([])
        axes[1].set_yticks([])
        for spine in axes[1].spines.values():
            spine.set_edgecolor(INK)
            spine.set_linewidth(1.2)
        label = "initial shared support" if idx == 0 else f"round {idx}"
        fig.suptitle(
            f"Index-consistent free-support evolution: {label}",
            fontsize=15,
            fontweight="semibold",
            y=0.965,
            color=INK,
        )
        frames.append(_canvas_to_image(fig))
        plt.close(fig)
    _write_gif(path, frames, fps=max(1, min(int(fps), 5)))
    return path


def _save_fancy_wasserstein_gifs(
    *,
    measures: list[Any],
    sample_images: list[np.ndarray],
    cache: CachedSimulation,
    output_dir: Path,
    image_size: int,
    bandwidth: float,
    dpi: int,
    fps: int,
) -> dict[str, Path]:
    return {
        "free_support_particles": _save_free_support_particles_gif(
            cache=cache,
            output_dir=output_dir,
            image_size=image_size,
            bandwidth=bandwidth,
            dpi=dpi,
            fps=fps,
        ),
    }


def _save_trajectory_png(
    *,
    cache: CachedSimulation,
    output_dir: Path,
    image_size: int,
    bandwidth: float,
    dpi: int,
    max_paths: int = 32,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_paper_style(plt)
    trajectory_dir = output_dir / "trajectory"
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    path = trajectory_dir / "support_trajectories.png"
    history = _consensus_support_history(cache)
    final_image = render_support_to_image(history[-1], weights=cache.weights, image_size=int(image_size), bandwidth=float(bandwidth))
    support_count = history.shape[1]
    selected = np.unique(np.linspace(0, support_count - 1, min(int(max_paths), support_count), dtype=int))

    fig, ax = plt.subplots(figsize=(6.0, 5.6), dpi=int(dpi), constrained_layout=True, facecolor=PAPER_BG)
    ax.imshow(final_image, cmap="gray", vmin=0.0, vmax=1.0, origin="lower", extent=DEFAULT_IMAGE_EXTENT)
    colors = plt.cm.viridis(np.linspace(0.12, 0.88, len(selected)))
    for color, atom_idx in zip(colors, selected, strict=True):
        path_points = history[:, int(atom_idx), :]
        ax.plot(path_points[:, 0], path_points[:, 1], color=color, linewidth=1.15, alpha=0.62)
        ax.scatter(path_points[-1, 0], path_points[-1, 1], s=9, color=color, alpha=0.92)
    ax.set_title("Index-consistent support trajectories", loc="left", pad=8, color=INK, fontweight="semibold")
    ax.set_xlim(DEFAULT_IMAGE_EXTENT[0], DEFAULT_IMAGE_EXTENT[1])
    ax.set_ylim(DEFAULT_IMAGE_EXTENT[2], DEFAULT_IMAGE_EXTENT[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(INK)
        spine.set_linewidth(1.1)
    fig.savefig(path, dpi=int(dpi))
    plt.close(fig)
    return path


def _save_metrics(
    *,
    output_dir: Path,
    config: dict[str, Any],
    cache: CachedSimulation,
    network_consensus_objectives: np.ndarray,
    centralized_reference_objectives: np.ndarray,
    gif_path: Path | None,
    mp4_path: Path | None,
    png_path: Path,
    local_data_dir: Path | None,
    topology_gallery_path: Path | None,
    topology_animation_paths: dict[str, Path] | None,
    fancy_wasserstein_paths: dict[str, Path] | None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    network_objectives = np.asarray(network_consensus_objectives, dtype=np.float64)
    centralized_objectives = np.asarray(centralized_reference_objectives, dtype=np.float64)
    edges = [
        [int(i), int(j)]
        for i in range(cache.adjacency.shape[0])
        for j in range(i + 1, cache.adjacency.shape[1])
        if cache.adjacency[i, j] > 0.0
    ]
    payload: dict[str, Any] = {
        "config": config,
        "topology_animation_metric": "wb_objective",
        "topology_animation_metric_solver": str(config.get("solver", "emd")),
        "topology_animation_y_axis": "WB Objective",
        "topology_animation_curve_policy": "blue decentralized curve shows best-so-far post-gossip runner objective",
        "centralized_curve_note": (
            "Topology animations plot the WB objective on the same axis. The centralized curve is the raw "
            "free-support WB reference trajectory; the emphasized decentralized curve is the best-so-far "
            "post-gossip objective produced from the project InterpolateThenGossip runner state."
        ),
        "support_identity_note": (
            "Consensus supports are computed by index-wise averaging only because all nodes share "
            "the same ordered initialization and preserve atom identity through local interpolation and gossip."
        ),
        "estimated_consensus_barycenter_objectives": network_objectives.tolist(),
        "centralized_reference_ot_objectives": centralized_objectives.tolist(),
        "final_estimated_consensus_barycenter_objective": (
            float(network_objectives[-1]) if network_objectives.size else None
        ),
        "post_gossip_support_space_consensus_residuals": cache.post_gossip_residuals.tolist(),
        "final_post_gossip_residual": float(cache.post_gossip_residuals[-1]) if cache.post_gossip_residuals.size else None,
        "edges": edges,
        "outputs": {
            "gif": (
                str(gif_path.relative_to(PROJECT_ROOT))
                if gif_path is not None and gif_path.is_relative_to(PROJECT_ROOT)
                else (str(gif_path) if gif_path is not None else None)
            ),
            "mp4": str(mp4_path.relative_to(PROJECT_ROOT)) if mp4_path and mp4_path.is_relative_to(PROJECT_ROOT) else (str(mp4_path) if mp4_path else None),
            "png": str(png_path.relative_to(PROJECT_ROOT)) if png_path.is_relative_to(PROJECT_ROOT) else str(png_path),
            "local_data": (
                str(local_data_dir.relative_to(PROJECT_ROOT))
                if local_data_dir is not None and local_data_dir.is_relative_to(PROJECT_ROOT)
                else (str(local_data_dir) if local_data_dir is not None else None)
            ),
            "topology_gallery": (
                str(topology_gallery_path.relative_to(PROJECT_ROOT))
                if topology_gallery_path is not None and topology_gallery_path.is_relative_to(PROJECT_ROOT)
                else (str(topology_gallery_path) if topology_gallery_path is not None else None)
            ),
            "topology_animations": {
                name: str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)
                for name, path in sorted((topology_animation_paths or {}).items())
            },
            "fancy_wasserstein": {
                name: str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)
                for name, path in sorted((fancy_wasserstein_paths or {}).items())
            },
        },
    }
    metrics_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return metrics_path


def main() -> None:
    args = build_parser().parse_args()
    num_support = _resolve_num_support(args.shape, args.num_support)
    local_measure_size = _resolve_local_measure_size(args.shape, num_support, args.local_measure_size)
    rounds = _resolve_rounds(args.shape, args.rounds)
    eta, gossip_steps, sinkhorn_reg = _resolve_dynamics(args.shape, args.eta, args.gossip_steps, args.sinkhorn_reg)
    bandwidth = default_splat_bandwidth(args.shape) if args.bandwidth is None else float(args.bandwidth)
    topology_key = str(args.topology).lower().strip().replace("_", "-")
    grid_shape = tuple(args.grid_shape) if args.grid_shape is not None else (_factor_grid_shape(args.num_nodes) if topology_key == "grid" else None)
    output_dir = args.output_dir
    topology_dpi = max(int(args.dpi), int(round(float(args.dpi) * TOPOLOGY_EXPORT_DPI_SCALE)))
    topology_image_size = max(
        int(args.image_size),
        int(round(float(args.image_size) * TOPOLOGY_EXPORT_IMAGE_SCALE)),
    )

    dataset = make_shape_dataset(
        shape=args.shape,
        num_nodes=args.num_nodes,
        local_measure_size=local_measure_size,
        seed=args.seed,
        image_size=args.image_size,
        bandwidth=bandwidth,
    )
    adjacency = build_demo_adjacency(
        args.num_nodes,
        args.topology,
        seed=args.seed,
        grid_shape=grid_shape,
        shortcut_count=args.shortcut_count,
        geometric_radius=args.geometric_radius,
    )
    cache = run_cached_interpolate_then_gossip(
        measures=dataset.measures,
        adjacency=adjacency,
        num_support=num_support,
        seed=args.seed,
        rounds=rounds,
        gossip_steps=gossip_steps,
        eta=eta,
        solver=args.solver,
        sinkhorn_reg=sinkhorn_reg,
        topology=args.topology,
    )
    metric_solver = str(args.solver)
    centralized_history = _run_centralized_reference_history(
        dataset.measures,
        cache.initial_supports[0],
        cache.weights,
        rounds=max(int(rounds), 24),
    )
    centralized_reference_objectives = _centralized_reference_objectives(
        dataset.measures,
        cache.weights,
        centralized_history,
        total_rounds=int(rounds),
        solver=metric_solver,
        sinkhorn_reg=float(sinkhorn_reg),
    )
    network_consensus_objectives = _cache_consensus_objectives(
        cache,
        dataset.measures,
        solver=metric_solver,
        sinkhorn_reg=float(sinkhorn_reg),
    )
    frames = _render_frames(cache, image_size=args.image_size, bandwidth=bandwidth)
    show_local_data = bool(args.show_local_data and not args.hide_local_data)
    local_sample_images = dataset.sample_images if show_local_data else None
    gif_path: Path | None = None
    mp4_path: Path | None = None
    if not args.skip_main_animation:
        gif_path, mp4_path = _save_animation(
            cache=cache,
            frames=frames,
            local_sample_images=local_sample_images,
            output_dir=output_dir,
            shape=args.shape,
            topology=args.topology,
            seed=args.seed,
            fps=args.fps,
            dpi=args.dpi,
            write_mp4=not args.skip_mp4,
        )
    else:
        stale_gif = output_dir / f"decentralized_barycenter_{args.shape}.gif"
        stale_mp4 = output_dir / f"decentralized_barycenter_{args.shape}.mp4"
        for stale_path in (stale_gif, stale_mp4):
            if stale_path.exists():
                stale_path.unlink()
    final_consensus_image = frames[-1].consensus_image
    pixel_average = (
        naive_pixel_average(dataset.measures, image_size=args.image_size, bandwidth=bandwidth)
        if args.include_pixel_average
        else None
    )
    png_path = _save_final_png(
        final_consensus=final_consensus_image,
        output_dir=output_dir,
        pixel_average=pixel_average,
        local_sample_images=local_sample_images,
        dpi=args.dpi,
    )
    local_data_dir = _save_local_data_reference(
        sample_images=dataset.sample_images,
        output_dir=output_dir,
        dpi=args.dpi,
    )
    topology_gallery_path = _save_topology_gallery_png(
        output_dir=output_dir,
        num_nodes=args.num_nodes,
        seed=args.seed,
        active_topology=args.topology,
        dpi=topology_dpi,
    )
    topology_animation_paths = _save_topology_animation_gifs(
        dataset_measures=dataset.measures,
        centralized_objectives=centralized_reference_objectives,
        output_dir=output_dir,
        primary_topology=args.topology,
        primary_cache=cache,
        num_nodes=args.num_nodes,
        num_support=num_support,
        seed=args.seed,
        grid_shape=grid_shape,
        shortcut_count=args.shortcut_count,
        geometric_radius=args.geometric_radius,
        rounds=rounds,
        gossip_steps=gossip_steps,
        eta=eta,
        solver=args.solver,
        sinkhorn_reg=sinkhorn_reg,
        image_size=topology_image_size,
        bandwidth=bandwidth,
        dpi=topology_dpi,
        fps=args.fps,
    )
    fancy_wasserstein_paths = _save_fancy_wasserstein_gifs(
        measures=dataset.measures,
        sample_images=dataset.sample_images,
        cache=cache,
        output_dir=output_dir,
        image_size=args.image_size,
        bandwidth=bandwidth,
        dpi=args.dpi,
        fps=args.fps,
    )
    config: dict[str, Any] = {
        "seed": int(args.seed),
        "shape": args.shape,
        "num_nodes": int(args.num_nodes),
        "num_support": int(num_support),
        "local_measure_size": int(local_measure_size),
        "rounds": int(rounds),
        "topology": args.topology,
        "gossip_steps": int(gossip_steps),
        "eta": float(eta),
        "solver": args.solver,
        "sinkhorn_reg": float(sinkhorn_reg),
        "bandwidth": float(bandwidth),
        "dpi": int(args.dpi),
        "image_size": int(args.image_size),
        "topology_animation_dpi": int(topology_dpi),
        "topology_animation_image_size": int(topology_image_size),
        "uniform_atom_weights": True,
        "show_local_data": show_local_data,
    }
    metrics_path = _save_metrics(
        output_dir=output_dir,
        config=config,
        cache=cache,
        network_consensus_objectives=network_consensus_objectives,
        centralized_reference_objectives=centralized_reference_objectives,
        gif_path=gif_path,
        mp4_path=mp4_path,
        png_path=png_path,
        local_data_dir=local_data_dir,
        topology_gallery_path=topology_gallery_path,
        topology_animation_paths=topology_animation_paths,
        fancy_wasserstein_paths=fancy_wasserstein_paths,
    )
    summary = {
        "gif": str(gif_path) if gif_path is not None else None,
        "fancy_wasserstein": {name: str(path) for name, path in sorted(fancy_wasserstein_paths.items())},
        "local_data": str(local_data_dir),
        "mp4": str(mp4_path) if mp4_path else None,
        "png": str(png_path),
        "topology_animations": {name: str(path) for name, path in sorted(topology_animation_paths.items())},
        "topology_gallery": str(topology_gallery_path),
        "metrics": str(metrics_path),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
