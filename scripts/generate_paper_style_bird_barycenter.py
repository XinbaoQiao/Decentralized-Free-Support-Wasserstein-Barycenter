from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sys
from typing import Any
import urllib.request

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import ot
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.distributions import DiscreteMeasure  # noqa: E402
from decentralized_wb.metrics import estimated_consensus_barycenter_objective  # noqa: E402
from decentralized_wb.visualization import (  # noqa: E402
    build_demo_adjacency,
    run_cached_interpolate_then_gossip,
)


DEFAULT_SEED = 42
DEFAULT_NUM_CLIENTS = 4
DEFAULT_NUM_SUPPORT = 1000
DEFAULT_ROUNDS = 18
DEFAULT_GOSSIP_STEPS = 3
DEFAULT_ETA = 0.9
DEFAULT_TOPOLOGY = "ring"
DEFAULT_SOLVER = "emd"
DEFAULT_SINKHORN_REG = 0.04
DEFAULT_BIRD_STRIDE = 20
DEFAULT_DPI = 240
DEFAULT_FPS = 6
PAPER_URL = "https://proceedings.mlr.press/v267/adamo25a.html"
SOURCE_URL = "https://github.com/DavideAdamo98/procrustes_wasserstein_barycenters"
PAPER_SOURCE_COMMIT = "e0a6e400cbb9b8c5e6668bdd12c02ba2c1f2fa73"
PAPER_BIRD_IMAGE_URL = (
    "https://raw.githubusercontent.com/DavideAdamo98/procrustes_wasserstein_barycenters/"
    f"{PAPER_SOURCE_COMMIT}/data/bird.png"
)
TOPOLOGY_ORDER = ["fully-connected", "ring", "grid", "star", "exponential", "random-geometric"]
TOPOLOGY_LABELS = {
    "fully-connected": "Fully-connected",
    "ring": "Ring",
    "grid": "Grid",
    "star": "Star",
    "exponential": "Exponential",
    "random-geometric": "Random Geometric",
}
BIRD_PALETTE = {
    "ink": "#111827",
    "muted": "#475569",
    "edge": "#cbd5e1",
    "blue": "#2563eb",
    "orange": "#f59e0b",
    "paper": "#f7f7f4",
}
WB_OBJECTIVE_DEFINITION = (
    "Topology animations plot the raw Wasserstein barycenter objective for the displayed consensus estimate: "
    "F(X_bar_r) = average_i W_2^2(X_bar_r, mu_i), computed as the average OT cost from the consensus "
    "support to all local point-cloud measures."
)


@dataclass(frozen=True)
class BirdDataset:
    measures: list[DiscreteMeasure]
    colors: list[np.ndarray]
    posed_supports: list[np.ndarray]
    posed_colors: list[np.ndarray]
    view_angles: list[tuple[float, float, float]]
    pivot_support: np.ndarray
    pivot_color: np.ndarray
    source: str
    dimension: int
    observation_model: str


@dataclass(frozen=True)
class CentralizedHistory:
    supports: list[np.ndarray]
    objectives: np.ndarray


def _relative_path(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def _uniform_weights(count: int) -> np.ndarray:
    return np.full(int(count), 1.0 / float(count), dtype=np.float64)


def _validated_image_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"bird image not found: {resolved}")
    with Image.open(resolved) as image:
        image.verify()
    return resolved


def resolve_bird_image_path(
    *,
    bird_image: Path | None,
    paper_code_root: Path | None,
    output_dir: Path,
    bird_source: str,
    allow_download: bool,
) -> tuple[Path | None, str | None]:
    """Resolve the paper bird silhouette without committing the external dataset."""

    source_key = str(bird_source).lower().strip()
    if source_key == "procedural":
        return None, "procedural_bird_fallback"

    candidates: list[tuple[Path, str]] = []
    if bird_image is not None:
        candidates.append((bird_image, "paper_bird_image:provided"))
    if paper_code_root is not None:
        candidates.append((paper_code_root.expanduser() / "data" / "bird.png", "paper_bird_image:paper_code_root"))

    cache_path = output_dir / "reference_data" / "paper_bird.png"
    candidates.append((cache_path, "paper_bird_image:cached"))

    for path, label in candidates:
        try:
            return _validated_image_path(path), label
        except FileNotFoundError:
            continue

    if allow_download:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(".tmp")
        try:
            with urllib.request.urlopen(PAPER_BIRD_IMAGE_URL, timeout=20) as response:
                tmp_path.write_bytes(response.read())
            _validated_image_path(tmp_path)
            tmp_path.replace(cache_path)
            return _validated_image_path(cache_path), "paper_bird_image:downloaded"
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            if source_key == "paper":
                raise RuntimeError(f"failed to download paper bird image from {PAPER_BIRD_IMAGE_URL}") from exc
            print(f"warning: falling back to procedural bird silhouette after paper image lookup failed: {exc}", file=sys.stderr)

    if source_key == "paper":
        raise FileNotFoundError(
            "paper bird image requested but not found; pass --bird-image, --paper-code-root, "
            "or allow the script to download the pinned paper asset"
        )
    return None, "procedural_bird_fallback"


def normalize_points(points: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64).copy()
    values -= values.mean(axis=0, keepdims=True)
    radius = np.sqrt(np.sum(np.square(values), axis=1)).max()
    return values / max(float(radius), 1e-12)


def lift_bird_to_3d(points: np.ndarray) -> np.ndarray:
    values = normalize_points(points)
    x = values[:, 0]
    y = values[:, 1]
    wing = 0.22 * np.exp(-0.5 * (np.square((x + 0.02) / 0.42) + np.square((y - 0.10) / 0.28)))
    body = 0.12 * np.exp(-0.5 * (np.square((x + 0.05) / 0.70) + np.square((y + 0.04) / 0.42)))
    tail = 0.07 * np.exp(-0.5 * (np.square((x + 0.74) / 0.22) + np.square((y + 0.02) / 0.22)))
    z = wing + body + tail
    z -= float(z.mean())
    return normalize_points(np.column_stack([x, y, z]))


def _rotation_matrix_2d(angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.asarray([[c, -s], [s, c]], dtype=np.float64)


def _rotation_matrix_x(angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.asarray([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rotation_matrix_y(angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rotation_matrix_z(angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rotation_matrix_3d(axial_angle: float, tilt_angle: float) -> np.ndarray:
    return _rotation_matrix_z(axial_angle) @ _rotation_matrix_y(tilt_angle)


def _paper_figure1_second_pose(points: np.ndarray) -> np.ndarray:
    """Approximate the tilted second bird pose from Figure 1 top row of the paper."""

    values = normalize_points(points)
    values = values.copy()
    values[:, 0] *= -1.0
    shear = np.asarray([[1.0, 0.14], [0.0, 1.0]], dtype=np.float64)
    rotation = _rotation_matrix_2d(np.deg2rad(32.0))
    posed = values @ shear.T @ rotation.T
    posed[:, 1] += 0.04 * np.square(values[:, 0])
    return normalize_points(posed)


def _paper_figure1_second_pose_mask(
    points: np.ndarray,
    *,
    rng: np.random.Generator,
    partial_views: bool,
) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.shape[0] == 0:
        return np.asarray([], dtype=bool)
    if not bool(partial_views):
        return np.ones(values.shape[0], dtype=bool)
    keep_probability = 0.92 + 0.05 * (values[:, 0] > np.quantile(values[:, 0], 0.62))
    keep = rng.uniform(0.0, 1.0, size=values.shape[0]) < np.clip(keep_probability, 0.88, 0.98)
    minimum_count = max(24, int(round(0.86 * values.shape[0])))
    if int(keep.sum()) < minimum_count:
        keep[np.argsort(values[:, 0])[-minimum_count:]] = True
    return keep


def _camera_view_angles(client_idx: int, num_clients: int) -> tuple[float, float, float]:
    if int(num_clients) <= 1:
        return 0.0, 0.0, 0.0
    centered = -1.0 + 2.0 * float(client_idx) / max(1.0, float(num_clients - 1))
    phase = 2.0 * np.pi * float(client_idx) / max(1.0, float(num_clients))
    yaw = 0.48 * centered
    pitch = 0.15 * np.sin(phase + 0.45)
    roll = 0.09 * np.sin(phase - 0.20)
    return float(yaw), float(pitch), float(roll)


def _bird_view_observation(
    latent_points_3d: np.ndarray,
    *,
    client_idx: int,
    num_clients: int,
    dimension: int,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Project the same latent 3D bird from a client-specific camera view."""

    yaw, pitch, roll = _camera_view_angles(int(client_idx), int(num_clients))
    rotation = _rotation_matrix_z(roll) @ _rotation_matrix_x(pitch) @ _rotation_matrix_y(yaw)
    rotated = np.asarray(latent_points_3d, dtype=np.float64) @ rotation.T
    depth = rotated[:, 2].copy()
    if int(dimension) == 3:
        return normalize_points(rotated), depth, (yaw, pitch, roll)

    camera_distance = 3.15
    perspective = camera_distance / np.maximum(camera_distance - 0.45 * depth, 1.0)
    projected = np.column_stack(
        [
            rotated[:, 0] * perspective,
            (rotated[:, 1] + 0.18 * depth) * perspective,
        ]
    )
    return normalize_points(projected), depth, (yaw, pitch, roll)


def _view_visibility_mask(depth: np.ndarray, *, rng: np.random.Generator, client_idx: int) -> np.ndarray:
    """Keep mostly front-facing points while preserving a readable bird silhouette."""

    values = np.asarray(depth, dtype=np.float64)
    if values.size == 0:
        return np.asarray([], dtype=bool)
    depth_norm = (values - float(values.min())) / max(float(values.max() - values.min()), 1e-12)
    phase = 0.7 * float(client_idx)
    keep_probability = 0.91 + 0.07 * depth_norm + 0.018 * np.sin(5.0 * depth_norm + phase)
    mask = rng.uniform(0.0, 1.0, size=values.shape[0]) < np.clip(keep_probability, 0.84, 0.995)
    minimum_count = max(12, int(round(0.90 * values.shape[0])))
    if int(mask.sum()) < minimum_count:
        front_order = np.argsort(values)[::-1]
        mask[front_order[:minimum_count]] = True
    return mask


def _partial_view_visibility_mask(
    projected_points: np.ndarray,
    depth: np.ndarray,
    *,
    rng: np.random.Generator,
    client_idx: int,
    source: str,
) -> np.ndarray:
    """Select a client-specific partial view while keeping enough overlap for WB."""

    points = np.asarray(projected_points, dtype=np.float64)
    values = np.asarray(depth, dtype=np.float64)
    if points.shape[0] == 0:
        return np.asarray([], dtype=bool)
    if not str(source).startswith("paper_bird_image"):
        keep = rng.uniform(0.0, 1.0, size=points.shape[0]) < 0.965
        minimum_count = max(12, int(round(0.93 * points.shape[0])))
        if int(keep.sum()) < minimum_count:
            keep[np.argsort(points[:, 0])[:minimum_count]] = True
        return keep

    centered = points - points.mean(axis=0, keepdims=True)
    scale = np.max(np.abs(centered), axis=0)
    scale[scale < 1e-12] = 1.0
    normalized = centered / scale
    depth_norm = (values - float(values.min())) / max(float(values.max() - values.min()), 1e-12)
    view_specs = [
        (0.94, np.asarray([0.15, 0.02], dtype=np.float64), 0.62),
        (0.78, np.asarray([-0.42, 0.18], dtype=np.float64), 0.78),
        (0.68, np.asarray([0.46, -0.14], dtype=np.float64), 0.86),
        (0.58, np.asarray([0.10, 0.72], dtype=np.float64), 0.94),
    ]
    keep_fraction, direction, depth_weight = view_specs[int(client_idx) % len(view_specs)]
    direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
    angular_score = normalized @ direction
    score = angular_score + float(depth_weight) * (depth_norm - 0.5)
    score += rng.normal(0.0, 0.035, size=points.shape[0])
    keep_count = int(round(float(keep_fraction) * points.shape[0]))
    keep_count = int(np.clip(keep_count, max(24, int(round(0.50 * points.shape[0]))), points.shape[0]))
    threshold_indices = np.argsort(score)[-keep_count:]
    mask = np.zeros(points.shape[0], dtype=bool)
    mask[threshold_indices] = True
    return mask


def _procedural_bird_mask(size: int = 76) -> np.ndarray:
    grid = np.linspace(-1.45, 1.45, int(size), dtype=np.float64)
    xx, yy = np.meshgrid(grid, grid)
    body = np.square((xx + 0.10) / 0.78) + np.square((yy + 0.06) / 0.43) <= 1.0
    chest = np.square((xx - 0.18) / 0.56) + np.square((yy + 0.10) / 0.36) <= 1.0
    head = np.square((xx - 0.72) / 0.25) + np.square((yy - 0.16) / 0.23) <= 1.0
    neck = np.square((xx - 0.48) / 0.25) + np.square((yy - 0.03) / 0.24) <= 1.0
    beak = (xx > 0.90) & (xx < 1.28) & (np.abs(yy - 0.14) < 0.36 * (1.28 - xx))
    wing_upper = ((xx + 0.10) > -0.48) & ((xx + 0.10) < 0.42) & (yy > -0.04) & (yy < 0.78 - 0.78 * np.abs(xx + 0.03))
    wing_lower = np.square((xx + 0.05) / 0.42) + np.square((yy - 0.11) / 0.24) <= 1.0
    tail_1 = (xx < -0.72) & (xx > -1.22) & (yy < 0.34) & (yy > -0.03) & (yy < 0.82 * (xx + 1.22) + 0.02)
    tail_2 = (xx < -0.70) & (xx > -1.24) & (yy < 0.08) & (yy > -0.34) & (yy > -0.76 * (xx + 1.24) - 0.34)
    leg_left = (np.abs(xx - 0.08) < 0.030) & (yy < -0.43) & (yy > -0.76)
    leg_right = (np.abs(xx - 0.30) < 0.030) & (yy < -0.42) & (yy > -0.73)
    feet = (
        ((yy > -0.80) & (yy < -0.74) & (xx > 0.00) & (xx < 0.20))
        | ((yy > -0.76) & (yy < -0.70) & (xx > 0.22) & (xx < 0.43))
    )
    eye_hole = np.square((xx - 0.76) / 0.035) + np.square((yy - 0.22) / 0.035) <= 1.0
    silhouette = body | chest | head | neck | beak | wing_upper | wing_lower | tail_1 | tail_2 | leg_left | leg_right | feet
    return silhouette & ~eye_hole


def load_bird_pivot(
    *,
    bird_image: Path | None,
    stride: int,
    threshold: float,
    source_label: str | None = None,
) -> tuple[np.ndarray, str]:
    if bird_image is not None:
        path = _validated_image_path(bird_image)
        image = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float64) / 255.0
        channel = image[:: max(1, int(stride)), :: max(1, int(stride)), 2]
        mask = channel <= float(threshold)
        if int(mask.sum()) < 12:
            mask = channel == float(channel.min())
        source = source_label or "paper_bird_image"
    else:
        mask = _procedural_bird_mask()
        source = "procedural_bird_fallback"

    yy, xx = np.nonzero(mask)
    points = np.column_stack([xx.astype(np.float64), -yy.astype(np.float64)])
    return normalize_points(points), source


def fiedler_color(points: np.ndarray, *, neighbors: int | None = None) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    n = int(values.shape[0])
    if n < 3:
        raw = values[:, 0] - values[:, 0].min()
        return raw / max(float(raw.max()), 1e-12)

    k = min(max(2, int(neighbors) if neighbors is not None else int(0.2 * n)), n - 1)
    diff = values[:, None, :] - values[None, :, :]
    dist2 = np.sum(np.square(diff), axis=2)
    neighbor_idx = np.argpartition(dist2, kth=k, axis=1)[:, : k + 1]
    adjacency = np.zeros((n, n), dtype=np.float64)
    for row, cols in enumerate(neighbor_idx):
        adjacency[row, cols] = 1.0
    adjacency = np.maximum(adjacency, adjacency.T)
    np.fill_diagonal(adjacency, 0.0)
    degree = adjacency.sum(axis=1)
    laplacian = np.diag(degree) - adjacency
    _, vectors = np.linalg.eigh(laplacian)
    color = vectors[:, 1].real
    color -= color.min()
    return color / max(float(color.max()), 1e-12)


def make_bird_dataset(
    *,
    bird_image: Path | None = None,
    bird_source_label: str | None = None,
    num_clients: int = DEFAULT_NUM_CLIENTS,
    seed: int = DEFAULT_SEED,
    stride: int = DEFAULT_BIRD_STRIDE,
    threshold: float = 0.5,
    dimension: int = 2,
    partial_views: bool = True,
) -> BirdDataset:
    pivot_2d, source = load_bird_pivot(
        bird_image=bird_image,
        stride=int(stride),
        threshold=float(threshold),
        source_label=bird_source_label,
    )
    if int(dimension) == 2:
        pivot = pivot_2d
    elif int(dimension) == 3:
        pivot = lift_bird_to_3d(pivot_2d)
    else:
        raise ValueError("dimension must be 2 or 3")
    pivot_color = fiedler_color(pivot_2d)
    latent_3d = lift_bird_to_3d(pivot_2d)
    rng = np.random.default_rng(int(seed))
    measures: list[DiscreteMeasure] = []
    colors: list[np.ndarray] = []
    posed_supports: list[np.ndarray] = []
    posed_colors: list[np.ndarray] = []
    view_angles: list[tuple[float, float, float]] = []

    for client_idx in range(int(num_clients)):
        phase = 2.0 * np.pi * float(client_idx) / max(1.0, float(num_clients))
        if int(dimension) == 2:
            use_paper_second_pose = (
                str(source).startswith("paper_bird_image") and int(num_clients) >= 3 and int(client_idx) == 2
            )
            if use_paper_second_pose:
                view_cloud = _paper_figure1_second_pose(pivot_2d)
                visible = _paper_figure1_second_pose_mask(view_cloud, rng=rng, partial_views=bool(partial_views))
                view_cloud = view_cloud[visible]
                view_color = pivot_color[visible]
                angles = (float(np.deg2rad(24.0)), float(np.deg2rad(-4.0)), float(np.deg2rad(32.0)))
            else:
                view_cloud, depth, angles = _bird_view_observation(
                    latent_3d,
                    client_idx=client_idx,
                    num_clients=int(num_clients),
                    dimension=int(dimension),
                )
            stretch = np.diag(
                [
                    1.0 + 0.025 * np.sin(phase + 0.35),
                    1.0 + 0.030 * np.cos(phase - 0.25),
                ]
            )
            shear = np.asarray([[1.0, 0.020 * np.cos(phase)], [0.018 * np.sin(phase), 1.0]], dtype=np.float64)
            view_cloud = view_cloud @ (stretch @ shear).T
            if not use_paper_second_pose:
                if bool(partial_views):
                    visible = _partial_view_visibility_mask(view_cloud, depth, rng=rng, client_idx=client_idx, source=source)
                else:
                    visible = np.ones(view_cloud.shape[0], dtype=bool)
                view_cloud = view_cloud[visible]
                view_color = pivot_color[visible]
        else:
            view_cloud, depth, angles = _bird_view_observation(
                latent_3d,
                client_idx=client_idx,
                num_clients=int(num_clients),
                dimension=int(dimension),
            )
            visible = _view_visibility_mask(depth, rng=rng, client_idx=client_idx)
            view_cloud = view_cloud[visible]
            view_color = pivot_color[visible]
            view_cloud[:, 2] *= 1.0 + 0.07 * np.sin(phase + 0.60)
            view_cloud[:, 2] += 0.015 * np.cos(phase) * view_cloud[:, 0]

        duplicate_probability = 0.035 if source.startswith("paper_bird_image") else 0.050
        frequency = rng.choice(
            np.asarray([1, 2]),
            size=view_cloud.shape[0],
            replace=True,
            p=np.asarray([1.0 - duplicate_probability, duplicate_probability]),
        )
        cloud = np.concatenate([view_cloud, view_cloud[frequency == 2]], axis=0)
        color = np.concatenate([view_color, view_color[frequency == 2]], axis=0)
        noise_scale = 0.008 if source.startswith("paper_bird_image") else 0.015
        canonical_noise = rng.normal(loc=0.0, scale=noise_scale, size=cloud.shape)
        cloud = cloud + canonical_noise

        scale = 0.96 + 0.06 * np.cos(phase + 0.2)
        if int(dimension) == 2:
            rotation = _rotation_matrix_2d(0.06 * np.sin(phase + 0.3))
            translation = np.asarray([0.42 * np.cos(phase), 0.26 * np.sin(phase)], dtype=np.float64)
        else:
            rotation = _rotation_matrix_3d(0.08 * np.sin(phase + 0.3), 0.06 * np.cos(phase + 0.3))
            translation = np.asarray([0.35 * np.cos(phase), 0.22 * np.sin(phase), 0.10 * np.sin(phase + 0.4)], dtype=np.float64)
        posed = cloud @ rotation.T * scale + translation
        posed += rng.normal(loc=0.0, scale=0.010, size=posed.shape)
        order = rng.permutation(cloud.shape[0])
        cloud = cloud[order]
        posed = posed[order]
        color = color[order]
        measures.append(DiscreteMeasure(support=normalize_points(cloud), weights=_uniform_weights(cloud.shape[0])))
        colors.append(color)
        posed_supports.append(posed)
        posed_colors.append(color)
        view_angles.append(angles)

    if source.startswith("paper_bird_image"):
        observation_model = (
            "The pivot bird point cloud is sampled from the public paper repository bird.png using the same blue-channel "
            "black-pixel rule as the reference notebook. Local clients observe that high-fidelity silhouette in different "
            "and sometimes partial viewpoints, with mild scale/style changes, sparse duplicated samples, and small noise; "
            "the decentralized WB is computed on centered/scaled coordinates so the demo targets mean-shape recovery from "
            "heterogeneous pose observations."
        )
    else:
        observation_model = (
            "Local clients observe the same bird point cloud in different poses/viewpoints. The displayed local point "
            "clouds keep a readable fallback bird silhouette while adding rotation, translation, mild scale/style changes, "
            "sparse missing or duplicated samples, and small noise; the decentralized WB is computed on centered/scaled "
            "coordinates so the demo targets mean-shape recovery from heterogeneous pose observations."
        )
    return BirdDataset(
        measures=measures,
        colors=colors,
        posed_supports=posed_supports,
        posed_colors=posed_colors,
        view_angles=view_angles,
        pivot_support=pivot,
        pivot_color=pivot_color,
        source=source,
        dimension=int(dimension),
        observation_model=observation_model,
    )


def make_initial_support(*, seed: int, num_support: int, dimension: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    support = rng.normal(loc=0.0, scale=1.0, size=(int(num_support), int(dimension)))
    return np.clip(support, -1.55, 1.55).astype(np.float64, copy=False)


def centralized_wb_history(
    measures: list[DiscreteMeasure],
    *,
    initial_support: np.ndarray,
    iterations: int,
    solver: str,
    sinkhorn_reg: float,
) -> CentralizedHistory:
    support = np.asarray(initial_support, dtype=np.float64).copy()
    bary_weights = _uniform_weights(support.shape[0])
    measure_weights = _uniform_weights(len(measures))
    locations = [np.asarray(measure.support, dtype=np.float64) for measure in measures]
    location_weights = [np.asarray(measure.weights, dtype=np.float64) for measure in measures]
    history: list[np.ndarray] = [support.copy()]
    objectives: list[float] = [
        estimated_consensus_barycenter_objective(
            support,
            bary_weights,
            measures,
            solver=str(solver),
            sinkhorn_reg=float(sinkhorn_reg),
        )
    ]
    for _ in range(max(1, int(iterations))):
        support = np.asarray(
            ot.lp.free_support_barycenter(
                locations,
                location_weights,
                support,
                b=bary_weights,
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
        objectives.append(
            estimated_consensus_barycenter_objective(
                support,
                bary_weights,
                measures,
                solver=str(solver),
                sinkhorn_reg=float(sinkhorn_reg),
            )
        )
    return CentralizedHistory(supports=history, objectives=np.asarray(objectives, dtype=np.float64))


def color_support_from_pivot(support: np.ndarray, dataset: BirdDataset) -> np.ndarray:
    points = np.asarray(support, dtype=np.float64)
    weights = _uniform_weights(points.shape[0])
    pivot_weights = _uniform_weights(dataset.pivot_support.shape[0])
    cost = ot.dist(points, dataset.pivot_support, metric="sqeuclidean")
    plan = ot.emd(weights, pivot_weights, cost)
    color = (plan @ dataset.pivot_color) / weights
    return np.clip(color, 0.0, 1.0)


def _set_equal_limits(ax: Any, clouds: list[np.ndarray], *, pad: float = 0.08) -> None:
    stacked = np.concatenate([np.asarray(cloud, dtype=np.float64) for cloud in clouds], axis=0)
    mins = stacked.min(axis=0)
    maxs = stacked.max(axis=0)
    center = 0.5 * (mins + maxs)
    radius = 0.5 * max(float(np.max(maxs - mins)), 1e-6) * (1.0 + float(pad))
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    if stacked.shape[1] == 3:
        ax.set_zlim(center[2] - radius, center[2] + radius)
        ax.set_box_aspect((1.0, 1.0, 0.78))


def _scatter_paper(ax: Any, points: np.ndarray, color: np.ndarray, *, size: float = 20.0) -> None:
    ax.scatter(points[:, 0], points[:, 1], s=float(size), c=color, cmap="viridis", edgecolors="k", linewidths=0.35, alpha=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_visible(False)


def _scatter_paper_3d(ax: Any, points: np.ndarray, color: np.ndarray, *, size: float = 20.0) -> None:
    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        s=float(size),
        c=color,
        cmap="viridis",
        edgecolors="k",
        linewidths=0.25,
        alpha=0.84,
        depthshade=True,
    )
    ax.view_init(elev=66.0, azim=-62.0)
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    ax.set_facecolor("white")


def _scatter_dataset(ax: Any, points: np.ndarray, color: np.ndarray, *, size: float = 20.0) -> None:
    if points.shape[1] == 3:
        _scatter_paper_3d(ax, points, color, size=size)
    else:
        _scatter_paper(ax, points, color, size=size)


def _shifted_input_clouds(dataset: BirdDataset) -> tuple[np.ndarray, np.ndarray]:
    shifted_clouds: list[np.ndarray] = []
    shifted_colors: list[np.ndarray] = []
    spacing = 2.15 if dataset.dimension == 2 else 2.05
    for idx, (support, color) in enumerate(zip(dataset.posed_supports, dataset.posed_colors, strict=True)):
        shift = np.zeros(dataset.dimension, dtype=np.float64)
        shift[0] = spacing * float(idx)
        shifted_clouds.append(np.asarray(support, dtype=np.float64) + shift)
        shifted_colors.append(np.asarray(color, dtype=np.float64))
    return np.concatenate(shifted_clouds, axis=0), np.concatenate(shifted_colors, axis=0)


def _quick_support_color(points: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    raw = values[:, 0] + 0.35 * values[:, 1]
    raw -= float(raw.min())
    return raw / max(float(raw.max()), 1e-12)


def _resolve_atom_color(
    support: np.ndarray,
    dataset: BirdDataset,
    atom_color: np.ndarray | None,
) -> np.ndarray:
    if atom_color is not None:
        values = np.asarray(atom_color, dtype=np.float64)
        if values.shape[0] == np.asarray(support).shape[0]:
            return np.clip(values, 0.0, 1.0)
    return color_support_from_pivot(support, dataset)


def _topology_positions(topology: str, num_nodes: int, *, seed: int) -> np.ndarray:
    topology_key = str(topology).lower().strip().replace("_", "-")
    n = int(num_nodes)
    if topology_key == "star":
        positions = np.zeros((n, 2), dtype=np.float64)
        positions[0] = np.asarray([0.5, 0.5], dtype=np.float64)
        if n > 1:
            angles = np.linspace(np.pi / 2.0, np.pi / 2.0 + 2.0 * np.pi, n - 1, endpoint=False)
            positions[1:, 0] = 0.5 + 0.39 * np.cos(angles)
            positions[1:, 1] = 0.5 + 0.39 * np.sin(angles)
        return positions
    if topology_key == "grid":
        cols = int(np.ceil(np.sqrt(float(n))))
        rows = int(np.ceil(float(n) / float(cols)))
        positions = np.zeros((n, 2), dtype=np.float64)
        for idx in range(n):
            row, col = divmod(idx, cols)
            positions[idx] = np.asarray([(col + 0.5) / cols, 1.0 - (row + 0.5) / rows], dtype=np.float64)
        return 0.10 + 0.80 * positions
    if topology_key == "random-geometric":
        rng = np.random.default_rng(int(seed))
        return 0.08 + 0.84 * rng.uniform(0.0, 1.0, size=(n, 2))
    angles = np.linspace(np.pi / 2.0, np.pi / 2.0 + 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([0.5 + 0.39 * np.cos(angles), 0.5 + 0.39 * np.sin(angles)])


def _normalize_topology_name(topology: str) -> str:
    return str(topology).lower().strip().replace("_", "-")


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


def _post_gossip_consensus_objectives(
    cache: Any,
    measures: list[DiscreteMeasure],
    *,
    solver: str,
    sinkhorn_reg: float,
) -> np.ndarray:
    initial_support = np.asarray(cache.initial_supports, dtype=np.float64).mean(axis=0)
    values: list[float] = [
        estimated_consensus_barycenter_objective(
            initial_support,
            cache.weights,
            measures,
            solver=str(solver),
            sinkhorn_reg=float(sinkhorn_reg),
        )
    ]
    for item in cache.rounds:
        values.append(
            estimated_consensus_barycenter_objective(
                np.asarray(item.consensus_support, dtype=np.float64),
                cache.weights,
                measures,
                solver=str(solver),
                sinkhorn_reg=float(sinkhorn_reg),
            )
        )
    return np.asarray(values, dtype=np.float64)


def _configure_bird_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def _canvas_to_image(fig: Any) -> Image.Image:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba).convert("RGB")


def _write_gif(path: Path, frames: list[Image.Image], durations: list[int]) -> None:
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


def save_paper_style_png(
    output_dir: Path,
    *,
    dataset: BirdDataset,
    decentralized_final: np.ndarray,
    centralized_final: np.ndarray,
    dpi: int,
    filename: str = "paper_style_bird_barycenter.png",
    atom_color: np.ndarray | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    _configure_bird_style()
    fig = plt.figure(figsize=(7.9, 5.45), dpi=int(dpi), constrained_layout=False, facecolor="white")

    projection = "3d" if dataset.dimension == 3 else None
    grid = fig.add_gridspec(
        2,
        4,
        height_ratios=[0.90, 1.18],
        left=0.010,
        right=0.993,
        top=0.948,
        bottom=0.025,
        wspace=0.015,
        hspace=0.045,
    )
    for idx, (support, color) in enumerate(zip(dataset.posed_supports, dataset.posed_colors, strict=True)):
        ax_input = fig.add_subplot(grid[0, idx], projection=projection)
        _scatter_dataset(ax_input, support, color, size=15.5 if dataset.dimension == 2 else 12.5)
        _set_equal_limits(ax_input, [support], pad=0.075)
        ax_input.set_title(f"Client {idx + 1}", fontsize=17, color="black", pad=1)

    panels = [
        ("Centralized WB", centralized_final, _resolve_atom_color(centralized_final, dataset, atom_color), grid[1, 0:2]),
        ("Decentralized WB", decentralized_final, _resolve_atom_color(decentralized_final, dataset, atom_color), grid[1, 2:4]),
    ]
    limit_clouds = [item[1] for item in panels]
    for title, support, color, cell in panels:
        ax_panel = fig.add_subplot(cell, projection=projection)
        _scatter_dataset(ax_panel, support, color, size=22.0 if dataset.dimension == 2 else 18.5)
        _set_equal_limits(ax_panel, limit_clouds, pad=0.070)
        ax_panel.set_title(title, fontsize=20, color="black", pad=1)

    fig.savefig(path, dpi=int(dpi), facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def _save_local_bird_data_files(local_dir: Path, *, dataset: BirdDataset, dpi: int, key: str) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    path = local_dir / f"local_bird_pointclouds_{key}.png"
    _configure_bird_style()
    projection = "3d" if dataset.dimension == 3 else None
    fig = plt.figure(figsize=(8.15, 2.05 if dataset.dimension == 2 else 2.34), dpi=int(dpi), facecolor="white")
    cols = len(dataset.posed_supports)
    grid = fig.add_gridspec(1, cols, left=0.004, right=0.996, top=0.865, bottom=0.025, wspace=0.004)
    for idx, (support, color) in enumerate(zip(dataset.posed_supports, dataset.posed_colors, strict=True)):
        ax = fig.add_subplot(grid[0, idx], projection=projection)
        _scatter_dataset(ax, support, color, size=18.5 if dataset.dimension == 2 else 14.8)
        _set_equal_limits(ax, [support], pad=0.060)
        ax.set_title(f"Client {idx + 1}", fontsize=17, color=BIRD_PALETTE["ink"], pad=1)
    fig.savefig(path, dpi=int(dpi), facecolor="white", bbox_inches="tight")
    plt.close(fig)

    for idx, (support, color) in enumerate(zip(dataset.posed_supports, dataset.posed_colors, strict=True), start=1):
        client_path = local_dir / f"client_{idx}_{key}.png"
        fig_client = plt.figure(figsize=(2.35, 2.20), dpi=int(dpi), facecolor="white")
        ax_client = fig_client.add_subplot(1, 1, 1, projection=projection)
        _scatter_dataset(ax_client, support, color, size=20.5 if dataset.dimension == 2 else 15.5)
        _set_equal_limits(ax_client, [support], pad=0.060)
        ax_client.set_title(f"Client {idx}", fontsize=16, color=BIRD_PALETTE["ink"], pad=1)
        fig_client.savefig(client_path, dpi=int(dpi), facecolor="white", bbox_inches="tight")
        plt.close(fig_client)
    return path


def save_local_bird_data_png(output_dir: Path, *, dataset: BirdDataset, dpi: int, key: str) -> Path:
    return _save_local_bird_data_files(output_dir / "local_data", dataset=dataset, dpi=dpi, key=key)


def _draw_bird_network_snapshot(
    ax: Any,
    *,
    dataset: BirdDataset,
    node_supports: np.ndarray,
    adjacency: np.ndarray,
    topology: str,
    seed: int,
    edge_color: str,
    thumbnail_edge_color: str,
    thumbnail_edge_width: float,
    atom_color: np.ndarray | None = None,
) -> None:
    positions = _topology_positions(topology, int(node_supports.shape[0]), seed=int(seed))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(BIRD_PALETTE["paper"])
    for i in range(adjacency.shape[0]):
        for j in range(i + 1, adjacency.shape[1]):
            if adjacency[i, j] > 0.0:
                ax.plot(
                    [positions[i, 0], positions[j, 0]],
                    [positions[i, 1], positions[j, 1]],
                    color=edge_color,
                    linewidth=2.2,
                    alpha=0.82,
                    zorder=1,
                )
    thumbnail_size = 0.220 if int(node_supports.shape[0]) <= 5 else 0.175
    for idx, support in enumerate(np.asarray(node_supports, dtype=np.float64)):
        x, y = positions[idx]
        left = float(np.clip(x - 0.5 * thumbnail_size, 0.0, 1.0 - thumbnail_size))
        bottom = float(np.clip(y - 0.5 * thumbnail_size, 0.0, 1.0 - thumbnail_size))
        inset = ax.inset_axes([left, bottom, thumbnail_size, thumbnail_size], transform=ax.transAxes)
        color = np.asarray(atom_color, dtype=np.float64) if atom_color is not None else _quick_support_color(support)
        if color.shape[0] != support.shape[0]:
            color = _quick_support_color(support)
        _scatter_paper(inset, support, color, size=6.4)
        # Network thumbnails are compact 2D projections even for 3D point clouds.
        _set_equal_limits(inset, [dataset.pivot_support[:, :2]], pad=0.18)
        inset.set_facecolor("white")
        for spine in inset.spines.values():
            spine.set_visible(True)
            spine.set_color(thumbnail_edge_color)
            spine.set_linewidth(float(thumbnail_edge_width))


def _draw_bird_curve(
    ax: Any,
    *,
    objectives: np.ndarray,
    centralized_objectives: np.ndarray,
    completed_rounds: int,
    y_lower: float | None = None,
    y_upper: float | None = None,
) -> None:
    objective = np.asarray(objectives, dtype=np.float64)
    centralized = np.asarray(centralized_objectives, dtype=np.float64)
    rounds = np.arange(0, len(objective))
    visible = max(0, min(int(completed_rounds) + 1, len(objective)))
    ax.plot(rounds, objective, color=BIRD_PALETTE["edge"], linewidth=2.2, alpha=0.95)
    if centralized.size:
        centralized_rounds = np.arange(0, len(centralized))
        ax.plot(
            centralized_rounds,
            centralized,
            color=BIRD_PALETTE["orange"],
            linewidth=2.5,
            alpha=0.90,
            label="Centralized WB",
        )
    if visible > 0:
        ax.plot(rounds[:visible], objective[:visible], color=BIRD_PALETTE["blue"], linewidth=3.0, label="Decentralized WB")
        ax.scatter([rounds[visible - 1]], [objective[visible - 1]], color=BIRD_PALETTE["blue"], s=38, zorder=4)
        centralized_visible = min(visible, len(centralized))
        if centralized_visible > 0:
            ax.scatter(
                [centralized_rounds[centralized_visible - 1]],
                [centralized[centralized_visible - 1]],
                color=BIRD_PALETTE["orange"],
                s=32,
                zorder=4,
            )
    ax.set_title("C  WB Objective", loc="left", pad=4, fontsize=21, color=BIRD_PALETTE["ink"], fontweight="semibold")
    ax.set_xlabel("Round", fontsize=14, color=BIRD_PALETTE["muted"])
    ax.set_ylabel("WB Objective", fontsize=13, color=BIRD_PALETTE["muted"], labelpad=3)
    ax.set_xlim(0, max(1, len(objective) - 1))
    _set_adaptive_objective_ylim(ax, objective, centralized, lower=y_lower, upper=y_upper)
    ax.grid(True, color="#e5e7eb", linewidth=0.9)
    ax.tick_params(axis="both", labelsize=12, colors=BIRD_PALETTE["muted"], pad=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BIRD_PALETTE["ink"])
    ax.spines["bottom"].set_color(BIRD_PALETTE["ink"])
    if visible > 0 and centralized.size:
        ax.legend(loc="upper right", fontsize=12, frameon=False)


def _bird_topology_states(cache: Any) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = [
        {
            "phase": "Shared barycenter initialization",
            "round": 0,
            "completed": 0,
            "node_supports": cache.initial_supports,
            "consensus_support": cache.initial_supports.mean(axis=0),
            "edge_color": BIRD_PALETTE["edge"],
            "thumbnail_edge_color": BIRD_PALETTE["ink"],
            "thumbnail_edge_width": 1.0,
            "title_color": BIRD_PALETTE["muted"],
            "duration_multiplier": 8,
        }
    ]
    total_rounds = len(cache.rounds)
    for item in cache.rounds:
        round_idx = int(item.round_idx) + 1
        states.append(
            {
                "phase": "Local interpolation",
                "round": round_idx,
                "completed": round_idx - 1,
                "node_supports": item.after_local,
                "consensus_support": item.after_local.mean(axis=0),
                "edge_color": BIRD_PALETTE["edge"],
                "thumbnail_edge_color": BIRD_PALETTE["orange"],
                "thumbnail_edge_width": 2.5,
                "title_color": BIRD_PALETTE["orange"],
                "duration_multiplier": 3,
            }
        )
        states.append(
            {
                "phase": "Neighbor gossip",
                "round": round_idx,
                "completed": round_idx,
                "node_supports": item.after_gossip,
                "consensus_support": item.consensus_support,
                "edge_color": BIRD_PALETTE["blue"],
                "thumbnail_edge_color": BIRD_PALETTE["ink"],
                "thumbnail_edge_width": 1.0,
                "title_color": BIRD_PALETTE["blue"],
                "duration_multiplier": 1,
            }
        )
        if round_idx < total_rounds:
            states.append(
                {
                    "phase": "Communication pause",
                    "round": round_idx,
                    "completed": round_idx,
                    "node_supports": item.after_gossip,
                    "consensus_support": item.consensus_support,
                    "edge_color": BIRD_PALETTE["edge"],
                    "thumbnail_edge_color": BIRD_PALETTE["ink"],
                    "thumbnail_edge_width": 1.0,
                    "title_color": BIRD_PALETTE["muted"],
                    "duration_multiplier": 1,
                }
            )
    return states


def _render_bird_topology_frame(
    *,
    dataset: BirdDataset,
    cache: Any,
    topology: str,
    seed: int,
    state: dict[str, Any],
    objectives: np.ndarray,
    centralized_objectives: np.ndarray,
    centralized_support: np.ndarray,
    atom_color: np.ndarray | None,
    curve_y_lower: float,
    curve_y_upper: float,
    dpi: int,
) -> Image.Image:
    _configure_bird_style()
    fig = plt.figure(figsize=(10.35, 3.65), dpi=int(dpi), constrained_layout=False, facecolor=BIRD_PALETTE["paper"])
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
    _draw_bird_network_snapshot(
        ax_graph,
        dataset=dataset,
        node_supports=np.asarray(state["node_supports"], dtype=np.float64),
        adjacency=cache.adjacency,
        topology=topology,
        seed=int(seed),
        edge_color=str(state["edge_color"]),
        thumbnail_edge_color=str(state["thumbnail_edge_color"]),
        thumbnail_edge_width=float(state["thumbnail_edge_width"]),
        atom_color=atom_color,
    )
    ax_graph.set_title(
        f"A  {TOPOLOGY_LABELS[topology]}",
        loc="left",
        pad=5,
        fontsize=22,
        color=BIRD_PALETTE["ink"],
        fontweight="semibold",
    )

    projection = "3d" if dataset.dimension == 3 else None
    ax_consensus = fig.add_subplot(grid[0, 1], projection=projection)
    support = np.asarray(state["consensus_support"], dtype=np.float64)
    _scatter_dataset(
        ax_consensus,
        support,
        _resolve_atom_color(support, dataset, atom_color),
        size=18.0 if dataset.dimension == 3 else 20.0,
    )
    _set_equal_limits(ax_consensus, [support, np.asarray(centralized_support, dtype=np.float64)], pad=0.070)
    ax_consensus.set_title("B  Consensus", loc="left", pad=4, fontsize=22, color=BIRD_PALETTE["ink"], fontweight="semibold")

    ax_curve = fig.add_subplot(grid[0, 2])
    _draw_bird_curve(
        ax_curve,
        objectives=objectives,
        centralized_objectives=centralized_objectives,
        completed_rounds=int(state["completed"]),
        y_lower=float(curve_y_lower),
        y_upper=float(curve_y_upper),
    )

    shown_round = int(state["round"])
    title = str(state["phase"]) if shown_round == 0 else f"Round {shown_round}/{len(cache.rounds)}: {state['phase']}"
    fig.suptitle(title, fontsize=27, fontweight="semibold", y=0.968, color=str(state["title_color"]))
    image = _canvas_to_image(fig)
    plt.close(fig)
    return image


def _save_bird_topology_result_png(
    output_dir: Path,
    *,
    dataset: BirdDataset,
    topology: str,
    dimension_key: str,
    decentralized_final: np.ndarray,
    centralized_final: np.ndarray,
    dpi: int,
    atom_color: np.ndarray | None = None,
) -> Path:
    result_dir = output_dir / "topology_results"
    result_dir.mkdir(parents=True, exist_ok=True)
    return save_paper_style_png(
        result_dir,
        dataset=dataset,
        decentralized_final=decentralized_final,
        centralized_final=centralized_final,
        dpi=dpi,
        filename=f"{topology}_bird_mean_shape_{dimension_key}.png",
        atom_color=atom_color,
    )


def save_bird_topology_outputs(
    output_dir: Path,
    *,
    dataset: BirdDataset,
    initial_support: np.ndarray,
    dimension_key: str,
    primary_topology: str,
    primary_cache: Any,
    primary_png_path: Path | None,
    atom_color: np.ndarray | None,
    centralized: CentralizedHistory,
    num_support: int,
    rounds: int,
    gossip_steps: int,
    eta: float,
    solver: str,
    sinkhorn_reg: float,
    seed: int,
    dpi: int,
    result_dpi: int,
    fps: int,
) -> tuple[dict[str, Path], dict[str, Path]]:
    topology_dir = output_dir / "topology_animations"
    topology_dir.mkdir(parents=True, exist_ok=True)
    _save_local_bird_data_files(topology_dir, dataset=dataset, dpi=int(result_dpi), key=dimension_key)
    animation_paths: dict[str, Path] = {}
    result_paths: dict[str, Path] = {}
    primary_key = _normalize_topology_name(primary_topology)
    base_duration = max(1, int(round(1000.0 / max(1, int(fps)))))
    caches: dict[str, Any] = {}
    for topology in TOPOLOGY_ORDER:
        if topology == primary_key:
            cache = primary_cache
        else:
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
                initial_support=np.asarray(initial_support, dtype=np.float64),
                topology=topology,
            )
        caches[topology] = cache
        result_dir = output_dir / "topology_results"
        result_dir.mkdir(parents=True, exist_ok=True)
        result_path = result_dir / f"{topology}_bird_mean_shape_{dimension_key}.png"
        if topology == primary_key and primary_png_path is not None:
            shutil.copyfile(primary_png_path, result_path)
            result_paths[topology] = result_path
        else:
            result_paths[topology] = _save_bird_topology_result_png(
                output_dir,
                dataset=dataset,
                topology=topology,
                dimension_key=dimension_key,
                decentralized_final=cache.rounds[-1].consensus_support,
                centralized_final=centralized.supports[-1],
                dpi=int(result_dpi),
                atom_color=atom_color,
            )

    topology_objectives = {
        topology: _post_gossip_consensus_objectives(
            cache,
            dataset.measures,
            solver=str(solver),
            sinkhorn_reg=float(sinkhorn_reg),
        )
        for topology, cache in caches.items()
    }
    curve_arrays = [
        np.asarray(values, dtype=np.float64).ravel()
        for values in [*topology_objectives.values(), centralized.objectives]
        if np.asarray(values).size
    ]
    curve_values = np.concatenate(curve_arrays) if curve_arrays else np.asarray([0.0, 1.0], dtype=np.float64)
    curve_values = curve_values[np.isfinite(curve_values)]
    if curve_values.size == 0:
        curve_values = np.asarray([0.0, 1.0], dtype=np.float64)
    curve_y_lower = float(np.min(curve_values))
    curve_y_upper = float(np.max(curve_values))
    for topology, cache in caches.items():
        frames: list[Image.Image] = []
        durations: list[int] = []
        for state in _bird_topology_states(cache):
            frames.append(
                _render_bird_topology_frame(
                    dataset=dataset,
                    cache=cache,
                    topology=topology,
                    seed=int(seed),
                    state=state,
                    objectives=topology_objectives[topology],
                    centralized_objectives=centralized.objectives,
                    centralized_support=centralized.supports[-1],
                    atom_color=atom_color,
                    curve_y_lower=float(curve_y_lower),
                    curve_y_upper=float(curve_y_upper),
                    dpi=int(dpi),
                )
            )
            durations.append(base_duration * max(1, int(state["duration_multiplier"])))
        path = topology_dir / f"{topology}.gif"
        _write_gif(path, frames, durations)
        animation_paths[topology] = path
    return animation_paths, result_paths


def write_metrics(
    output_dir: Path,
    *,
    config: dict[str, Any],
    datasets: dict[str, BirdDataset],
    png_paths: dict[str, Path],
    local_data_paths: dict[str, Path],
    topology_animation_paths: dict[str, Path],
    topology_result_paths: dict[str, Path],
    decentralized_objectives: dict[str, np.ndarray],
    centralized_objectives: dict[str, np.ndarray],
) -> Path:
    path = output_dir / "metrics.json"
    payload = {
        "concept": "bird_pointcloud_mean_shape_decentralized_barycenter",
        "paper_style_reference": PAPER_URL,
        "source_code_reference": SOURCE_URL,
        "paper_bird_image_url": PAPER_BIRD_IMAGE_URL,
        "paper_source_commit": PAPER_SOURCE_COMMIT,
        "algorithm": "project InterpolateThenGossipRunner for decentralized consensus; POT ot.lp.free_support_barycenter for centralized reference",
        "centralized_reference_method": "POT ot.lp.free_support_barycenter, Cuturi-Doucet 2014 Algorithm 2, fixed uniform barycenter weights",
        "visual_metric": "wb_objective",
        "wb_objective_definition": WB_OBJECTIVE_DEFINITION,
        "bird_source": {name: dataset.source for name, dataset in datasets.items()},
        "observation_model": {name: dataset.observation_model for name, dataset in datasets.items()},
        "view_angles_degrees": {
            name: [
                [float(np.degrees(value)) for value in angles]
                for angles in dataset.view_angles
            ]
            for name, dataset in datasets.items()
        },
        "num_input_measures": {name: len(dataset.measures) for name, dataset in datasets.items()},
        "input_support_sizes": {
            name: [int(measure.support.shape[0]) for measure in dataset.measures]
            for name, dataset in datasets.items()
        },
        "decentralized_objective_history": {
            name: [float(value) for value in values]
            for name, values in decentralized_objectives.items()
        },
        "centralized_objective_history": {
            name: [float(value) for value in values]
            for name, values in centralized_objectives.items()
        },
        "config": config,
        "outputs": {
            **{name: _relative_path(path_value) for name, path_value in png_paths.items()},
            "local_data": {
                name: _relative_path(path_value)
                for name, path_value in sorted(local_data_paths.items())
            },
            "topology_animations": {
                name: _relative_path(path_value)
                for name, path_value in sorted(topology_animation_paths.items())
            },
            "topology_results": {
                name: _relative_path(path_value)
                for name, path_value in sorted(topology_result_paths.items())
            },
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a paper-style bird point-cloud barycenter figure inspired by "
            "Adamo et al. 2025, using this project's decentralized runner."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "discrete_point_cloud")
    parser.add_argument("--bird-image", type=Path, default=None, help="Optional bird.png from the paper's public repository.")
    parser.add_argument(
        "--paper-code-root",
        type=Path,
        default=None,
        help="Optional local checkout of DavideAdamo98/procrustes_wasserstein_barycenters; data/bird.png is used when present.",
    )
    parser.add_argument(
        "--bird-source",
        choices=["auto", "paper", "procedural"],
        default="auto",
        help=(
            "auto uses --bird-image, --paper-code-root, a cached paper bird image, or downloads the pinned paper asset; "
            "paper requires a paper image; procedural forces the built-in fallback."
        ),
    )
    parser.add_argument(
        "--no-download-paper-bird",
        action="store_true",
        help="Disable downloading the pinned paper bird image when --bird-source is auto or paper.",
    )
    parser.add_argument("--num-clients", type=int, default=DEFAULT_NUM_CLIENTS)
    parser.add_argument("--num-support", type=int, default=DEFAULT_NUM_SUPPORT)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--gossip-steps", type=int, default=DEFAULT_GOSSIP_STEPS)
    parser.add_argument("--eta", type=float, default=DEFAULT_ETA)
    parser.add_argument("--topology", default=DEFAULT_TOPOLOGY)
    parser.add_argument("--solver", choices=["sinkhorn", "emd"], default=DEFAULT_SOLVER)
    parser.add_argument("--sinkhorn-reg", type=float, default=DEFAULT_SINKHORN_REG)
    parser.add_argument("--centralized-iterations", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--bird-stride", type=int, default=DEFAULT_BIRD_STRIDE)
    parser.add_argument("--bird-threshold", type=float, default=0.5)
    parser.add_argument(
        "--complete-local-views",
        action="store_true",
        help="Show complete local bird silhouettes instead of client-specific partial viewpoints.",
    )
    parser.add_argument("--dimensions", choices=["2d", "3d", "both"], default="2d")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--skip-topology-animations", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    resolved_bird_image, bird_source_label = resolve_bird_image_path(
        bird_image=args.bird_image,
        paper_code_root=args.paper_code_root,
        output_dir=args.output_dir,
        bird_source=args.bird_source,
        allow_download=not bool(args.no_download_paper_bird),
    )
    dimensions = [2, 3] if args.dimensions == "both" else [2 if args.dimensions == "2d" else 3]
    datasets: dict[str, BirdDataset] = {}
    png_paths: dict[str, Path] = {}
    local_data_paths: dict[str, Path] = {}
    decentralized_objectives: dict[str, np.ndarray] = {}
    centralized_objectives: dict[str, np.ndarray] = {}
    caches: dict[str, Any] = {}
    centralized_histories: dict[str, CentralizedHistory] = {}
    initial_supports: dict[str, np.ndarray] = {}
    atom_colors: dict[str, np.ndarray] = {}
    for dimension in dimensions:
        key = f"{dimension}d"
        dataset = make_bird_dataset(
            bird_image=resolved_bird_image,
            bird_source_label=bird_source_label,
            num_clients=args.num_clients,
            seed=args.seed,
            stride=args.bird_stride,
            threshold=args.bird_threshold,
            dimension=dimension,
            partial_views=not bool(args.complete_local_views),
        )
        initial_support = make_initial_support(seed=args.seed + 101 * dimension, num_support=args.num_support, dimension=dimension)
        atom_color = _quick_support_color(initial_support)
        adjacency = build_demo_adjacency(len(dataset.measures), args.topology, seed=args.seed)
        cache = run_cached_interpolate_then_gossip(
            measures=dataset.measures,
            adjacency=adjacency,
            num_support=args.num_support,
            seed=args.seed,
            rounds=args.rounds,
            gossip_steps=args.gossip_steps,
            eta=args.eta,
            solver=args.solver,
            sinkhorn_reg=args.sinkhorn_reg,
            initial_support=initial_support,
            topology=args.topology,
        )
        centralized = centralized_wb_history(
            dataset.measures,
            initial_support=initial_support,
            iterations=args.centralized_iterations,
            solver=args.solver,
            sinkhorn_reg=args.sinkhorn_reg,
        )
        filename = f"bird_mean_shape_{key}.png"
        png_path = save_paper_style_png(
            args.output_dir,
            dataset=dataset,
            decentralized_final=cache.rounds[-1].consensus_support,
            centralized_final=centralized.supports[-1],
            dpi=args.dpi,
            filename=filename,
            atom_color=atom_color,
        )
        local_data_paths[key] = save_local_bird_data_png(
            args.output_dir,
            dataset=dataset,
            dpi=args.dpi,
            key=key,
        )
        datasets[key] = dataset
        png_paths[key] = png_path
        initial_objective = estimated_consensus_barycenter_objective(
            initial_support,
            cache.weights,
            dataset.measures,
            solver=str(args.solver),
            sinkhorn_reg=float(args.sinkhorn_reg),
        )
        decentralized_objectives[key] = np.concatenate(
            [np.asarray([initial_objective], dtype=np.float64), cache.estimated_consensus_objectives]
        )
        centralized_objectives[key] = centralized.objectives
        caches[key] = cache
        centralized_histories[key] = centralized
        initial_supports[key] = initial_support
        atom_colors[key] = atom_color
    topology_animation_paths: dict[str, Path] = {}
    topology_result_paths: dict[str, Path] = {}
    topology_key = "3d" if "3d" in datasets else "2d"
    if topology_key in datasets and not args.skip_topology_animations:
        topology_animation_paths, topology_result_paths = save_bird_topology_outputs(
            args.output_dir,
            dataset=datasets[topology_key],
            initial_support=initial_supports[topology_key],
            dimension_key=topology_key,
            primary_topology=args.topology,
            primary_cache=caches[topology_key],
            primary_png_path=png_paths[topology_key],
            atom_color=atom_colors[topology_key],
            centralized=centralized_histories[topology_key],
            num_support=args.num_support,
            rounds=args.rounds,
            gossip_steps=args.gossip_steps,
            eta=args.eta,
            solver=args.solver,
            sinkhorn_reg=args.sinkhorn_reg,
            seed=args.seed,
            dpi=max(90, int(round(float(args.dpi) * 0.75))),
            result_dpi=args.dpi,
            fps=args.fps,
        )
    metrics_path = write_metrics(
        args.output_dir,
        config={
            "seed": int(args.seed),
            "num_clients": int(args.num_clients),
            "num_support": int(args.num_support),
            "rounds": int(args.rounds),
            "gossip_steps": int(args.gossip_steps),
            "eta": float(args.eta),
            "topology": str(args.topology),
            "solver": str(args.solver),
            "sinkhorn_reg": float(args.sinkhorn_reg),
            "centralized_iterations": int(args.centralized_iterations),
            "bird_stride": int(args.bird_stride),
            "bird_source": str(args.bird_source),
            "paper_code_root": _relative_path(args.paper_code_root) if args.paper_code_root is not None else None,
            "bird_image": _relative_path(resolved_bird_image),
            "no_download_paper_bird": bool(args.no_download_paper_bird),
            "partial_local_views": not bool(args.complete_local_views),
            "dimensions": str(args.dimensions),
            "dpi": int(args.dpi),
            "fps": int(args.fps),
            "skip_topology_animations": bool(args.skip_topology_animations),
        },
        datasets=datasets,
        png_paths=png_paths,
        local_data_paths=local_data_paths,
        topology_animation_paths=topology_animation_paths,
        topology_result_paths=topology_result_paths,
        decentralized_objectives=decentralized_objectives,
        centralized_objectives=centralized_objectives,
    )
    print(
        json.dumps(
            {
                "outputs": {name: str(path) for name, path in sorted(png_paths.items())},
                "local_data": {name: str(path) for name, path in sorted(local_data_paths.items())},
                "metrics": str(metrics_path),
                "topology_animations": {name: str(path) for name, path in sorted(topology_animation_paths.items())},
                "topology_results": {name: str(path) for name, path in sorted(topology_result_paths.items())},
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
