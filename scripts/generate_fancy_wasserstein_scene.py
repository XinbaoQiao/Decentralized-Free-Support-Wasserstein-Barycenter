from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

from matplotlib import colors as mcolors
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import ot
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONCEPT = "decentralized_pointcloud_barycenter"
DISPLAY_TITLE = "Point-Cloud Wasserstein Barycenter"
POINTCLOUD_SCENARIOS = ("vehicles", "vehicles-chair", "planes-biplane", "chairs-table")
EXTENT = (-1.0, 1.0, -1.0, 1.0)
PAPER_BG = "#ffffff"
INK = "#171717"
MUTED = "#4b5563"
CONSENSUS_BLUE = "#2563eb"
DECENTRALIZED_RED = "#dc2626"
CENTRALIZED_BLUE = "#2563eb"
OUTLIER_GOLD = "#b45309"
GRID_LINE = "#e5e7eb"
OBJECTIVE_DECENTRALIZED_COLOR = "#750608"
OBJECTIVE_CENTRALIZED_COLOR = "#74A5BE"
OBJECTIVE_MEAN_LINEWIDTH = 4.6
OBJECTIVE_ERROR_BAND_ALPHA = 0.24
FINAL_OBJECTIVE_PANEL_LEFT_FRACTION = 0.695
CENTRALIZED_REFERENCE_METHOD = (
    "POT ot.lp.free_support_barycenter, Cuturi-Doucet 2014 Algorithm 2, uniform barycenter weights"
)


def _configure_fonts() -> None:
    available = {font.name for font in font_manager.fontManager.ttflist}
    for family in ["Noto Sans CJK SC", "Noto Sans CJK JP", "Source Han Sans SC", "WenQuanYi Zen Hei", "SimHei"]:
        if family in available:
            plt.rcParams["font.family"] = [family, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


_configure_fonts()


PALETTES: dict[str, list[tuple[float, float, float]]] = {
    "moonlit sky": [
        (0.020, 0.030, 0.100),
        (0.060, 0.140, 0.300),
        (0.620, 0.680, 0.820),
        (1.000, 0.910, 0.520),
    ],
    "harbor light": [
        (0.015, 0.045, 0.090),
        (0.020, 0.220, 0.310),
        (0.250, 0.760, 0.850),
        (1.000, 0.780, 0.360),
    ],
    "city glow": [
        (0.035, 0.020, 0.085),
        (0.160, 0.075, 0.220),
        (0.850, 0.330, 0.180),
        (1.000, 0.850, 0.560),
    ],
    "aurora": [
        (0.010, 0.035, 0.055),
        (0.020, 0.300, 0.240),
        (0.340, 0.920, 0.500),
        (0.780, 0.530, 1.000),
    ],
    "consensus dreamscape": [
        (0.018, 0.020, 0.080),
        (0.035, 0.240, 0.300),
        (0.160, 0.720, 0.690),
        (1.000, 0.780, 0.420),
    ],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a point-cloud visualization for decentralized "
            "trajectory-consistent Wasserstein barycenter computation."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "3d_point_cloud")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--num-nodes", type=int, default=8)
    parser.add_argument("--num-support", type=int, default=384)
    parser.add_argument("--source-points", type=int, default=1024)
    parser.add_argument(
        "--render-sample-points",
        type=int,
        default=900,
        help="Maximum points rendered per dense local point cloud; computation still uses --source-points.",
    )
    parser.add_argument("--pointcloud-scenario", choices=POINTCLOUD_SCENARIOS, default="vehicles")
    parser.add_argument("--topology", choices=["exponential", "ring-plus-shortcuts", "ring", "fully-connected"], default="exponential")
    parser.add_argument("--gossip-steps", type=int, default=3)
    parser.add_argument("--eta", type=float, default=0.9)
    parser.add_argument("--solver", choices=["sinkhorn", "emd"], default="emd")
    parser.add_argument(
        "--metric-solver",
        choices=["sinkhorn", "emd"],
        default="emd",
        help="Solver used only for plotted/evaluated OT objectives. EMD is the default; Sinkhorn remains an explicit approximate option.",
    )
    parser.add_argument("--sinkhorn-reg", type=float, default=0.015)
    parser.add_argument("--bandwidth", type=float, default=0.052)
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--curve-seeds",
        type=int,
        nargs="+",
        default=None,
        metavar="SEED",
        help=(
            "Independent seeds used for the final objective-curve mean and shaded sample-standard-deviation "
            "band. Defaults to --seed through --seed+4."
        ),
    )
    parser.add_argument(
        "--final-figure-only",
        action="store_true",
        help="Regenerate only the final PNG/PDF and metrics; leave the GIF and auxiliary images untouched.",
    )
    parser.add_argument(
        "--initial-hold-frames",
        type=int,
        default=6,
        help="Extra base-frame durations to hold the initialization at the beginning of the GIF.",
    )
    parser.add_argument("--reg", type=float, default=0.006)
    parser.add_argument("--max-iter", type=int, default=180)
    parser.add_argument(
        "--centralized-rounds",
        type=int,
        default=None,
        help="Iterations for the centralized free-support WB reference. Defaults to max(2 * rounds, 24).",
    )
    parser.add_argument(
        "--curve-round-cutoff",
        type=int,
        default=20,
        help="Maximum round shown on the visual WB objective curve. Nonpositive values show all rounds.",
    )
    return parser


def _mesh(size: int) -> tuple[np.ndarray, np.ndarray]:
    axis = np.linspace(-1.0, 1.0, int(size), dtype=np.float64)
    return np.meshgrid(axis, axis)


def _gaussian(
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    amplitude: float = 1.0,
) -> np.ndarray:
    return amplitude * np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))


def _soft_box(
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    width: float,
    height: float,
    softness: float,
    amplitude: float = 1.0,
) -> np.ndarray:
    dx = np.maximum(np.abs(xx - cx) - width / 2.0, 0.0)
    dy = np.maximum(np.abs(yy - cy) - height / 2.0, 0.0)
    dist = np.hypot(dx, dy)
    return amplitude * np.exp(-(dist / max(softness, 1e-6)) ** 2)


def _line_density(
    xx: np.ndarray,
    yy: np.ndarray,
    start: tuple[float, float],
    end: tuple[float, float],
    width: float,
    amplitude: float,
) -> np.ndarray:
    x0, y0 = start
    x1, y1 = end
    vx, vy = x1 - x0, y1 - y0
    denom = vx * vx + vy * vy
    if denom <= 1e-12:
        return _gaussian(xx, yy, x0, y0, width, width, amplitude)
    t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / denom, 0.0, 1.0)
    px = x0 + t * vx
    py = y0 + t * vy
    return amplitude * np.exp(-0.5 * (((xx - px) ** 2 + (yy - py) ** 2) / (width**2)))


def _normalize_density(image: np.ndarray) -> np.ndarray:
    image = np.maximum(np.asarray(image, dtype=np.float64), 0.0)
    image += 1e-10
    return image / float(image.sum())


def _star_field(xx: np.ndarray, yy: np.ndarray, rng: np.random.Generator, count: int, top_bias: float) -> np.ndarray:
    image = np.zeros_like(xx)
    for _ in range(int(count)):
        cx = rng.uniform(-0.95, 0.95)
        cy = rng.uniform(-0.95, 0.65 * top_bias)
        sigma = rng.uniform(0.010, 0.024)
        amp = rng.uniform(0.25, 0.85)
        image += _gaussian(xx, yy, cx, cy, sigma, sigma, amp)
    return image


def _common_beacon(xx: np.ndarray, yy: np.ndarray, x_shift: float = 0.0, scale: float = 1.0) -> np.ndarray:
    tower = _soft_box(xx, yy, x_shift, 0.42, 0.13 * scale, 0.62 * scale, 0.020, 0.55)
    lantern = _gaussian(xx, yy, x_shift, 0.08, 0.095 * scale, 0.060 * scale, 0.85)
    left_beam = _line_density(xx, yy, (x_shift, 0.08), (-0.92, -0.20), 0.052 * scale, 0.55)
    right_beam = _line_density(xx, yy, (x_shift, 0.08), (0.88, -0.16), 0.052 * scale, 0.45)
    island = _gaussian(xx, yy, x_shift, 0.78, 0.35 * scale, 0.060 * scale, 0.38)
    return tower + lantern + left_beam + right_beam + island


def _moonlit_sky(size: int, rng: np.random.Generator) -> np.ndarray:
    xx, yy = _mesh(size)
    moon = _gaussian(xx, yy, -0.56, -0.58, 0.18, 0.18, 1.35)
    moon -= 0.82 * _gaussian(xx, yy, -0.49, -0.61, 0.16, 0.16, 1.0)
    horizon = _gaussian(xx, yy, 0.0, 0.84, 1.15, 0.055, 0.22)
    clouds = _line_density(xx, yy, (-0.82, -0.10), (0.72, -0.03), 0.060, 0.18)
    stars = _star_field(xx, yy, rng, 42, 1.0)
    beacon = 0.35 * _common_beacon(xx, yy, x_shift=0.18, scale=0.75)
    glow = _gaussian(xx, yy, 0.18, 0.09, 0.28, 0.20, 0.18)
    return _normalize_density(np.maximum(moon, 0.0) + horizon + clouds + stars + beacon + glow)


def _harbor_light(size: int, rng: np.random.Generator) -> np.ndarray:
    xx, yy = _mesh(size)
    image = 1.45 * _common_beacon(xx, yy, x_shift=0.0, scale=1.0)
    image += _line_density(xx, yy, (-0.95, 0.62), (0.95, 0.60), 0.045, 0.38)
    image += _line_density(xx, yy, (-0.95, 0.76), (0.95, 0.80), 0.040, 0.28)
    image += _line_density(xx, yy, (-0.90, 0.91), (0.90, 0.86), 0.036, 0.22)
    image += _gaussian(xx, yy, -0.30, 0.66, 0.08, 0.025, 0.22)
    image += _gaussian(xx, yy, 0.42, 0.75, 0.10, 0.030, 0.24)
    image += 0.30 * _star_field(xx, yy, rng, 12, 1.0)
    return _normalize_density(image)


def _city_glow(size: int, rng: np.random.Generator) -> np.ndarray:
    xx, yy = _mesh(size)
    image = np.zeros_like(xx)
    xs = np.linspace(-0.82, 0.82, 9)
    for idx, cx in enumerate(xs):
        height = 0.30 + 0.20 * np.sin(idx * 1.7) + rng.uniform(-0.03, 0.06)
        cy = 0.82 - height / 2.0
        width = 0.10 + rng.uniform(-0.015, 0.030)
        image += _soft_box(xx, yy, cx, cy, width, height, 0.018, 0.55)
        for wy in np.linspace(cy - height * 0.28, cy + height * 0.32, 3):
            image += _gaussian(xx, yy, cx + rng.uniform(-0.025, 0.025), wy, 0.015, 0.018, rng.uniform(0.18, 0.42))
    image += _gaussian(xx, yy, -0.18, 0.44, 0.22, 0.16, 0.65)
    image += _gaussian(xx, yy, 0.35, 0.36, 0.18, 0.15, 0.52)
    image += 0.58 * _common_beacon(xx, yy, x_shift=-0.05, scale=0.70)
    image += _line_density(xx, yy, (-0.90, 0.72), (0.92, 0.73), 0.030, 0.25)
    return _normalize_density(image)


def _aurora(size: int, rng: np.random.Generator) -> np.ndarray:
    xx, yy = _mesh(size)
    image = np.zeros_like(xx)
    for phase, amp, width in [(-0.55, 0.85, 0.045), (0.10, 0.65, 0.055), (0.55, 0.55, 0.050)]:
        center = -0.42 + 0.16 * np.sin(4.2 * xx + phase)
        curtain = np.exp(-0.5 * ((yy - center) / width) ** 2)
        falloff = np.exp(-((yy + 0.22) / 0.80) ** 2)
        image += amp * curtain * falloff
    image += 0.55 * _star_field(xx, yy, rng, 32, 1.0)
    image += 0.42 * _common_beacon(xx, yy, x_shift=0.12, scale=0.65)
    image += _gaussian(xx, yy, 0.12, 0.10, 0.25, 0.22, 0.25)
    return _normalize_density(image)


def make_scene_sources(size: int, seed: int) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(int(seed))
    names = ["moonlit sky", "harbor light", "city glow", "aurora"]
    images = [
        _moonlit_sky(size, np.random.default_rng(rng.integers(0, 2**32 - 1))),
        _harbor_light(size, np.random.default_rng(rng.integers(0, 2**32 - 1))),
        _city_glow(size, np.random.default_rng(rng.integers(0, 2**32 - 1))),
        _aurora(size, np.random.default_rng(rng.integers(0, 2**32 - 1))),
    ]
    return names, np.stack(images, axis=0)


def _allocate_counts(total: int, proportions: list[float]) -> list[int]:
    values = np.asarray(proportions, dtype=np.float64)
    values = values / float(values.sum())
    counts = np.floor(values * int(total)).astype(int)
    while int(counts.sum()) < int(total):
        counts[int(np.argmax(values * int(total) - counts))] += 1
    return [int(item) for item in counts]


def _sample_box(
    rng: np.random.Generator,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    count: int,
) -> np.ndarray:
    center_arr = np.asarray(center, dtype=np.float64)
    size_arr = np.asarray(size, dtype=np.float64)
    return center_arr[None, :] + (rng.random((int(count), 3)) - 0.5) * size_arr[None, :]


def _sample_ellipsoid(
    rng: np.random.Generator,
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    count: int,
) -> np.ndarray:
    directions = rng.normal(size=(int(count), 3))
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    radius_scale = rng.random((int(count), 1)) ** (1.0 / 3.0)
    return np.asarray(center, dtype=np.float64)[None, :] + directions * radius_scale * np.asarray(radii)[None, :]


def _normalize_pointcloud(points: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    center = 0.5 * (values.min(axis=0) + values.max(axis=0))
    centered = values - center[None, :]
    scale = max(float(np.max(np.abs(centered))), 1e-12)
    return 0.86 * centered / scale


def _rotate_y(points: np.ndarray, angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    matrix = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return np.asarray(points, dtype=np.float64) @ matrix.T


def _vehicle_cloud(rng: np.random.Generator, count: int, *, stretch: float, cabin_shift: float, angle: float) -> np.ndarray:
    counts = _allocate_counts(int(count), [0.43, 0.16, 0.25, 0.08, 0.08])
    body = _sample_box(rng, (0.0, -0.05, 0.0), (1.42 * stretch, 0.34, 0.56), counts[0])
    cabin = _sample_box(rng, (-0.08 + cabin_shift, 0.22, 0.0), (0.54 * stretch, 0.42, 0.48), counts[1])
    wheel_centers = [(-0.46 * stretch, -0.29, -0.25), (-0.46 * stretch, -0.29, 0.25), (0.46 * stretch, -0.29, -0.25), (0.46 * stretch, -0.29, 0.25)]
    wheel_counts = _allocate_counts(counts[2], [1.0, 1.0, 1.0, 1.0])
    wheels = [
        _sample_ellipsoid(rng, center, (0.14, 0.14, 0.055), wheel_count)
        for center, wheel_count in zip(wheel_centers, wheel_counts, strict=True)
    ]
    front = _sample_box(rng, (0.69 * stretch, -0.02, 0.0), (0.24 * stretch, 0.24, 0.50), counts[3])
    rear = _sample_box(rng, (-0.69 * stretch, -0.03, 0.0), (0.22 * stretch, 0.25, 0.50), counts[4])
    cloud = np.concatenate([body, cabin, front, rear, *wheels], axis=0)
    cloud = _rotate_y(cloud, angle)
    cloud += rng.normal(scale=0.018, size=cloud.shape)
    return _normalize_pointcloud(cloud)


def _chair_cloud(rng: np.random.Generator, count: int) -> np.ndarray:
    counts = _allocate_counts(int(count), [0.24, 0.30, 0.30, 0.16])
    seat = _sample_box(rng, (0.08, -0.02, 0.0), (0.74, 0.12, 0.70), counts[0])
    back = _sample_box(rng, (-0.31, 0.38, 0.0), (0.12, 0.92, 0.70), counts[1])
    leg_centers = [(-0.24, -0.44, -0.26), (-0.24, -0.44, 0.26), (0.40, -0.44, -0.26), (0.40, -0.44, 0.26)]
    leg_counts = _allocate_counts(counts[2], [1.0, 1.0, 1.0, 1.0])
    legs = [_sample_box(rng, center, (0.08, 0.78, 0.08), leg_count) for center, leg_count in zip(leg_centers, leg_counts, strict=True)]
    brace_left = _sample_box(rng, (0.08, -0.30, -0.27), (0.70, 0.055, 0.055), counts[3] // 2)
    brace_right = _sample_box(rng, (0.08, -0.30, 0.27), (0.70, 0.055, 0.055), counts[3] - counts[3] // 2)
    cloud = np.concatenate([seat, back, brace_left, brace_right, *legs], axis=0)
    cloud = _rotate_y(cloud, -0.18)
    cloud += rng.normal(scale=0.016, size=cloud.shape)
    return _normalize_pointcloud(cloud)


def _airplane_cloud(
    rng: np.random.Generator,
    count: int,
    *,
    biplane: bool,
    wing_span: float,
    angle: float,
) -> np.ndarray:
    proportions = [0.36, 0.30, 0.12, 0.12, 0.10] if not biplane else [0.30, 0.24, 0.22, 0.12, 0.12]
    counts = _allocate_counts(int(count), proportions)
    fuselage = _sample_ellipsoid(rng, (0.0, 0.0, 0.0), (0.92, 0.105, 0.105), counts[0])
    wing = _sample_box(rng, (0.03, -0.01, 0.0), (0.22, 0.045, wing_span), counts[1])
    if biplane:
        second_wing = _sample_box(rng, (0.03, 0.18, 0.0), (0.20, 0.045, 0.90 * wing_span), counts[2])
    else:
        second_wing = _sample_box(rng, (-0.62, 0.03, 0.0), (0.12, 0.035, 0.52), counts[2])
    tail = _sample_box(rng, (-0.67, 0.08, 0.0), (0.16, 0.22, 0.16), counts[3])
    nose = _sample_ellipsoid(rng, (0.78, 0.0, 0.0), (0.13, 0.09, 0.09), counts[4])
    cloud = np.concatenate([fuselage, wing, second_wing, tail, nose], axis=0)
    cloud = _rotate_y(cloud, angle)
    cloud += rng.normal(scale=0.014, size=cloud.shape)
    return _normalize_pointcloud(cloud)


def _table_cloud(rng: np.random.Generator, count: int) -> np.ndarray:
    counts = _allocate_counts(int(count), [0.46, 0.42, 0.12])
    top = _sample_box(rng, (0.0, 0.13, 0.0), (0.92, 0.10, 0.72), counts[0])
    leg_centers = [(-0.36, -0.32, -0.26), (-0.36, -0.32, 0.26), (0.36, -0.32, -0.26), (0.36, -0.32, 0.26)]
    leg_counts = _allocate_counts(counts[1], [1.0, 1.0, 1.0, 1.0])
    legs = [_sample_box(rng, center, (0.08, 0.82, 0.08), leg_count) for center, leg_count in zip(leg_centers, leg_counts, strict=True)]
    brace = _sample_box(rng, (0.0, -0.18, 0.0), (0.72, 0.055, 0.055), counts[2])
    cloud = np.concatenate([top, brace, *legs], axis=0)
    cloud = _rotate_y(cloud, 0.22)
    cloud += rng.normal(scale=0.014, size=cloud.shape)
    return _normalize_pointcloud(cloud)


def _make_vehicle_chair_sources(source_points: int, rng: np.random.Generator) -> tuple[list[str], np.ndarray]:
    names = ["car 1", "car 2", "car 3", "chair (outlier)"]
    clouds = [
        _vehicle_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points), stretch=1.00, cabin_shift=-0.04, angle=-0.10),
        _vehicle_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points), stretch=0.92, cabin_shift=0.08, angle=0.18),
        _vehicle_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points), stretch=1.08, cabin_shift=0.01, angle=0.02),
        _chair_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points)),
    ]
    return names, np.stack(clouds, axis=0)


def _make_vehicle_sources(source_points: int, rng: np.random.Generator) -> tuple[list[str], np.ndarray]:
    names = ["car 1", "car 2", "car 3", "car 4"]
    clouds = [
        _vehicle_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points), stretch=1.00, cabin_shift=-0.04, angle=-0.10),
        _vehicle_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points), stretch=0.92, cabin_shift=0.08, angle=0.18),
        _vehicle_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points), stretch=1.08, cabin_shift=0.01, angle=0.02),
        _vehicle_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points), stretch=0.98, cabin_shift=0.04, angle=-0.18),
    ]
    return names, np.stack(clouds, axis=0)


def _make_planes_biplane_sources(source_points: int, rng: np.random.Generator) -> tuple[list[str], np.ndarray]:
    names = ["plane 1", "plane 2", "plane 3", "biplane outlier"]
    clouds = [
        _airplane_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points), biplane=False, wing_span=1.00, angle=-0.08),
        _airplane_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points), biplane=False, wing_span=0.88, angle=0.12),
        _airplane_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points), biplane=False, wing_span=1.08, angle=0.02),
        _airplane_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points), biplane=True, wing_span=0.96, angle=-0.16),
    ]
    return names, np.stack(clouds, axis=0)


def _make_chairs_table_sources(source_points: int, rng: np.random.Generator) -> tuple[list[str], np.ndarray]:
    names = ["chair 1", "chair 2", "chair 3", "table outlier"]
    clouds = [
        _rotate_y(_chair_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points)), -0.05),
        _rotate_y(_chair_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points)), 0.14),
        _rotate_y(_chair_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points)), -0.18),
        _table_cloud(np.random.default_rng(rng.integers(0, 2**32 - 1)), int(source_points)),
    ]
    return names, np.stack(clouds, axis=0)


def make_pointcloud_sources(source_points: int, seed: int, scenario: str = "vehicles") -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(int(seed))
    key = str(scenario).lower().strip().replace("_", "-")
    if key == "vehicles":
        return _make_vehicle_sources(int(source_points), rng)
    if key == "vehicles-chair":
        return _make_vehicle_chair_sources(int(source_points), rng)
    if key == "planes-biplane":
        return _make_planes_biplane_sources(int(source_points), rng)
    if key == "chairs-table":
        return _make_chairs_table_sources(int(source_points), rng)
    return _make_vehicle_sources(int(source_points), rng)


@dataclass(frozen=True)
class SceneRound:
    round_idx: int
    before_local: np.ndarray
    after_local: np.ndarray
    after_gossip: np.ndarray
    consensus_support: np.ndarray
    residual: float
    objective: float


@dataclass(frozen=True)
class SceneSimulation:
    names: list[str]
    source_images: np.ndarray
    adjacency: np.ndarray
    weights: np.ndarray
    initial_supports: np.ndarray
    local_targets: np.ndarray
    local_source_ids: np.ndarray
    rounds: list[SceneRound]


@dataclass(frozen=True)
class ObjectiveCurveStatistics:
    seeds: tuple[int, ...]
    network_samples: np.ndarray
    centralized_samples: np.ndarray
    network_mean: np.ndarray
    network_std: np.ndarray
    centralized_mean: np.ndarray
    centralized_std: np.ndarray


def _summarize_objective_curves(
    seeds: Iterable[int],
    network_curves: Iterable[np.ndarray],
    centralized_curves: Iterable[np.ndarray],
) -> ObjectiveCurveStatistics:
    resolved_seeds = tuple(int(seed) for seed in seeds)
    if not resolved_seeds:
        raise ValueError("at least one curve seed is required")
    if len(set(resolved_seeds)) != len(resolved_seeds):
        raise ValueError("curve seeds must be distinct")

    network_values = [np.asarray(values, dtype=np.float64) for values in network_curves]
    centralized_values = [np.asarray(values, dtype=np.float64) for values in centralized_curves]
    if len(network_values) != len(resolved_seeds) or len(centralized_values) != len(resolved_seeds):
        raise ValueError("each curve seed must provide one decentralized and one centralized trajectory")
    try:
        network_samples = np.stack(network_values, axis=0)
        centralized_samples = np.stack(centralized_values, axis=0)
    except ValueError as exc:
        raise ValueError("all objective trajectories must have matching lengths") from exc
    if network_samples.ndim != 2 or centralized_samples.ndim != 2:
        raise ValueError("objective trajectories must be one-dimensional")
    if network_samples.shape != centralized_samples.shape:
        raise ValueError("decentralized and centralized objective trajectories must have matching shapes")
    if not np.all(np.isfinite(network_samples)) or not np.all(np.isfinite(centralized_samples)):
        raise ValueError("objective trajectories must be finite")

    ddof = 1 if len(resolved_seeds) > 1 else 0
    return ObjectiveCurveStatistics(
        seeds=resolved_seeds,
        network_samples=network_samples,
        centralized_samples=centralized_samples,
        network_mean=np.mean(network_samples, axis=0),
        network_std=np.std(network_samples, axis=0, ddof=ddof),
        centralized_mean=np.mean(centralized_samples, axis=0),
        centralized_std=np.std(centralized_samples, axis=0, ddof=ddof),
    )


def _sample_points_from_density(density: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    image = np.asarray(density, dtype=np.float64)
    probabilities = np.clip(image.ravel(), 0.0, None)
    total = float(probabilities.sum())
    if total <= 0.0:
        probabilities = np.full(probabilities.size, 1.0 / float(probabilities.size), dtype=np.float64)
    else:
        probabilities = probabilities / total
    indices = rng.choice(probabilities.size, size=int(count), replace=True, p=probabilities)
    rows, cols = np.unravel_index(indices, image.shape)
    jitter = rng.uniform(-0.45, 0.45, size=(int(count), 2))
    denom = max(int(image.shape[0]) - 1, 1)
    x = 2.0 * (cols.astype(np.float64) + jitter[:, 0]) / float(denom) - 1.0
    y = 2.0 * (rows.astype(np.float64) + jitter[:, 1]) / float(denom) - 1.0
    points = np.column_stack([x, y])
    return np.clip(points, -0.98, 0.98)


def _shared_ordered_initial_support(count: int) -> np.ndarray:
    atom_ids = np.arange(int(count), dtype=np.float64)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    radius = 0.40 * np.sqrt((atom_ids + 0.5) / max(float(count), 1.0))
    angle = atom_ids * golden_angle
    support = np.column_stack([radius * np.cos(angle), 0.12 + radius * np.sin(angle)])
    order = np.lexsort((support[:, 0], support[:, 1]))
    return support[order]


def _shared_ordered_initial_pointcloud_support(count: int) -> np.ndarray:
    atom_ids = np.arange(int(count), dtype=np.float64)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    y_coord = 1.0 - 2.0 * (atom_ids + 0.5) / max(float(count), 1.0)
    radius = np.sqrt(np.maximum(1.0 - y_coord**2, 0.0))
    theta = atom_ids * golden_angle
    support = 0.30 * np.column_stack([radius * np.cos(theta), y_coord, radius * np.sin(theta)])
    order = np.lexsort((support[:, 2], support[:, 0], support[:, 1]))
    return support[order]


def _local_measure_from_cloud(
    points: np.ndarray,
    rng: np.random.Generator,
    *,
    node_id: int,
) -> np.ndarray:
    sample = np.asarray(points, dtype=np.float64).copy()
    angle = rng.normal(loc=0.0, scale=0.055)
    sample = _rotate_y(sample, float(angle))
    scale = 1.0 + rng.normal(loc=0.0, scale=0.030, size=(1, 3))
    sample *= scale
    sample += rng.normal(scale=0.018, size=sample.shape)
    sample += np.array(
        [
            0.025 * np.sin(0.9 * float(node_id)),
            0.018 * np.cos(1.3 * float(node_id)),
            0.022 * np.sin(1.7 * float(node_id)),
        ],
        dtype=np.float64,
    )
    return np.clip(sample, -0.98, 0.98)


def _ring_plus_shortcuts_adjacency(num_nodes: int) -> np.ndarray:
    n = int(num_nodes)
    adjacency = np.zeros((n, n), dtype=np.float64)
    for node in range(n):
        adjacency[node, (node - 1) % n] = 1.0
        adjacency[node, (node + 1) % n] = 1.0
    shortcut_count = max(1, n // 4)
    step = max(2, n // 2)
    added = 0
    cursor = 0
    while added < shortcut_count and cursor < 3 * n:
        i = cursor % n
        j = (i + step) % n
        cursor += 1
        if i == j or adjacency[i, j] > 0.0:
            continue
        adjacency[i, j] = 1.0
        adjacency[j, i] = 1.0
        added += 1
    return adjacency


def _exponential_adjacency(num_nodes: int) -> np.ndarray:
    n = int(num_nodes)
    adjacency = np.zeros((n, n), dtype=np.float64)
    if n <= 1:
        return adjacency
    offset = 1
    while offset < n:
        for node in range(n):
            for neighbor in ((node + offset) % n, (node - offset) % n):
                if neighbor != node:
                    adjacency[node, neighbor] = 1.0
                    adjacency[neighbor, node] = 1.0
        offset *= 2
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def _make_adjacency(num_nodes: int, topology: str) -> np.ndarray:
    n = int(num_nodes)
    key = str(topology).lower().replace("_", "-")
    if key == "fully-connected":
        return np.ones((n, n), dtype=np.float64) - np.eye(n, dtype=np.float64)
    if key == "exponential":
        return _exponential_adjacency(n)
    if key == "ring":
        adjacency = np.zeros((n, n), dtype=np.float64)
        for node in range(n):
            adjacency[node, (node - 1) % n] = 1.0
            adjacency[node, (node + 1) % n] = 1.0
        return adjacency
    return _ring_plus_shortcuts_adjacency(n)


def _metropolis_mixing(adjacency: np.ndarray) -> np.ndarray:
    adjacency = np.asarray(adjacency, dtype=np.float64)
    degrees = adjacency.sum(axis=1)
    matrix = np.zeros_like(adjacency)
    for i in range(adjacency.shape[0]):
        for j in range(adjacency.shape[1]):
            if adjacency[i, j] > 0.0:
                matrix[i, j] = 1.0 / (1.0 + max(float(degrees[i]), float(degrees[j])))
    row_sums = matrix.sum(axis=1)
    for i in range(adjacency.shape[0]):
        matrix[i, i] = 1.0 - float(row_sums[i])
    return matrix


def _graph_positions(num_nodes: int) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, int(num_nodes), endpoint=False)
    return np.column_stack([0.5 + 0.36 * np.cos(angles), 0.5 + 0.36 * np.sin(angles)])


def _local_ot_projection(
    current: np.ndarray,
    target: np.ndarray,
    *,
    solver: str,
    sinkhorn_reg: float,
) -> np.ndarray:
    count = int(current.shape[0])
    weights = np.full(count, 1.0 / float(count), dtype=np.float64)
    target_count = int(target.shape[0])
    target_weights = np.full(target_count, 1.0 / float(target_count), dtype=np.float64)
    cost = ot.dist(current, target, metric="sqeuclidean")
    if str(solver) == "emd":
        plan = np.asarray(ot.emd(weights, target_weights, cost), dtype=np.float64)
    else:
        plan = np.asarray(
            ot.sinkhorn(
                weights,
                target_weights,
                cost,
                reg=float(sinkhorn_reg),
                numItermax=220,
                stopThr=1e-7,
                warn=False,
            ),
            dtype=np.float64,
        )
    row_mass = np.maximum(plan.sum(axis=1, keepdims=True), 1e-12)
    return plan @ target / row_mass


def _support_consensus_residual(supports: np.ndarray) -> float:
    mean_support = supports.mean(axis=0)
    return float(np.mean(np.sum((supports - mean_support[None, :, :]) ** 2, axis=(1, 2))))


def _set_adaptive_objective_ylim(ax: plt.Axes, *series: np.ndarray) -> None:
    arrays = [np.asarray(values, dtype=np.float64).ravel() for values in series if np.asarray(values).size]
    if not arrays:
        return
    values = np.concatenate(arrays)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    ymin = float(np.min(values))
    ymax = float(np.max(values))
    span = max(ymax - ymin, max(abs(ymax), 1.0) * 1e-3)
    ax.set_ylim(max(0.0, ymin - 0.10 * span), ymax + 0.10 * span)


def _estimated_network_ot_objective(
    supports: np.ndarray,
    local_targets: np.ndarray,
    *,
    solver: str,
    sinkhorn_reg: float,
) -> float:
    count = int(supports.shape[1])
    weights = np.full(count, 1.0 / float(count), dtype=np.float64)
    total = 0.0
    for node in range(int(supports.shape[0])):
        target_count = int(local_targets[node].shape[0])
        target_weights = np.full(target_count, 1.0 / float(target_count), dtype=np.float64)
        cost = ot.dist(supports[node], local_targets[node], metric="sqeuclidean")
        if str(solver) == "emd":
            total += float(ot.emd2(weights, target_weights, cost))
        else:
            total += float(
                ot.sinkhorn2(
                    weights,
                    target_weights,
                    cost,
                    reg=float(sinkhorn_reg),
                    numItermax=200,
                    stopThr=1e-6,
                    warn=False,
                )
            )
    return total / float(supports.shape[0])


def run_decentralized_scene_simulation(
    names: list[str],
    sources: np.ndarray,
    *,
    num_nodes: int,
    num_support: int,
    rounds: int,
    gossip_steps: int,
    eta: float,
    topology: str,
    solver: str,
    sinkhorn_reg: float,
    seed: int,
) -> SceneSimulation:
    rng = np.random.default_rng(int(seed) + 2027)
    source_count = int(sources.shape[0])
    local_source_ids = np.asarray([node % source_count for node in range(int(num_nodes))], dtype=np.int64)
    local_targets = np.stack(
        [
            _sample_points_from_density(
                sources[int(source_id)],
                int(num_support),
                np.random.default_rng(rng.integers(0, 2**32 - 1)),
            )
            for source_id in local_source_ids
        ],
        axis=0,
    )
    initial = _shared_ordered_initial_support(int(num_support))
    supports = np.repeat(initial[None, :, :], int(num_nodes), axis=0)
    adjacency = _make_adjacency(int(num_nodes), topology)
    mixing = _metropolis_mixing(adjacency)
    history: list[SceneRound] = []
    for round_idx in range(int(rounds)):
        before = supports.copy()
        after_local = np.empty_like(before)
        for node in range(int(num_nodes)):
            projection = _local_ot_projection(
                before[node],
                local_targets[node],
                solver=solver,
                sinkhorn_reg=float(sinkhorn_reg),
            )
            after_local[node] = before[node] + float(eta) * (projection - before[node])
        after_gossip = after_local.copy()
        for _ in range(max(1, int(gossip_steps))):
            after_gossip = np.einsum("ij,jkd->ikd", mixing, after_gossip)
        supports = after_gossip
        consensus = supports.mean(axis=0)
        history.append(
            SceneRound(
                round_idx=round_idx,
                before_local=before,
                after_local=after_local,
                after_gossip=after_gossip,
                consensus_support=consensus,
                residual=_support_consensus_residual(after_gossip),
                objective=_estimated_network_ot_objective(
                    after_gossip,
                    local_targets,
                    solver=solver,
                    sinkhorn_reg=float(sinkhorn_reg),
                ),
            )
        )
    return SceneSimulation(
        names=names,
        source_images=sources,
        adjacency=adjacency,
        weights=np.full(int(num_support), 1.0 / float(num_support), dtype=np.float64),
        initial_supports=np.repeat(initial[None, :, :], int(num_nodes), axis=0),
        local_targets=local_targets,
        local_source_ids=local_source_ids,
        rounds=history,
    )


def run_decentralized_pointcloud_simulation(
    names: list[str],
    sources: np.ndarray,
    *,
    num_nodes: int,
    num_support: int,
    rounds: int,
    gossip_steps: int,
    eta: float,
    topology: str,
    solver: str,
    sinkhorn_reg: float,
    seed: int,
) -> SceneSimulation:
    rng = np.random.default_rng(int(seed) + 8081)
    n = int(num_nodes)
    source_count = int(sources.shape[0])
    has_outlier = any("outlier" in name.lower() for name in names)
    if n <= 1:
        local_source_ids = np.zeros(n, dtype=np.int64)
    elif has_outlier and source_count >= 4:
        local_source_ids = np.asarray([node % (source_count - 1) for node in range(n)], dtype=np.int64)
        local_source_ids[-1] = source_count - 1
    else:
        local_source_ids = np.asarray([node % source_count for node in range(n)], dtype=np.int64)
    local_targets = np.stack(
        [
            _local_measure_from_cloud(
                sources[int(source_id)],
                np.random.default_rng(rng.integers(0, 2**32 - 1)),
                node_id=node_id,
            )
            for node_id, source_id in enumerate(local_source_ids)
        ],
        axis=0,
    )
    initial = _shared_ordered_initial_pointcloud_support(int(num_support))
    supports = np.repeat(initial[None, :, :], n, axis=0)
    adjacency = _make_adjacency(n, topology)
    mixing = _metropolis_mixing(adjacency)
    history: list[SceneRound] = []
    for round_idx in range(int(rounds)):
        before = supports.copy()
        after_local = np.empty_like(before)
        for node in range(n):
            projection = _local_ot_projection(
                before[node],
                local_targets[node],
                solver=solver,
                sinkhorn_reg=float(sinkhorn_reg),
            )
            after_local[node] = before[node] + float(eta) * (projection - before[node])
        after_gossip = after_local.copy()
        for _ in range(max(1, int(gossip_steps))):
            after_gossip = np.einsum("ij,jkd->ikd", mixing, after_gossip)
        supports = after_gossip
        consensus = supports.mean(axis=0)
        history.append(
            SceneRound(
                round_idx=round_idx,
                before_local=before,
                after_local=after_local,
                after_gossip=after_gossip,
                consensus_support=consensus,
                residual=_support_consensus_residual(after_gossip),
                objective=_estimated_network_ot_objective(
                    after_gossip,
                    local_targets,
                    solver=solver,
                    sinkhorn_reg=float(sinkhorn_reg),
                ),
            )
        )
    return SceneSimulation(
        names=names,
        source_images=sources,
        adjacency=adjacency,
        weights=np.full(int(num_support), 1.0 / float(num_support), dtype=np.float64),
        initial_supports=np.repeat(initial[None, :, :], n, axis=0),
        local_targets=local_targets,
        local_source_ids=local_source_ids,
        rounds=history,
    )


def run_centralized_pointcloud_reference(
    local_targets: np.ndarray,
    initial_support: np.ndarray,
    *,
    rounds: int,
) -> list[np.ndarray]:
    support = np.asarray(initial_support, dtype=np.float64).copy()
    history = [support.copy()]
    locations = [np.asarray(local_targets[node], dtype=np.float64) for node in range(int(local_targets.shape[0]))]
    support_weights = np.full(support.shape[0], 1.0 / float(support.shape[0]), dtype=np.float64)
    measure_weights = [
        np.full(points.shape[0], 1.0 / float(points.shape[0]), dtype=np.float64)
        for points in locations
    ]
    barycenter_weights = np.full(len(locations), 1.0 / float(len(locations)), dtype=np.float64)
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


def _consensus_support_objective(
    support: np.ndarray,
    simulation: SceneSimulation,
    *,
    solver: str,
    sinkhorn_reg: float,
) -> float:
    supports = np.repeat(np.asarray(support, dtype=np.float64)[None, :, :], simulation.local_targets.shape[0], axis=0)
    return _estimated_network_ot_objective(
        supports,
        simulation.local_targets,
        solver=str(solver),
        sinkhorn_reg=float(sinkhorn_reg),
    )


def _centralized_reference_objectives(
    simulation: SceneSimulation,
    centralized_history: list[np.ndarray],
    *,
    total_rounds: int,
    solver: str,
    sinkhorn_reg: float,
) -> np.ndarray:
    values = [
        _consensus_support_objective(
            _centralized_support_at(centralized_history, round_idx, int(total_rounds)),
            simulation,
            solver=str(solver),
            sinkhorn_reg=float(sinkhorn_reg),
        )
        for round_idx in range(1, int(total_rounds) + 1)
    ]
    return np.asarray(values, dtype=np.float64)


def _network_consensus_objectives(
    simulation: SceneSimulation,
    *,
    solver: str,
    sinkhorn_reg: float,
) -> np.ndarray:
    values = [
        _consensus_support_objective(
            item.consensus_support,
            simulation,
            solver=str(solver),
            sinkhorn_reg=float(sinkhorn_reg),
        )
        for item in simulation.rounds
    ]
    return np.asarray(values, dtype=np.float64)


def _colorize(image: np.ndarray, palette_name: str, gamma: float = 0.58) -> np.ndarray:
    values = np.asarray(image, dtype=np.float64)
    values = values - values.min()
    if float(values.max()) > 0.0:
        values = values / float(values.max())
    values = np.clip(values, 0.0, 1.0) ** gamma
    palette = np.asarray(PALETTES[palette_name], dtype=np.float64)
    stops = np.linspace(0.0, 1.0, len(palette))
    channels = [np.interp(values, stops, palette[:, channel]) for channel in range(3)]
    return np.clip(np.stack(channels, axis=-1), 0.0, 1.0)


def _wasserstein_barycenter(
    sources: np.ndarray,
    weights: np.ndarray,
    *,
    reg: float,
    max_iter: int,
) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / max(float(weights.sum()), 1e-12)
    try:
        barycenter = ot.bregman.convolutional_barycenter2d(
            sources,
            reg=float(reg),
            weights=weights,
            numItermax=int(max_iter),
            stopThr=5e-5,
            warn=False,
        )
    except Exception:
        barycenter = np.tensordot(weights, sources, axes=(0, 0))
    return _normalize_density(barycenter)


def _weight_path(num_frames: int) -> list[np.ndarray]:
    count = max(1, int(num_frames))
    if count == 1:
        return [np.full(4, 0.25, dtype=np.float64)]
    anchors = [
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64),
        np.full(4, 0.25, dtype=np.float64),
    ]
    weights: list[np.ndarray] = []
    for frame_idx in range(count):
        t = frame_idx / float(count - 1)
        scaled = t * float(len(anchors) - 1)
        left = min(int(np.floor(scaled)), len(anchors) - 2)
        local_t = scaled - float(left)
        weights.append((1.0 - local_t) * anchors[left] + local_t * anchors[left + 1])
    return weights


def _figure_to_image(fig: plt.Figure) -> Image.Image:
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    buffer = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return Image.fromarray(buffer.reshape((height, width, 4)), mode="RGBA").convert("RGB")


def _trim_background_border(image: Image.Image, *, padding_x: int = 24, padding_y: int = 16) -> Image.Image:
    """Crop uniform paper background while preserving rendered component sizes."""
    rgb = image.convert("RGB")
    values = np.asarray(rgb, dtype=np.int16)
    background = np.asarray(mcolors.to_rgb(PAPER_BG), dtype=np.float64)
    background_rgb = np.round(255.0 * background).astype(np.int16)
    distance = np.max(np.abs(values - background_rgb[None, None, :]), axis=2)
    mask = distance > 3
    if not bool(np.any(mask)):
        return rgb
    rows, cols = np.where(mask)
    left = max(int(cols.min()) - int(padding_x), 0)
    top = max(int(rows.min()) - int(padding_y), 0)
    right = min(int(cols.max()) + int(padding_x) + 1, rgb.width)
    bottom = min(int(rows.max()) + int(padding_y) + 1, rgb.height)
    return rgb.crop((left, top, right, bottom))


def _replace_final_objective_panel(
    frozen_image: Image.Image,
    updated_image: Image.Image,
) -> Image.Image:
    frozen_rgb = frozen_image.convert("RGB")
    updated_rgb = updated_image.convert("RGB")
    if frozen_rgb.size != updated_rgb.size:
        raise ValueError("frozen and updated final figures must have matching dimensions")
    split_x = int(round(float(updated_rgb.width) * FINAL_OBJECTIVE_PANEL_LEFT_FRACTION))
    merged = frozen_rgb.copy()
    merged.paste(updated_rgb.crop((split_x, 0, updated_rgb.width, updated_rgb.height)), (split_x, 0))
    return merged


def _hide_axes(axes: Iterable[plt.Axes]) -> None:
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)


def _render_support_density(points: np.ndarray, image_size: int, bandwidth: float) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, int(image_size), dtype=np.float64)
    xx, yy = np.meshgrid(axis, axis)
    image = np.zeros((int(image_size), int(image_size)), dtype=np.float64)
    sigma = max(float(bandwidth), 1e-4)
    for x_coord, y_coord in np.asarray(points, dtype=np.float64):
        image += np.exp(-0.5 * (((xx - x_coord) / sigma) ** 2 + ((yy - y_coord) / sigma) ** 2))
    max_value = float(image.max())
    return image / max_value if max_value > 0.0 else image


def _support_rgb(points: np.ndarray, *, image_size: int, bandwidth: float) -> np.ndarray:
    density = _render_support_density(points, image_size=int(image_size), bandwidth=float(bandwidth))
    return _colorize(density, "consensus dreamscape", gamma=0.66)


def _simulation_frame_states(simulation: SceneSimulation) -> list[tuple[str, int, int, np.ndarray, np.ndarray]]:
    initial_consensus = simulation.initial_supports.mean(axis=0)
    states = [
        ("Shared ordered initialization", 0, 0, simulation.initial_supports, initial_consensus),
    ]
    for item in simulation.rounds:
        round_number = int(item.round_idx) + 1
        states.append(("Local OT projection", round_number, int(item.round_idx), item.after_local, item.after_local.mean(axis=0)))
        states.append(("Neighbor gossip", round_number, round_number, item.after_gossip, item.consensus_support))
    return states


def _draw_algorithm_graph(
    ax: plt.Axes,
    *,
    simulation: SceneSimulation,
    supports: np.ndarray,
    image_size: int,
    bandwidth: float,
    is_gossip: bool,
) -> None:
    positions = _graph_positions(simulation.adjacency.shape[0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    edge_color = "#2563eb" if is_gossip else "#8892a0"
    edge_width = 2.8 if is_gossip else 1.5
    edge_alpha = 0.82 if is_gossip else 0.38
    for i in range(simulation.adjacency.shape[0]):
        for j in range(i + 1, simulation.adjacency.shape[1]):
            if simulation.adjacency[i, j] > 0.0:
                ax.plot(
                    [positions[i, 0], positions[j, 0]],
                    [positions[i, 1], positions[j, 1]],
                    color=edge_color,
                    linewidth=edge_width,
                    alpha=edge_alpha,
                    zorder=1,
                )
    ax.scatter(positions[:, 0], positions[:, 1], s=95, color="#111827", zorder=2)
    thumb_size = 0.205 if simulation.adjacency.shape[0] <= 8 else 0.165
    for node_id, position in enumerate(positions):
        inset = ax.inset_axes(
            [position[0] - thumb_size / 2.0, position[1] - thumb_size / 2.0, thumb_size, thumb_size],
            transform=ax.transAxes,
            zorder=3,
        )
        inset.imshow(
            _support_rgb(supports[node_id], image_size=int(image_size), bandwidth=float(bandwidth)),
            interpolation="bicubic",
        )
        inset.set_xticks([])
        inset.set_yticks([])
        for spine in inset.spines.values():
            spine.set_color("#111827")
            spine.set_linewidth(1.0)


def _render_algorithm_frame(
    simulation: SceneSimulation,
    phase: str,
    round_number: int,
    completed_rounds: int,
    supports: np.ndarray,
    consensus_support: np.ndarray,
    *,
    image_size: int,
    bandwidth: float,
    dpi: int,
) -> Image.Image:
    total_rounds = len(simulation.rounds)
    objectives = np.asarray([item.objective for item in simulation.rounds], dtype=np.float64)
    fig = plt.figure(figsize=(13.2, 7.45), dpi=int(dpi), facecolor="#f7f7f4")
    grid = fig.add_gridspec(
        2,
        3,
        left=0.035,
        right=0.985,
        bottom=0.075,
        top=0.835,
        width_ratios=[0.95, 1.18, 1.28],
        height_ratios=[1.0, 0.30],
        wspace=0.105,
        hspace=0.220,
    )
    title = "Shared ordered initialization" if round_number == 0 else f"Round {round_number}/{total_rounds}: {phase}"
    fig.text(0.5, 0.968, "Decentralized scene barycenter", ha="center", va="top", fontsize=20, fontweight="bold", color="#151515")
    fig.text(0.5, 0.928, f"Interpolate-then-Gossip | {title}", ha="center", va="top", fontsize=13, color="#30343b")

    local_grid = grid[0, 0].subgridspec(2, 2, wspace=0.045, hspace=0.125)
    local_axes = [fig.add_subplot(local_grid[row, col]) for row in range(2) for col in range(2)]
    for ax, name, source in zip(local_axes, simulation.names, simulation.source_images, strict=True):
        ax.imshow(_colorize(source, name), interpolation="bicubic")
        ax.set_title(name, fontsize=12, pad=4, color="#202020")
    _hide_axes(local_axes)
    local_label = fig.add_subplot(grid[1, 0])
    local_label.axis("off")
    local_label.text(0.5, 0.68, "Local data scenes", ha="center", va="center", fontsize=14, fontweight="bold", color="#171717")
    local_label.text(0.5, 0.30, "one local distribution per node", ha="center", va="center", fontsize=10, color="#4b5563")

    graph_ax = fig.add_subplot(grid[0, 1])
    graph_ax.set_title("Network node estimates", fontsize=15, fontweight="bold", pad=6)
    _draw_algorithm_graph(
        graph_ax,
        simulation=simulation,
        supports=supports,
        image_size=int(image_size),
        bandwidth=float(bandwidth),
        is_gossip=(phase == "Neighbor gossip"),
    )

    consensus_ax = fig.add_subplot(grid[0, 2])
    consensus_ax.imshow(
        _support_rgb(consensus_support, image_size=int(image_size), bandwidth=float(bandwidth)),
        interpolation="bicubic",
    )
    consensus_ax.set_title("WB consensus", fontsize=15, fontweight="bold", pad=6)
    _hide_axes([consensus_ax])

    phase_ax = fig.add_subplot(grid[1, 1])
    phase_ax.axis("off")
    phase_color = "#2563eb" if phase == "Neighbor gossip" else "#b45309" if phase == "Local OT projection" else "#374151"
    phase_ax.text(0.5, 0.58, phase, ha="center", va="center", fontsize=16, fontweight="bold", color=phase_color)
    phase_ax.text(0.5, 0.24, "ordered support identities are preserved", ha="center", va="center", fontsize=10, color="#4b5563")

    metric_ax = fig.add_subplot(grid[1, 2])
    metric_ax.set_title("Estimated network OT objective", fontsize=14, pad=5)
    if objectives.size:
        rounds = np.arange(1, objectives.size + 1)
        denominator = max(abs(float(objectives[0] - objectives[-1])), 1e-12)
        normalized = (objectives - float(objectives[-1])) / denominator
        metric_ax.plot(rounds, normalized, color="#cbd5e1", linewidth=2.0)
        visible = min(max(int(completed_rounds), 0), objectives.size)
        if visible > 0:
            metric_ax.plot(rounds[:visible], normalized[:visible], color="#2563eb", linewidth=3.0)
            metric_ax.scatter([rounds[visible - 1]], [normalized[visible - 1]], s=36, color="#2563eb", zorder=3)
        metric_ax.set_xlim(1, max(1, objectives.size))
        ymin = float(np.min(normalized))
        ymax = float(np.max(normalized))
        span = max(float(ymax - ymin), 0.08)
        metric_ax.set_ylim(ymin - 0.12 * span, ymax + 0.12 * span)
    metric_ax.set_xlabel("Round", fontsize=11)
    metric_ax.set_yticks([])
    metric_ax.tick_params(axis="x", labelsize=10, pad=2)
    metric_ax.grid(True, color="#e5e7eb", linewidth=0.8)
    metric_ax.spines["top"].set_visible(False)
    metric_ax.spines["right"].set_visible(False)
    metric_ax.spines["left"].set_visible(False)

    image = _figure_to_image(fig)
    plt.close(fig)
    return image


def write_decentralized_algorithm_gif(
    simulation: SceneSimulation,
    output_path: Path,
    *,
    image_size: int,
    bandwidth: float,
    fps: int,
    dpi: int,
) -> None:
    frames = [
        _render_algorithm_frame(
            simulation,
            phase,
            round_number,
            completed_rounds,
            supports,
            consensus_support,
            image_size=int(image_size),
            bandwidth=float(bandwidth),
            dpi=int(dpi),
        )
        for phase, round_number, completed_rounds, supports, consensus_support in _simulation_frame_states(simulation)
    ]
    duration_ms = int(round(1000.0 / max(int(fps), 1)))
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )


def write_algorithm_final_png(
    simulation: SceneSimulation,
    output_path: Path,
    *,
    image_size: int,
    bandwidth: float,
    dpi: int,
) -> None:
    final_support = simulation.rounds[-1].consensus_support if simulation.rounds else simulation.initial_supports.mean(axis=0)
    fig, ax = plt.subplots(figsize=(5.4, 5.3), dpi=int(dpi), constrained_layout=True, facecolor="#f7f7f4")
    ax.imshow(_support_rgb(final_support, image_size=int(image_size), bandwidth=float(bandwidth)), interpolation="bicubic")
    ax.set_title("Final network consensus barycenter estimate", fontsize=15, fontweight="bold", pad=8)
    _hide_axes([ax])
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def _render_story_frame(
    names: list[str],
    sources: np.ndarray,
    barycenter: np.ndarray,
    weights: np.ndarray,
    frame_idx: int,
    total_frames: int,
    dpi: int,
) -> Image.Image:
    fig = plt.figure(figsize=(12.8, 7.2), dpi=int(dpi), facecolor="#f7f7f4")
    grid = fig.add_gridspec(
        3,
        4,
        left=0.035,
        right=0.985,
        bottom=0.070,
        top=0.930,
        wspace=0.115,
        hspace=0.330,
        width_ratios=[1.0, 1.0, 0.06, 2.20],
        height_ratios=[0.25, 1.0, 1.0],
    )
    title_ax = fig.add_subplot(grid[0, :])
    title_ax.axis("off")
    title_ax.text(
        0.00,
        0.62,
        "Wasserstein scene barycenter",
        ha="left",
        va="center",
        fontsize=24,
        fontweight="bold",
        color="#171717",
    )
    title_ax.text(
        1.00,
        0.62,
        f"frame {frame_idx + 1:02d}/{total_frames:02d}",
        ha="right",
        va="center",
        fontsize=16,
        color="#404040",
    )

    local_axes = [
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
        fig.add_subplot(grid[2, 0]),
        fig.add_subplot(grid[2, 1]),
    ]
    for ax, name, source, weight in zip(local_axes, names, sources, weights, strict=True):
        ax.imshow(_colorize(source, name), interpolation="bicubic")
        ax.set_title(f"{name}  w={weight:.2f}", fontsize=14, color="#202020", pad=8)

    center_ax = fig.add_subplot(grid[1:, 3])
    center_ax.imshow(_colorize(barycenter, "consensus dreamscape"), interpolation="bicubic")
    center_ax.set_title("Wasserstein barycenter scene", fontsize=20, fontweight="bold", color="#171717", pad=10)

    _hide_axes([*local_axes, center_ax])
    image = _figure_to_image(fig)
    plt.close(fig)
    return image


def write_story_gif(
    names: list[str],
    sources: np.ndarray,
    output_path: Path,
    *,
    frames: int,
    fps: int,
    dpi: int,
    reg: float,
    max_iter: int,
) -> list[np.ndarray]:
    images: list[Image.Image] = []
    barycenters: list[np.ndarray] = []
    weights_list = _weight_path(frames)
    for frame_idx, weights in enumerate(weights_list):
        barycenter = _wasserstein_barycenter(sources, weights, reg=reg, max_iter=max_iter)
        barycenters.append(barycenter)
        images.append(_render_story_frame(names, sources, barycenter, weights, frame_idx, len(weights_list), dpi))

    duration_ms = int(round(1000.0 / max(int(fps), 1)))
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return barycenters


def _source_rgb_stack(names: list[str], sources: np.ndarray) -> np.ndarray:
    return np.stack([_colorize(source, name) for name, source in zip(names, sources, strict=True)], axis=0)


def _weighted_pixel_average_rgb(source_rgbs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / max(float(weights.sum()), 1e-12)
    return np.clip(np.tensordot(weights, source_rgbs, axes=(0, 0)), 0.0, 1.0)


def _weighted_wasserstein_rgb(names: list[str], barycenter: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / max(float(weights.sum()), 1e-12)
    layers = np.stack([_colorize(barycenter, name, gamma=0.56) for name in names], axis=0)
    return np.clip(np.tensordot(weights, layers, axes=(0, 0)), 0.0, 1.0)


def _render_image_fusion_frame(
    names: list[str],
    sources: np.ndarray,
    source_rgbs: np.ndarray,
    barycenter: np.ndarray,
    weights: np.ndarray,
    frame_idx: int,
    total_frames: int,
    dpi: int,
) -> Image.Image:
    wb_rgb = _weighted_wasserstein_rgb(names, barycenter, weights)
    pixel_rgb = _weighted_pixel_average_rgb(source_rgbs, weights)
    fig = plt.figure(figsize=(13.2, 7.35), dpi=int(dpi), facecolor="#f7f7f4")
    grid = fig.add_gridspec(
        3,
        4,
        left=0.035,
        right=0.985,
        bottom=0.075,
        top=0.900,
        width_ratios=[0.92, 0.92, 1.36, 1.02],
        height_ratios=[0.18, 1.0, 1.0],
        wspace=0.115,
        hspace=0.250,
    )
    title_ax = fig.add_subplot(grid[0, :])
    title_ax.axis("off")
    title_ax.text(
        0.0,
        0.62,
        "Wasserstein image fusion",
        ha="left",
        va="center",
        fontsize=24,
        fontweight="bold",
        color="#171717",
    )
    title_ax.text(
        1.0,
        0.62,
        f"frame {frame_idx + 1:02d}/{total_frames:02d}",
        ha="right",
        va="center",
        fontsize=15,
        color="#30343b",
    )
    local_axes = [
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
        fig.add_subplot(grid[2, 0]),
        fig.add_subplot(grid[2, 1]),
    ]
    for ax, name, source_rgb, weight in zip(local_axes, names, source_rgbs, weights, strict=True):
        ax.imshow(source_rgb, interpolation="bicubic")
        ax.set_title(f"{name}  w={weight:.2f}", fontsize=12, pad=5, color="#202020")
    wb_ax = fig.add_subplot(grid[1:, 2])
    wb_ax.imshow(wb_rgb, interpolation="bicubic")
    wb_ax.set_title("Wasserstein barycenter", fontsize=18, fontweight="bold", pad=8)
    pixel_ax = fig.add_subplot(grid[1:, 3])
    pixel_ax.imshow(pixel_rgb, interpolation="bicubic")
    pixel_ax.set_title("Pixel average", fontsize=16, fontweight="bold", pad=8)
    _hide_axes([*local_axes, wb_ax, pixel_ax])
    image = _figure_to_image(fig)
    plt.close(fig)
    return image


def write_image_fusion_gif(
    names: list[str],
    sources: np.ndarray,
    output_path: Path,
    *,
    frames: int,
    fps: int,
    dpi: int,
    reg: float,
    max_iter: int,
) -> None:
    source_rgbs = _source_rgb_stack(names, sources)
    images: list[Image.Image] = []
    weights_list = _weight_path(frames)
    for frame_idx, weights in enumerate(weights_list):
        barycenter = _wasserstein_barycenter(sources, weights, reg=float(reg), max_iter=int(max_iter))
        images.append(
            _render_image_fusion_frame(
                names,
                sources,
                source_rgbs,
                barycenter,
                weights,
                frame_idx,
                len(weights_list),
                int(dpi),
            )
        )
    duration_ms = int(round(1000.0 / max(int(fps), 1)))
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )


def write_source_montage(names: list[str], sources: np.ndarray, output_path: Path, *, dpi: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 7.2), dpi=int(dpi), facecolor="#f7f7f4")
    for ax, name, source in zip(axes.ravel(), names, sources, strict=True):
        ax.imshow(_colorize(source, name), interpolation="bicubic")
        ax.set_title(name, fontsize=16, fontweight="bold", color="#191919", pad=8)
    _hide_axes(axes.ravel())
    fig.suptitle("Local scene distributions", fontsize=21, fontweight="bold", y=0.975)
    fig.tight_layout(pad=1.0)
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def write_barycentric_grid(
    sources: np.ndarray,
    output_path: Path,
    *,
    dpi: int,
    reg: float,
    max_iter: int,
) -> None:
    grid_size = 4
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(8.2, 8.2), dpi=int(dpi), facecolor="#f7f7f4")
    for row in range(grid_size):
        v = row / float(grid_size - 1)
        for col in range(grid_size):
            u = col / float(grid_size - 1)
            weights = np.array([(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v], dtype=np.float64)
            barycenter = _wasserstein_barycenter(sources, weights, reg=reg, max_iter=max_iter)
            ax = axes[row, col]
            ax.imshow(_colorize(barycenter, "consensus dreamscape"), interpolation="bicubic")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(1.2)
                spine.set_color("#f7f7f4")
    fig.suptitle("Barycentric grid of scene distributions", fontsize=20, fontweight="bold", y=0.975)
    fig.tight_layout(pad=0.35)
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


POINT_COLORS = {
    "car 1": "#4b5563",
    "car 2": "#374151",
    "car 3": "#6b7280",
    "car 4": "#475569",
    "chair (outlier)": "#b45309",
    "chair 1": "#4b5563",
    "chair 2": "#374151",
    "chair 3": "#6b7280",
    "table outlier": "#b45309",
    "plane 1": "#4b5563",
    "plane 2": "#374151",
    "plane 3": "#6b7280",
    "biplane outlier": "#b45309",
    "decentralized": DECENTRALIZED_RED,
    "centralized": CENTRALIZED_BLUE,
}


SCENARIO_LABELS = {
    "vehicles": "vehicle clients",
    "vehicles-chair": "vehicle clients with chair outlier",
    "planes-biplane": "monoplane clients with biplane outlier",
    "chairs-table": "chair clients with table outlier",
}


def _draw_pointcloud3d(
    ax: plt.Axes,
    points: np.ndarray,
    *,
    title: str,
    color: str,
    size: float,
    alpha: float = 0.78,
    title_size: int = 15,
    max_points: int | None = None,
    view_azim: float = -52.0,
    view_elev: float = 24.0,
    zoom: float = 1.0,
) -> None:
    values = _display_points(points, max_points)
    max_abs = float(np.max(np.abs(values)))
    limit = min(1.02, max(0.68, 1.08 * max_abs))
    limit = max(limit / max(float(zoom), 1e-6), 1.02 * max_abs)
    floor = -0.94 * limit
    grid_axis = np.linspace(-limit, limit, 2)
    floor_x, floor_y = np.meshgrid(grid_axis, grid_axis)
    floor_z = np.full_like(floor_x, floor)
    ax.plot_surface(floor_x, floor_y, floor_z, color="#dbe3ec", alpha=0.20, shade=False, linewidth=0)
    for tick in np.linspace(-limit, limit, 5):
        ax.plot([-limit, limit], [tick, tick], [floor, floor], color="#d6dee8", linewidth=0.55, alpha=0.50)
        ax.plot([tick, tick], [-limit, limit], [floor, floor], color="#d6dee8", linewidth=0.55, alpha=0.50)
    corner = -0.92 * limit
    ax.plot([corner, corner + 0.32 * limit], [corner, corner], [floor, floor], color="#94a3b8", linewidth=1.0, alpha=0.75)
    ax.plot([corner, corner], [corner, corner + 0.32 * limit], [floor, floor], color="#94a3b8", linewidth=1.0, alpha=0.75)
    ax.plot([corner, corner], [corner, corner], [floor, floor + 0.32 * limit], color="#94a3b8", linewidth=1.0, alpha=0.75)
    ax.scatter(
        values[:, 0],
        values[:, 2],
        np.full(values.shape[0], floor, dtype=np.float64),
        s=float(size) * 0.92,
        c="#0f172a",
        alpha=min(0.16, 0.50 * float(alpha)),
        depthshade=False,
        linewidths=0,
    )
    z_values = values[:, 1]
    z_span = max(float(np.ptp(z_values)), 1e-12)
    z_normalized = (z_values - float(np.min(z_values))) / z_span
    base_rgb = np.asarray(mcolors.to_rgb(color), dtype=np.float64)
    light = 0.58 + 0.42 * z_normalized[:, None]
    shaded = np.clip(base_rgb[None, :] * light + (1.0 - light) * 0.08, 0.0, 1.0)
    rgba = np.column_stack([shaded, np.full(values.shape[0], float(alpha), dtype=np.float64)])
    ax.scatter(values[:, 0], values[:, 2], values[:, 1], s=float(size), c=rgba, depthshade=True, linewidths=0)
    ax.view_init(elev=float(view_elev), azim=float(view_azim))
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-limit, limit)
    ax.set_box_aspect((1.08, 0.94, 0.82))
    ax.set_title(title, fontsize=int(title_size), fontweight="bold", pad=2, color=INK)
    ax.set_axis_off()
    try:
        ax.set_proj_type("persp", focal_length=0.82)
    except Exception:
        pass


def _display_points(points: np.ndarray, max_points: int | None) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if max_points is None or int(max_points) <= 0 or values.shape[0] <= int(max_points):
        return values
    indices = np.linspace(0, values.shape[0] - 1, int(max_points), dtype=np.int64)
    return values[indices]


def _draw_local_input_grid(
    fig: plt.Figure,
    spec: object,
    simulation: SceneSimulation,
    *,
    title_size: int,
    render_sample_points: int,
    host_left_pull: float = 0.050,
    host_right_trim: float = 0.012,
    group_title: str | None = None,
    group_title_size: int = 29,
    show_item_titles: bool = True,
    point_zoom: float = 1.42,
    total_height: float | None = None,
    bottom_margin: float | None = None,
    horizontal_gap: float = -0.320,
    vertical_gap: float = 0.012,
) -> plt.Axes:
    if isinstance(spec, (tuple, list)) and len(spec) == 4:
        host = fig.add_axes([float(value) for value in spec])
    else:
        host = fig.add_subplot(spec)
    host_box = host.get_position()
    host.set_position(
        [
            host_box.x0 - float(host_left_pull),
            host_box.y0,
            host_box.width + float(host_left_pull) - float(host_right_trim),
            host_box.height,
        ]
    )
    host.axis("off")
    if group_title:
        host.set_title(group_title, fontsize=int(group_title_size), fontweight="bold", pad=2, color=INK)
    resolved_total_height = float(total_height) if total_height is not None else (0.965 if group_title else 0.970)
    resolved_bottom_margin = float(bottom_margin) if bottom_margin is not None else (0.010 if group_title else 0.015)
    side_margin = 0.000
    cell_width = (1.0 - 2.0 * side_margin - horizontal_gap) / 2.0
    cell_height = (resolved_total_height - vertical_gap) / 2.0
    for index, (name, points) in enumerate(zip(simulation.names, simulation.source_images, strict=True)):
        row = index // 2
        col = index % 2
        left = side_margin + col * (cell_width + horizontal_gap)
        bottom = resolved_bottom_margin + (1 - row) * (cell_height + vertical_gap)
        ax = host.inset_axes([left, bottom, cell_width, cell_height], projection="3d")
        color = POINT_COLORS.get(name, "#4b5563")
        visible_count = min(points.shape[0], max(1, int(render_sample_points)))
        local_size = 17.0 if visible_count <= 1200 else 10.5
        local_alpha = 0.72 if visible_count <= 1200 else 0.60
        _draw_pointcloud3d(
            ax,
            points,
            title=name if show_item_titles else "",
            color=color,
            size=local_size,
            alpha=local_alpha,
            title_size=title_size,
            max_points=int(render_sample_points),
            zoom=float(point_zoom),
        )
    return host


def _draw_network_chip(
    ax: plt.Axes,
    simulation: SceneSimulation,
    *,
    is_gossip: bool,
    title: str = "Decentralized network",
    title_color: str = INK,
) -> None:
    positions = _graph_positions(simulation.adjacency.shape[0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    edge_color = CONSENSUS_BLUE if is_gossip else "#9ca3af"
    edge_width = 2.0 if is_gossip else 1.2
    for i in range(simulation.adjacency.shape[0]):
        for j in range(i + 1, simulation.adjacency.shape[1]):
            if simulation.adjacency[i, j] > 0.0:
                ax.plot(
                    [positions[i, 0], positions[j, 0]],
                    [positions[i, 1], positions[j, 1]],
                    color=edge_color,
                    linewidth=edge_width,
                    alpha=0.75,
                    zorder=1,
                )
    colors = [
        POINT_COLORS.get(simulation.names[int(source_id)], MUTED)
        for source_id in simulation.local_source_ids
    ]
    ax.scatter(positions[:, 0], positions[:, 1], s=92, color=colors, edgecolors=INK, linewidths=0.8, zorder=2)
    ax.set_title(title, fontsize=16, fontweight="bold", pad=2, color=title_color)


def _draw_objective_curve(
    ax: plt.Axes,
    network_objectives: np.ndarray,
    completed_rounds: int,
    centralized_objectives: np.ndarray,
    *,
    network_error: np.ndarray | None = None,
    centralized_error: np.ndarray | None = None,
    round_cutoff: int | None = None,
    show_title: bool = True,
    legend_outside: bool = False,
) -> None:
    objectives = np.asarray(network_objectives, dtype=np.float64)
    centralized_values = np.asarray(centralized_objectives, dtype=np.float64)
    network_error_values = None if network_error is None else np.asarray(network_error, dtype=np.float64)
    centralized_error_values = (
        None if centralized_error is None else np.asarray(centralized_error, dtype=np.float64)
    )
    if network_error_values is not None:
        if network_error_values.shape != objectives.shape:
            raise ValueError("network objective error must match the network objective trajectory")
        if not np.all(np.isfinite(network_error_values)) or np.any(network_error_values < 0.0):
            raise ValueError("network objective error must be finite and nonnegative")
    if centralized_error_values is not None:
        if centralized_error_values.shape != centralized_values.shape:
            raise ValueError("centralized objective error must match the centralized objective trajectory")
        if not np.all(np.isfinite(centralized_error_values)) or np.any(centralized_error_values < 0.0):
            raise ValueError("centralized objective error must be finite and nonnegative")
    if round_cutoff is not None and int(round_cutoff) > 0:
        limit = max(1, int(round_cutoff))
        objectives = objectives[:limit]
        centralized_values = centralized_values[:limit]
        if network_error_values is not None:
            network_error_values = network_error_values[:limit]
        if centralized_error_values is not None:
            centralized_error_values = centralized_error_values[:limit]
    rounds = np.arange(1, len(objectives) + 1)
    if bool(show_title):
        ax.set_title("WB Objective", fontsize=31, fontweight="bold", pad=8, color=INK)
    if objectives.size:
        visible = min(max(int(completed_rounds), 0), objectives.size)
        y_limit_series = [objectives, centralized_values]
        if network_error_values is not None:
            network_lower = np.maximum(0.0, objectives - network_error_values)
            network_upper = objectives + network_error_values
            ax.fill_between(
                rounds,
                network_lower,
                network_upper,
                color=OBJECTIVE_DECENTRALIZED_COLOR,
                alpha=OBJECTIVE_ERROR_BAND_ALPHA,
                linewidth=0.0,
                zorder=1,
            )
            y_limit_series.extend([network_lower, network_upper])
        if centralized_values.size and centralized_error_values is not None:
            centralized_rounds = np.arange(1, len(centralized_values) + 1)
            centralized_lower = np.maximum(0.0, centralized_values - centralized_error_values)
            centralized_upper = centralized_values + centralized_error_values
            ax.fill_between(
                centralized_rounds,
                centralized_lower,
                centralized_upper,
                color=OBJECTIVE_CENTRALIZED_COLOR,
                alpha=OBJECTIVE_ERROR_BAND_ALPHA,
                linewidth=0.0,
                zorder=1,
            )
            y_limit_series.extend([centralized_lower, centralized_upper])
        if visible < objectives.size:
            ax.plot(
                rounds,
                objectives,
                color=OBJECTIVE_DECENTRALIZED_COLOR,
                linewidth=OBJECTIVE_MEAN_LINEWIDTH,
                alpha=0.28,
                label="Decentralized WB" if visible == 0 else "_nolegend_",
                zorder=2,
            )
        if visible > 0:
            visible_objectives = objectives[:visible]
            ax.plot(
                rounds[:visible],
                visible_objectives,
                color=OBJECTIVE_DECENTRALIZED_COLOR,
                linewidth=OBJECTIVE_MEAN_LINEWIDTH,
                label="Decentralized WB",
                zorder=3,
            )
            ax.scatter([rounds[visible - 1]], [visible_objectives[-1]], s=56, color=OBJECTIVE_DECENTRALIZED_COLOR, zorder=4)
        if centralized_values.size:
            centralized_rounds = np.arange(1, len(centralized_values) + 1)
            ax.plot(
                centralized_rounds,
                centralized_values,
                color=OBJECTIVE_CENTRALIZED_COLOR,
                linewidth=OBJECTIVE_MEAN_LINEWIDTH,
                label="Centralized WB",
                zorder=3,
            )
        if len(objectives) == 1:
            ax.set_xlim(0.5, 1.5)
        else:
            ax.set_xlim(1, len(objectives))
        _set_adaptive_objective_ylim(ax, *y_limit_series)
        if centralized_values.size:
            if bool(legend_outside):
                ax.legend(
                    loc="upper right",
                    bbox_to_anchor=(0.985, 0.970),
                    fontsize=20,
                    frameon=True,
                    facecolor=PAPER_BG,
                    edgecolor="none",
                    framealpha=0.94,
                    handlelength=1.55,
                    handletextpad=0.55,
                    borderaxespad=0.12,
                )
            else:
                ax.legend(
                    loc="upper right",
                    fontsize=22,
                    frameon=False,
                    handlelength=1.55,
                    handletextpad=0.55,
                    borderaxespad=0.20,
                )
    ax.set_xlabel("Round", fontsize=22, color=MUTED, labelpad=0)
    # The title already names the metric; a vertical ylabel crowds the neighboring 3D panel.
    ax.set_ylabel("")
    ax.tick_params(axis="both", labelsize=22, pad=3, colors=MUTED)
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID_LINE, linewidth=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _centralized_support_at(centralized_history: list[np.ndarray], completed_rounds: int, total_rounds: int) -> np.ndarray:
    if not centralized_history:
        raise ValueError("centralized_history must contain at least one support state")
    if int(total_rounds) <= 0:
        index = len(centralized_history) - 1
    else:
        progress = max(0.0, min(1.0, float(completed_rounds) / float(total_rounds)))
        index = int(round(progress * float(len(centralized_history) - 1)))
    return centralized_history[index]


def _render_pointcloud_algorithm_frame(
    simulation: SceneSimulation,
    centralized_history: list[np.ndarray],
    network_objectives: np.ndarray,
    centralized_objectives: np.ndarray,
    phase: str,
    round_number: int,
    completed_rounds: int,
    consensus_support: np.ndarray,
    *,
    network_error: np.ndarray | None = None,
    centralized_error: np.ndarray | None = None,
    dpi: int,
    render_sample_points: int,
    show_main_title: bool = True,
    local_inputs_side: str = "right",
    curve_round_cutoff: int | None = 20,
) -> Image.Image:
    total_rounds = len(simulation.rounds)
    central_support = centralized_history[-1]
    put_local_inputs_left = str(local_inputs_side).strip().lower() == "left"
    manual_final_layout = put_local_inputs_left and not bool(show_main_title)
    fig_height = 6.25 if bool(show_main_title) else (4.82 if manual_final_layout else 5.25 if put_local_inputs_left else 5.55)
    fig_width = 16.0 if manual_final_layout else 18.6
    grid_top = 0.815 if bool(show_main_title) else (0.890 if put_local_inputs_left else 0.925)
    width_ratios = [0.72, 0.72, 1.24, 1.24, 1.08] if put_local_inputs_left else [1.10, 1.10, 1.56, 0.98, 0.98]
    fig = plt.figure(figsize=(fig_width, fig_height), dpi=int(dpi), facecolor=PAPER_BG, constrained_layout=False)
    grid = fig.add_gridspec(
        2,
        5,
        left=0.010 if put_local_inputs_left else 0.014,
        right=0.990 if put_local_inputs_left else 0.992,
        bottom=0.055 if put_local_inputs_left else 0.050,
        top=grid_top,
        width_ratios=width_ratios,
        height_ratios=[1.0, 1.0],
        wspace=0.006 if put_local_inputs_left else 0.038,
        hspace=0.006 if put_local_inputs_left else 0.026,
    )
    if bool(show_main_title):
        fig.text(0.5, 0.985, DISPLAY_TITLE, ha="center", va="top", fontsize=45, fontweight="bold", color=INK)

    if manual_final_layout:
        local_spec = (0.004, 0.095, 0.322, 0.845)
        dec_spec = (0.230, 0.100, 0.292, 0.820)
        ref_spec = (0.444, 0.100, 0.292, 0.820)
        objective_spec = (0.758, 0.225, 0.226, 0.590)
    elif put_local_inputs_left:
        local_spec = grid[:, :2]
        dec_spec = grid[:, 2]
        ref_spec = grid[:, 3]
        objective_spec = grid[:, 4]
    else:
        dec_spec = grid[:, 0]
        ref_spec = grid[:, 1]
        objective_spec = grid[:, 2]
        local_spec = grid[:, 3:]

    dec_ax = fig.add_axes(dec_spec, projection="3d") if manual_final_layout else fig.add_subplot(dec_spec, projection="3d")
    _draw_pointcloud3d(
        dec_ax,
        consensus_support,
        title="" if put_local_inputs_left else "Decentralized\nWB consensus",
        color=POINT_COLORS["decentralized"],
        size=80.0,
        alpha=0.86,
        title_size=29,
        max_points=int(render_sample_points),
        view_azim=-54.0,
        zoom=1.24 if manual_final_layout else 1.02,
    )
    ref_ax = fig.add_axes(ref_spec, projection="3d") if manual_final_layout else fig.add_subplot(ref_spec, projection="3d")
    _draw_pointcloud3d(
        ref_ax,
        central_support,
        title="" if put_local_inputs_left else "Centralized\nWB reference",
        color=POINT_COLORS["centralized"],
        size=80.0,
        alpha=0.86,
        title_size=29,
        max_points=int(render_sample_points),
        view_azim=-54.0,
        zoom=1.24 if manual_final_layout else 1.02,
    )

    if manual_final_layout:
        objective_position = list(objective_spec)
    else:
        objective_host = fig.add_subplot(objective_spec)
        objective_box = objective_host.get_position()
        objective_host.remove()
        fig.canvas.draw()
        pointcloud_box = dec_ax.get_position()
        if put_local_inputs_left:
            objective_position = [
                objective_box.x0 + 0.018,
                objective_box.y0 + 0.112,
                objective_box.width * 0.900,
                objective_box.height * 0.770,
            ]
        else:
            objective_position = [
                objective_box.x0 + 0.045,
                pointcloud_box.y0,
                objective_box.width - 0.045,
                pointcloud_box.height,
            ]
    objective_ax = fig.add_axes(objective_position)
    _draw_objective_curve(
        objective_ax,
        network_objectives,
        completed_rounds,
        centralized_objectives,
        network_error=network_error,
        centralized_error=centralized_error,
        round_cutoff=curve_round_cutoff,
        show_title=not put_local_inputs_left,
        legend_outside=manual_final_layout,
    )
    local_host = _draw_local_input_grid(
        fig,
        local_spec,
        simulation,
        title_size=21,
        render_sample_points=int(render_sample_points),
        host_left_pull=0.0 if put_local_inputs_left else 0.050,
        host_right_trim=0.0 if put_local_inputs_left else 0.012,
        group_title=None,
        group_title_size=29,
        show_item_titles=not put_local_inputs_left,
        point_zoom=1.16 if manual_final_layout else 1.12 if put_local_inputs_left else 1.42,
        total_height=0.950 if manual_final_layout else 0.950 if put_local_inputs_left else None,
        bottom_margin=0.005 if manual_final_layout else 0.000 if put_local_inputs_left else None,
        horizontal_gap=-0.230 if manual_final_layout else -0.260 if put_local_inputs_left else -0.320,
        vertical_gap=-0.155 if manual_final_layout else -0.110 if put_local_inputs_left else 0.012,
    )
    if put_local_inputs_left:
        title_y = 0.955
        title_size = 22 if manual_final_layout else 29
        for label, axis in (
            ("Local\nObservations", local_host),
            ("Decentralized\nWB consensus", dec_ax),
            ("Centralized\nWB reference", ref_ax),
            ("WB Objective", objective_ax),
        ):
            box = axis.get_position()
            fig.text(
                0.5 * (box.x0 + box.x1),
                title_y,
                label,
                ha="center",
                va="top",
                fontsize=title_size,
                fontweight="bold",
                color=INK,
                linespacing=1.02,
            )

    image = _figure_to_image(fig)
    plt.close(fig)
    return image


def write_pointcloud_algorithm_gif(
    simulation: SceneSimulation,
    centralized_history: list[np.ndarray],
    network_objectives: np.ndarray,
    centralized_objectives: np.ndarray,
    output_path: Path,
    *,
    fps: int,
    dpi: int,
    initial_hold_frames: int,
    render_sample_points: int,
    curve_round_cutoff: int | None,
) -> Image.Image:
    frames = [
        _render_pointcloud_algorithm_frame(
            simulation,
            centralized_history,
            network_objectives,
            centralized_objectives,
            phase,
            round_number,
            completed_rounds,
            consensus_support,
            dpi=int(dpi),
            render_sample_points=int(render_sample_points),
            show_main_title=True,
            curve_round_cutoff=curve_round_cutoff,
        )
        for phase, round_number, completed_rounds, _supports, consensus_support in _simulation_frame_states(simulation)
    ]
    duration_ms = int(round(1000.0 / max(int(fps), 1)))
    durations = [duration_ms] * len(frames)
    if durations:
        durations[0] = duration_ms * (1 + max(0, int(initial_hold_frames)))
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )
    with Image.open(output_path) as gif_image:
        gif_image.seek(gif_image.n_frames - 1)
        return gif_image.convert("RGB").copy()


def write_pointcloud_inputs_png(
    simulation: SceneSimulation,
    output_path: Path,
    *,
    dpi: int,
    render_sample_points: int,
) -> None:
    fig = plt.figure(figsize=(7.45, 7.05), dpi=int(dpi), facecolor=PAPER_BG, constrained_layout=False)
    grid = fig.add_gridspec(2, 2, left=0.006, right=0.994, bottom=0.020, top=0.895, wspace=-0.120, hspace=0.035)
    for index, (name, points) in enumerate(zip(simulation.names, simulation.source_images, strict=True)):
        ax = fig.add_subplot(grid[index // 2, index % 2], projection="3d")
        _draw_pointcloud3d(
            ax,
            points,
            title=name,
            color=POINT_COLORS.get(name, "#4b5563"),
            size=13.5,
            alpha=0.68,
            title_size=16,
            max_points=int(render_sample_points),
            zoom=1.08,
        )
    fig.suptitle("Local point-cloud distributions", fontsize=20, fontweight="bold", y=0.975, color=INK)
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def write_pointcloud_style_gallery(
    output_path: Path,
    *,
    source_points: int,
    seed: int,
    dpi: int,
    render_sample_points: int,
) -> None:
    gallery_points = max(768, min(int(source_points), 2048))
    fig = plt.figure(figsize=(10.8, 2.35 * len(POINTCLOUD_SCENARIOS)), dpi=int(dpi), facecolor=PAPER_BG, constrained_layout=False)
    grid = fig.add_gridspec(
        len(POINTCLOUD_SCENARIOS),
        4,
        left=0.040,
        right=0.985,
        bottom=0.055,
        top=0.845,
        wspace=0.020,
        hspace=0.105,
    )
    for row, scenario in enumerate(POINTCLOUD_SCENARIOS):
        names, sources = make_pointcloud_sources(gallery_points, int(seed) + 97 * row, scenario)
        for col, (name, points) in enumerate(zip(names, sources, strict=True)):
            ax = fig.add_subplot(grid[row, col], projection="3d")
            title = f"{SCENARIO_LABELS[scenario]}\n{name}" if col == 0 else name
            _draw_pointcloud3d(
                ax,
                points,
                title=title,
                color=POINT_COLORS.get(name, "#4b5563"),
                size=6.4 if gallery_points > 1280 else 7.4,
                alpha=0.58 if gallery_points > 1280 else 0.64,
                title_size=9 if col == 0 else 10,
                max_points=int(render_sample_points),
            )
    fig.suptitle("Point-cloud style gallery", fontsize=20, fontweight="bold", y=0.975, color=INK)
    fig.text(
        0.5,
        0.905,
        "homogeneous families by default; structured outlier scenarios remain optional",
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def write_pointcloud_final_png(
    simulation: SceneSimulation,
    centralized_history: list[np.ndarray],
    network_objectives: np.ndarray,
    centralized_objectives: np.ndarray,
    output_path: Path,
    pdf_path: Path | None = None,
    *,
    network_error: np.ndarray | None = None,
    centralized_error: np.ndarray | None = None,
    preserve_left_from: Image.Image | None = None,
    dpi: int,
    render_sample_points: int,
    curve_round_cutoff: int | None,
) -> None:
    final_support = simulation.rounds[-1].consensus_support if simulation.rounds else simulation.initial_supports.mean(axis=0)
    final_image = _render_pointcloud_algorithm_frame(
        simulation,
        centralized_history,
        network_objectives,
        centralized_objectives,
        "Neighbor gossip",
        len(simulation.rounds),
        len(simulation.rounds),
        final_support,
        network_error=network_error,
        centralized_error=centralized_error,
        dpi=int(dpi),
        render_sample_points=int(render_sample_points),
        show_main_title=False,
        local_inputs_side="left",
        curve_round_cutoff=curve_round_cutoff,
    )
    final_image = _trim_background_border(
        final_image,
        padding_x=max(10, int(round(0.12 * float(dpi)))),
        padding_y=max(5, int(round(0.045 * float(dpi)))),
    )
    if preserve_left_from is not None:
        final_image = _replace_final_objective_panel(preserve_left_from, final_image)
    final_image.save(output_path)
    if pdf_path is not None:
        final_image.save(pdf_path, "PDF", resolution=float(dpi))


def _project_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def write_metrics(
    output_path: Path,
    *,
    names: list[str],
    args: argparse.Namespace,
    outputs: dict[str, Path],
    simulation: SceneSimulation,
    centralized_history: list[np.ndarray],
    network_objectives: np.ndarray,
    centralized_objectives: np.ndarray,
    curve_statistics: ObjectiveCurveStatistics,
) -> None:
    centralized_supports = np.repeat(centralized_history[-1][None, :, :], simulation.local_targets.shape[0], axis=0)
    has_outlier = any("outlier" in name.lower() for name in names)
    node_average_objectives = np.asarray([item.objective for item in simulation.rounds], dtype=np.float64)
    consensus_objectives = np.asarray(network_objectives, dtype=np.float64)
    centralized_values = np.asarray(centralized_objectives, dtype=np.float64)
    reference_value = float(np.min(centralized_values)) if centralized_values.size else None
    metrics = {
        "concept": CONCEPT,
        "algorithm": "trajectory-consistent interpolate-then-gossip",
        "main_result": "decentralized WB consensus",
        "centralized_reference": "centralized free-support WB reference",
        "centralized_reference_method": CENTRALIZED_REFERENCE_METHOD,
        "centralized_reference_note": (
            "The reference is computed with POT's ot.lp.free_support_barycenter implementation, which documents "
            "the Cuturi-Doucet 2014 Algorithm 2 free-support WB objective. It uses the same number of support "
            "atoms as the decentralized estimate and is not produced by network gossip."
        ),
        "centralized_curve_note": (
            "The animation plots the primary seed's raw WB objective trajectories. The final static figure plots "
            "the per-round arithmetic mean across independent seeds, with shaded bands showing one sample "
            "standard deviation."
        ),
        "has_outlier": has_outlier,
        "minority_source": str(names[-1]) if has_outlier else None,
        "visual_reference": (
            "majority point-cloud family plus one structured minority/outlier."
            if has_outlier
            else "homogeneous vehicle point-cloud family with heterogeneous local styles."
        ),
        "visual_metric": "wb_objective",
        "visual_metric_y_axis": "WB Objective",
        "visual_curve_round_cutoff": int(args.curve_round_cutoff) if int(args.curve_round_cutoff) > 0 else None,
        "final_curve_statistics": {
            "seeds": list(curve_statistics.seeds),
            "num_seeds": len(curve_statistics.seeds),
            "center": "arithmetic_mean",
            "error_band": "sample_standard_deviation",
            "ddof": 1 if len(curve_statistics.seeds) > 1 else 0,
            "decentralized_samples": curve_statistics.network_samples.tolist(),
            "decentralized_mean": curve_statistics.network_mean.tolist(),
            "decentralized_standard_deviation": curve_statistics.network_std.tolist(),
            "centralized_samples": curve_statistics.centralized_samples.tolist(),
            "centralized_mean": curve_statistics.centralized_mean.tolist(),
            "centralized_standard_deviation": curve_statistics.centralized_std.tolist(),
            "mean_linewidth_points": OBJECTIVE_MEAN_LINEWIDTH,
            "error_band_alpha": OBJECTIVE_ERROR_BAND_ALPHA,
            "decentralized_color": OBJECTIVE_DECENTRALIZED_COLOR,
            "centralized_color": OBJECTIVE_CENTRALIZED_COLOR,
            "objective_panel_left_fraction": FINAL_OBJECTIVE_PANEL_LEFT_FRACTION,
            "scope": "Final static PNG/PDF objective panel only; other panels retain the primary seed.",
        },
        "solver": str(args.solver),
        "metric_solver": str(args.metric_solver),
        "objective_metric_solver": str(args.metric_solver),
        "display_title": DISPLAY_TITLE,
        "initialization_note": (
            "The shared ordered point-cloud initialization is a deterministic Fibonacci-sphere support "
            "with radius 0.30, not sampled spherical Gaussian noise."
        ),
        "pointcloud_scenario": str(args.pointcloud_scenario),
        "available_pointcloud_scenarios": list(POINTCLOUD_SCENARIOS),
        "num_sources": len(names),
        "num_nodes": int(args.num_nodes),
        "num_support": int(args.num_support),
        "source_points": int(args.source_points),
        "source_points_per_distribution": int(simulation.source_images.shape[1]),
        "local_measure_point_count": int(simulation.local_targets.shape[1]),
        "point_render_sample_points": int(args.render_sample_points),
        "source_names": names,
        "animation_frames": int(args.initial_hold_frames) + 1 + 2 * int(args.rounds),
        "initial_hold_frames": int(args.initial_hold_frames),
        "rounds": int(args.rounds),
        "fps": int(args.fps),
        "seed": int(args.seed),
        "local_projection_solver": str(args.solver),
        "sinkhorn_regularization": float(args.sinkhorn_reg),
        "topology": str(args.topology),
        "gossip_steps": int(args.gossip_steps),
        "eta": float(args.eta),
        "local_source_ids": [int(item) for item in simulation.local_source_ids],
        "centralized_reference_support_count": int(centralized_history[-1].shape[0]),
        "decentralized_consensus_support_count": int(simulation.rounds[-1].consensus_support.shape[0]) if simulation.rounds else int(args.num_support),
        "estimated_network_ot_objectives": consensus_objectives.tolist(),
        "estimated_network_consensus_ot_objectives": consensus_objectives.tolist(),
        "estimated_network_node_average_ot_objectives": node_average_objectives.tolist(),
        "centralized_reference_ot_objectives": centralized_values.tolist(),
        "centralized_reference_best_ot_objective": reference_value,
        "final_centralized_reference_ot_objective": _estimated_network_ot_objective(
            centralized_supports,
            simulation.local_targets,
            solver=str(args.metric_solver),
            sinkhorn_reg=float(args.sinkhorn_reg),
        ),
        "post_gossip_support_space_consensus_residuals": [float(item.residual) for item in simulation.rounds],
        "centralized_reference_rounds": int(len(centralized_history) - 1),
        "support_identity_note": (
            "All nodes start from the same ordered support. Local OT projection moves those ordered atoms; "
            "neighbor gossip averages matching support indices."
        ),
        "decentralized_centralized_visual_match_note": (
            "The decentralized consensus and centralized reference panels use the same ordered initialization, "
            "the same number of support atoms, and the same marker size. Red denotes decentralized WB; "
            "blue denotes centralized WB."
        ),
        "source_support_note": (
            "Each local OT problem uses all generated source points for that client's empirical measure. "
            "The free-support barycenter uses fewer atoms than each source measure by default."
        ),
        "outputs": {key: _project_relative(value) for key, value in outputs.items()},
    }
    output_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")


def _remove_stale_fancy_outputs(output_dir: Path) -> None:
    stale_names = [
        "figure4_style_final.png",
        "image_fusion_barycenter.gif",
        "decentralized_scene_barycenter.gif",
        "barycentric_scene_grid.png",
        "local_scene_sources.png",
        "final_consensus_estimate.png",
        "scene_barycenter_story.gif",
    ]
    for name in stale_names:
        path = output_dir / name
        if path.exists():
            path.unlink()


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if int(args.rounds) < 1:
        parser.error("--rounds must be positive")
    if int(args.num_nodes) < 2:
        parser.error("--num-nodes must be at least 2")
    if int(args.num_support) < 4:
        parser.error("--num-support must be at least 4")
    if int(args.source_points) < 2 * int(args.num_support):
        parser.error("--source-points must be at least twice --num-support for this free-support demo")
    if int(args.render_sample_points) < 1:
        parser.error("--render-sample-points must be positive")
    if args.centralized_rounds is not None and int(args.centralized_rounds) < 1:
        parser.error("--centralized-rounds must be positive")
    if int(args.initial_hold_frames) < 0:
        parser.error("--initial-hold-frames must be nonnegative")

    curve_seeds = (
        tuple(int(seed) for seed in args.curve_seeds)
        if args.curve_seeds is not None
        else tuple(int(args.seed) + offset for offset in range(5))
    )
    if not curve_seeds:
        parser.error("--curve-seeds must contain at least one seed")
    if len(set(curve_seeds)) != len(curve_seeds):
        parser.error("--curve-seeds must be distinct")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    if not bool(args.final_figure_only):
        _remove_stale_fancy_outputs(output_dir)

    names, sources = make_pointcloud_sources(
        int(args.source_points),
        int(args.seed),
        str(args.pointcloud_scenario),
    )
    simulation = run_decentralized_pointcloud_simulation(
        names,
        sources,
        num_nodes=int(args.num_nodes),
        num_support=int(args.num_support),
        rounds=int(args.rounds),
        gossip_steps=int(args.gossip_steps),
        eta=float(args.eta),
        topology=str(args.topology),
        solver=str(args.solver),
        sinkhorn_reg=float(args.sinkhorn_reg),
        seed=int(args.seed),
    )
    centralized_round_count = (
        int(args.centralized_rounds)
        if args.centralized_rounds is not None
        else max(2 * int(args.rounds), 24)
    )
    centralized_history = run_centralized_pointcloud_reference(
        simulation.local_targets,
        simulation.initial_supports[0],
        rounds=centralized_round_count,
    )
    network_objectives = _network_consensus_objectives(
        simulation,
        solver=str(args.metric_solver),
        sinkhorn_reg=float(args.sinkhorn_reg),
    )
    centralized_objectives = _centralized_reference_objectives(
        simulation,
        centralized_history,
        total_rounds=int(args.rounds),
        solver=str(args.metric_solver),
        sinkhorn_reg=float(args.sinkhorn_reg),
    )

    network_curves_by_seed: dict[int, np.ndarray] = {}
    centralized_curves_by_seed: dict[int, np.ndarray] = {}
    if int(args.seed) in curve_seeds:
        network_curves_by_seed[int(args.seed)] = network_objectives
        centralized_curves_by_seed[int(args.seed)] = centralized_objectives
    for curve_seed in curve_seeds:
        if curve_seed == int(args.seed):
            continue
        print(f"Computing final objective-curve sample for seed {curve_seed}")
        curve_names, curve_sources = make_pointcloud_sources(
            int(args.source_points),
            curve_seed,
            str(args.pointcloud_scenario),
        )
        curve_simulation = run_decentralized_pointcloud_simulation(
            curve_names,
            curve_sources,
            num_nodes=int(args.num_nodes),
            num_support=int(args.num_support),
            rounds=int(args.rounds),
            gossip_steps=int(args.gossip_steps),
            eta=float(args.eta),
            topology=str(args.topology),
            solver=str(args.solver),
            sinkhorn_reg=float(args.sinkhorn_reg),
            seed=curve_seed,
        )
        curve_centralized_history = run_centralized_pointcloud_reference(
            curve_simulation.local_targets,
            curve_simulation.initial_supports[0],
            rounds=centralized_round_count,
        )
        network_curves_by_seed[curve_seed] = _network_consensus_objectives(
            curve_simulation,
            solver=str(args.metric_solver),
            sinkhorn_reg=float(args.sinkhorn_reg),
        )
        centralized_curves_by_seed[curve_seed] = _centralized_reference_objectives(
            curve_simulation,
            curve_centralized_history,
            total_rounds=int(args.rounds),
            solver=str(args.metric_solver),
            sinkhorn_reg=float(args.sinkhorn_reg),
        )
    curve_statistics = _summarize_objective_curves(
        curve_seeds,
        [network_curves_by_seed[seed] for seed in curve_seeds],
        [centralized_curves_by_seed[seed] for seed in curve_seeds],
    )

    outputs = {
        "algorithm_gif": output_dir / "decentralized_pointcloud_barycenter.gif",
        "final_png": output_dir / "pointcloud_barycenter_final.png",
        "final_pdf": output_dir / "pointcloud_barycenter_final.pdf",
        "local_inputs_png": output_dir / "local_pointcloud_inputs.png",
        "style_gallery_png": output_dir / "pointcloud_style_gallery.png",
        "metrics_json": output_dir / "metrics.json",
    }
    preserved_final_image = None
    if bool(args.final_figure_only) and outputs["final_png"].is_file():
        with Image.open(outputs["final_png"]) as existing_final_image:
            preserved_final_image = existing_final_image.convert("RGB").copy()
    if not bool(args.final_figure_only):
        write_pointcloud_algorithm_gif(
            simulation,
            centralized_history,
            network_objectives,
            centralized_objectives,
            outputs["algorithm_gif"],
            fps=int(args.fps),
            dpi=int(args.dpi),
            initial_hold_frames=int(args.initial_hold_frames),
            render_sample_points=int(args.render_sample_points),
            curve_round_cutoff=int(args.curve_round_cutoff) if int(args.curve_round_cutoff) > 0 else None,
        )
    write_pointcloud_final_png(
        simulation,
        centralized_history,
        curve_statistics.network_mean,
        curve_statistics.centralized_mean,
        outputs["final_png"],
        outputs["final_pdf"],
        network_error=curve_statistics.network_std,
        centralized_error=curve_statistics.centralized_std,
        preserve_left_from=preserved_final_image,
        dpi=int(args.dpi),
        render_sample_points=int(args.render_sample_points),
        curve_round_cutoff=int(args.curve_round_cutoff) if int(args.curve_round_cutoff) > 0 else None,
    )
    if not bool(args.final_figure_only):
        write_pointcloud_inputs_png(
            simulation,
            outputs["local_inputs_png"],
            dpi=int(args.dpi),
            render_sample_points=int(args.render_sample_points),
        )
        write_pointcloud_style_gallery(
            outputs["style_gallery_png"],
            source_points=int(args.source_points),
            seed=int(args.seed),
            dpi=int(args.dpi),
            render_sample_points=int(args.render_sample_points),
        )
    write_metrics(
        outputs["metrics_json"],
        names=names,
        args=args,
        outputs=outputs,
        simulation=simulation,
        centralized_history=centralized_history,
        network_objectives=network_objectives,
        centralized_objectives=centralized_objectives,
        curve_statistics=curve_statistics,
    )

    print(f"Wrote fancy Wasserstein scene outputs to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
