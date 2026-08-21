from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from decentralized_wb.distributions import DiscreteMeasure


@dataclass(frozen=True)
class ImageDensityDataset:
    clean_image: np.ndarray
    noisy_images: np.ndarray
    densities: np.ndarray
    noise_type: str
    description: str


def _validate_image_array(image: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(image, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape [H, W], got {array.shape}")
    if array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError(f"{name} must be non-empty, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.clip(array, 0.0, 1.0)


def _validate_image_size(image_size: int) -> int:
    size = int(image_size)
    if size <= 0:
        raise ValueError("image_size must be positive")
    return size


def generate_reference_image(image_size: int) -> np.ndarray:
    """Generate a deterministic grayscale fallback image in [0, 1]."""

    size = _validate_image_size(image_size)
    scale = 4
    canvas_size = size * scale
    image = Image.new("L", (canvas_size, canvas_size), 248)
    draw = ImageDraw.Draw(image)
    s = float(canvas_size)

    draw.ellipse((0.16 * s, 0.12 * s, 0.80 * s, 0.86 * s), fill=205)
    draw.ellipse((0.26 * s, 0.19 * s, 0.92 * s, 0.78 * s), fill=248)
    draw.ellipse((0.18 * s, 0.66 * s, 0.62 * s, 0.94 * s), fill=178)
    draw.polygon(
        [
            (0.30 * s, 0.20 * s),
            (0.47 * s, 0.06 * s),
            (0.62 * s, 0.22 * s),
            (0.55 * s, 0.46 * s),
            (0.34 * s, 0.48 * s),
        ],
        fill=82,
    )
    curve = [
        (0.29 * s, 0.78 * s),
        (0.35 * s, 0.58 * s),
        (0.52 * s, 0.50 * s),
        (0.68 * s, 0.39 * s),
        (0.70 * s, 0.22 * s),
    ]
    draw.line(curve, fill=36, width=max(2, int(0.105 * s)), joint="curve")
    draw.ellipse((0.57 * s, 0.61 * s, 0.82 * s, 0.88 * s), fill=92)
    draw.ellipse((0.64 * s, 0.68 * s, 0.74 * s, 0.78 * s), fill=232)

    image = image.filter(ImageFilter.GaussianBlur(radius=0.9 * scale))
    image = image.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float64) / 255.0


def load_grayscale_image(path: str | Path, image_size: int) -> np.ndarray:
    size = _validate_image_size(image_size)
    with Image.open(path) as image:
        gray = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(gray, dtype=np.float64) / 255.0


def make_clean_image(*, image_size: int, image_path: str | Path | None = None) -> np.ndarray:
    if image_path is None:
        return generate_reference_image(image_size)
    return load_grayscale_image(image_path, image_size)


def add_image_noise(
    image: np.ndarray,
    *,
    rng: np.random.Generator,
    noise_type: str = "gaussian",
    noise_std: float = 0.18,
    salt_pepper_prob: float = 0.08,
) -> np.ndarray:
    clean = _validate_image_array(image, name="image")
    kind = str(noise_type).lower().strip().replace("_", "-")
    if kind not in {"gaussian", "salt-pepper", "mixed"}:
        raise ValueError("noise_type must be one of: gaussian, salt-pepper, mixed")

    noisy = clean.copy()
    if kind in {"gaussian", "mixed"}:
        noisy = noisy + rng.normal(loc=0.0, scale=float(noise_std), size=clean.shape)
    if kind in {"salt-pepper", "mixed"}:
        prob = float(salt_pepper_prob)
        if prob < 0.0 or prob > 1.0:
            raise ValueError("salt_pepper_prob must be in [0, 1]")
        mask = rng.random(clean.shape) < prob
        salt = rng.random(clean.shape) < 0.5
        noisy = np.where(mask & salt, 1.0, noisy)
        noisy = np.where(mask & ~salt, 0.0, noisy)
    return np.clip(noisy, 0.0, 1.0)


def darkness_density(image: np.ndarray, *, density_floor: float = 1e-6, gamma: float = 1.0) -> np.ndarray:
    gray = _validate_image_array(image, name="image")
    floor = float(density_floor)
    if floor < 0.0:
        raise ValueError("density_floor must be nonnegative")
    exponent = float(gamma)
    if exponent <= 0.0:
        raise ValueError("gamma must be positive")
    darkness = np.maximum(1.0 - gray, floor)
    density = np.power(darkness, exponent)
    total = float(density.sum())
    if total <= 0.0:
        density = np.ones_like(gray, dtype=np.float64)
        total = float(density.sum())
    return density / total


def build_image_density_dataset(
    *,
    num_nodes: int,
    image_size: int,
    seed: int = 42,
    image_path: str | Path | None = None,
    noise_type: str = "gaussian",
    noise_std: float = 0.18,
    salt_pepper_prob: float = 0.08,
    density_floor: float = 1e-6,
    gamma: float = 1.0,
) -> ImageDensityDataset:
    n = int(num_nodes)
    if n <= 0:
        raise ValueError("num_nodes must be positive")
    clean = make_clean_image(image_size=int(image_size), image_path=image_path)
    seed_sequence = np.random.SeedSequence(int(seed))
    child_sequences = seed_sequence.spawn(n)
    noisy_images = []
    densities = []
    for child in child_sequences:
        rng = np.random.default_rng(child)
        noisy = add_image_noise(
            clean,
            rng=rng,
            noise_type=noise_type,
            noise_std=float(noise_std),
            salt_pepper_prob=float(salt_pepper_prob),
        )
        noisy_images.append(noisy)
        densities.append(darkness_density(noisy, density_floor=float(density_floor), gamma=float(gamma)))
    return ImageDensityDataset(
        clean_image=clean,
        noisy_images=np.stack(noisy_images, axis=0),
        densities=np.stack(densities, axis=0),
        noise_type=str(noise_type).lower().strip().replace("_", "-"),
        description="noisy grayscale image observations converted to darkness densities",
    )


def pixel_coordinate_grid(image_shape: tuple[int, int]) -> np.ndarray:
    h, w = int(image_shape[0]), int(image_shape[1])
    if h <= 0 or w <= 0:
        raise ValueError("image_shape must contain positive dimensions")
    y = 1.0 - (np.arange(h, dtype=np.float64) + 0.5) / float(h)
    x = (np.arange(w, dtype=np.float64) + 0.5) / float(w)
    grid_x, grid_y = np.meshgrid(x, y)
    return np.column_stack([grid_x.ravel(), grid_y.ravel()])


def sample_density_measure(
    density: np.ndarray,
    *,
    sample_count: int,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> DiscreteMeasure:
    q = np.asarray(density, dtype=np.float64)
    if q.ndim != 2:
        raise ValueError(f"density must have shape [H, W], got {q.shape}")
    if int(sample_count) <= 0:
        raise ValueError("sample_count must be positive")
    weights = q.ravel()
    total = float(weights.sum())
    if total <= 0.0 or not np.all(np.isfinite(weights)):
        raise ValueError("density must have finite positive mass")
    probabilities = weights / total
    generator = np.random.default_rng(seed) if rng is None else rng
    indices = generator.choice(probabilities.shape[0], size=int(sample_count), replace=True, p=probabilities)
    support = pixel_coordinate_grid(q.shape)[indices]
    atom_weights = np.full(int(sample_count), 1.0 / float(sample_count), dtype=np.float64)
    return DiscreteMeasure(support=support, weights=atom_weights)
