from __future__ import annotations

from dataclasses import dataclass
import gzip
from pathlib import Path
import struct

import numpy as np

from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.image_density import pixel_coordinate_grid


@dataclass(frozen=True)
class MNISTSelection:
    images: np.ndarray
    labels: np.ndarray
    indices: np.ndarray


def _open_idx(path: Path):
    if path.is_file():
        return path.open("rb")
    gz_path = path.with_suffix(path.suffix + ".gz")
    if gz_path.is_file():
        return gzip.open(gz_path, "rb")
    raise FileNotFoundError(f"missing MNIST IDX file: {path} or {gz_path}")


def read_idx_images(path: str | Path) -> np.ndarray:
    with _open_idx(Path(path)) as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"invalid MNIST image magic number: {magic}")
        payload = f.read()
    expected = int(count) * int(rows) * int(cols)
    data = np.frombuffer(payload, dtype=np.uint8, count=expected)
    if data.size != expected:
        raise ValueError("MNIST image file is truncated")
    return data.reshape((int(count), int(rows), int(cols))).astype(np.float64) / 255.0


def read_idx_labels(path: str | Path) -> np.ndarray:
    with _open_idx(Path(path)) as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"invalid MNIST label magic number: {magic}")
        payload = f.read()
    labels = np.frombuffer(payload, dtype=np.uint8, count=int(count))
    if labels.size != int(count):
        raise ValueError("MNIST label file is truncated")
    return labels.astype(np.int64)


def load_mnist_digit_images(
    *,
    data_dir: str | Path,
    digit: int,
    split: str = "train",
    count: int | None = None,
    seed: int = 0,
) -> MNISTSelection:
    root = Path(data_dir)
    split_key = str(split).lower().strip()
    if split_key not in {"train", "t10k", "test"}:
        raise ValueError("split must be train or test")
    prefix = "train" if split_key == "train" else "t10k"
    images = read_idx_images(root / f"{prefix}-images-idx3-ubyte")
    labels = read_idx_labels(root / f"{prefix}-labels-idx1-ubyte")
    if images.shape[0] != labels.shape[0]:
        raise ValueError("MNIST images and labels have different lengths")
    matching = np.flatnonzero(labels == int(digit))
    if matching.size == 0:
        raise ValueError(f"no MNIST images found for digit {digit}")
    rng = np.random.default_rng(int(seed))
    shuffled = matching[rng.permutation(matching.size)]
    selected = shuffled if count is None else shuffled[: int(count)]
    if selected.size == 0:
        raise ValueError("count selected zero MNIST images")
    return MNISTSelection(images=images[selected], labels=labels[selected], indices=selected.astype(np.int64))


def _image_to_weights(image: np.ndarray, *, density_floor: float) -> np.ndarray:
    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"image must have shape [H, W], got {values.shape}")
    weights = np.clip(values, 0.0, None).ravel()
    floor = float(density_floor)
    if floor < 0.0:
        raise ValueError("density_floor must be nonnegative")
    if floor > 0.0:
        weights = weights + floor
    total = float(weights.sum())
    if total <= 0.0 or not np.isfinite(total):
        weights = np.ones_like(weights, dtype=np.float64)
        total = float(weights.sum())
    return weights / total


def images_to_grid_measures(
    images: np.ndarray,
    *,
    images_per_agent: int = 1,
    prune_zero_pixels: bool = False,
    density_floor: float = 0.0,
) -> list[DiscreteMeasure]:
    values = np.asarray(images, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"images must have shape [N, H, W], got {values.shape}")
    group_size = int(images_per_agent)
    if group_size <= 0:
        raise ValueError("images_per_agent must be positive")
    if values.shape[0] % group_size != 0:
        raise ValueError("number of images must be divisible by images_per_agent")
    full_support = pixel_coordinate_grid(tuple(values.shape[1:]))
    measures: list[DiscreteMeasure] = []
    for start in range(0, values.shape[0], group_size):
        averaged = values[start : start + group_size].mean(axis=0)
        weights = _image_to_weights(averaged, density_floor=float(density_floor))
        if prune_zero_pixels:
            mask = weights > 0.0
            measures.append(DiscreteMeasure(support=full_support[mask], weights=weights[mask]))
        else:
            measures.append(DiscreteMeasure(support=full_support, weights=weights))
    return measures
