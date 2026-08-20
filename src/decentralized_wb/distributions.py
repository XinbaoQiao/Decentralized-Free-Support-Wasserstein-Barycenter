from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _as_2d_float_array(name: str, value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape [n, d], got {array.shape}")
    if array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError(f"{name} must be non-empty on both axes, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def normalize_weights(weights: np.ndarray, expected_size: int, name: str = "weights") -> np.ndarray:
    array = np.asarray(weights, dtype=np.float64)
    if array.ndim != 1 or array.shape[0] != int(expected_size):
        raise ValueError(f"{name} must have shape [{expected_size}], got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(array < 0.0):
        raise ValueError(f"{name} must be nonnegative")
    total = float(array.sum())
    if not total > 0.0:
        raise ValueError(f"{name} must have positive total mass")
    return array / total


@dataclass(frozen=True)
class DiscreteMeasure:
    """A finite discrete probability measure."""

    support: np.ndarray
    weights: np.ndarray

    def __post_init__(self) -> None:
        support = _as_2d_float_array("support", self.support)
        weights = normalize_weights(self.weights, support.shape[0])
        object.__setattr__(self, "support", support)
        object.__setattr__(self, "weights", weights)

    @property
    def dimension(self) -> int:
        return int(self.support.shape[1])

    @property
    def size(self) -> int:
        return int(self.support.shape[0])


@dataclass
class BarycenterState:
    """Single-node barycenter state."""

    support: np.ndarray
    weights: np.ndarray
    round_idx: int = 0

    def __post_init__(self) -> None:
        support = _as_2d_float_array("support", self.support)
        weights = normalize_weights(self.weights, support.shape[0])
        if int(self.round_idx) < 0:
            raise ValueError("round_idx must be nonnegative")
        self.support = support
        self.weights = weights
        self.round_idx = int(self.round_idx)
