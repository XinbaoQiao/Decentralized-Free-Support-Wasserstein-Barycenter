from __future__ import annotations

import numpy as np


def initialize_support(seed: int, m: int, d: int, method: str = "random") -> np.ndarray:
    """Create deterministic shared initial support locations.

    The v1 initializer is intentionally independent of client data. Callers copy
    the returned [m, d] tensor into every node state.
    """

    if int(m) <= 0:
        raise ValueError("m must be positive")
    if int(d) <= 0:
        raise ValueError("d must be positive")
    method = str(method).lower().strip()
    if method != "random":
        raise ValueError("v1 only supports method='random'")
    rng = np.random.default_rng(int(seed))
    return rng.normal(loc=0.0, scale=1.0, size=(int(m), int(d))).astype(np.float64, copy=False)
