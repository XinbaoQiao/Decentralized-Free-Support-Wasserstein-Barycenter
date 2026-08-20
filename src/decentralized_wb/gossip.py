from __future__ import annotations

import numpy as np
from scipy import sparse


SPARSE_BACKEND_MIN_NODES = 128


def _validate_gossip_inputs(Y: np.ndarray, A: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray, int]:
    values = np.asarray(Y, dtype=np.float64)
    mixing = np.asarray(A, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"Y must have shape [K, m, d], got {values.shape}")
    if mixing.ndim != 2 or mixing.shape[0] != mixing.shape[1] or mixing.shape[0] != values.shape[0]:
        raise ValueError("A must have shape [K, K] matching Y")
    if int(L) < 0:
        raise ValueError("L must be nonnegative")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(mixing)):
        raise ValueError("Y and A must be finite")
    return values, mixing, int(L)


def gossip_message_passing(
    Y: np.ndarray,
    A: np.ndarray,
    L: int,
    *,
    return_history: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[np.ndarray]]:
    """Run L synchronous neighbor message-passing gossip rounds."""

    values, mixing, steps = _validate_gossip_inputs(Y, A, L)
    current = np.array(values, dtype=np.float64, copy=True)
    history: list[np.ndarray] = [current.copy()]
    sparse_mixing = sparse.csr_matrix(mixing) if int(mixing.shape[0]) >= SPARSE_BACKEND_MIN_NODES else None
    for _ in range(steps):
        if sparse_mixing is None:
            nxt = np.zeros_like(current)
            for i in range(int(mixing.shape[0])):
                for j in np.flatnonzero(mixing[i] > 0.0):
                    nxt[i] += float(mixing[i, j]) * current[int(j)]
        else:
            original_shape = tuple(int(dimension) for dimension in np.shape(current))
            flattened = current.reshape(len(mixing), -1)
            mixed = np.asarray(sparse_mixing @ flattened, dtype=np.float64)
            nxt = mixed.reshape(original_shape)
        current = nxt
        history.append(current.copy())
    if return_history:
        return current, history
    return current


def dense_A_power_gossip(Y: np.ndarray, A: np.ndarray, L: int) -> np.ndarray:
    """Dense simulator for equivalence tests only."""

    values, mixing, steps = _validate_gossip_inputs(Y, A, L)
    powered = np.linalg.matrix_power(mixing, steps)
    return np.tensordot(powered, values, axes=(1, 0))
