from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import ArpackNoConvergence, eigsh


_SPARSE_SPECTRAL_THRESHOLD = 128


def _deterministic_eigsh_start(size: int) -> np.ndarray:
    """Return a reproducible non-constant ARPACK starting vector."""

    start = np.linspace(-1.0, 1.0, num=int(size), dtype=np.float64)
    start += 1.0 / float(size)
    return start / float(np.linalg.norm(start))


def _symmetric_slem(mixing: np.ndarray, *, tol: float) -> float:
    """Compute the SLEM without a dense cubic solve for large matrices."""

    n = int(mixing.shape[0])
    if n < _SPARSE_SPECTRAL_THRESHOLD:
        eigvals = np.linalg.eigvalsh(mixing)
    else:
        if not np.any(mixing):
            return 0.0
        try:
            eigvals = eigsh(
                sparse.csr_matrix(mixing),
                k=2,
                which="LM",
                v0=_deterministic_eigsh_start(n),
                # SciPy defines zero as machine-precision convergence.  It is
                # stricter than the surrounding stochasticity tolerance and
                # also matches the current scipy typing contract.
                tol=0,
                maxiter=max(10 * n, 1_000),
                return_eigenvectors=False,
            )
        except ArpackNoConvergence as exc:
            converged = np.asarray(exc.eigenvalues, dtype=np.float64)
            if converged.size < 2:
                raise RuntimeError(
                    "Sparse symmetric mixing-matrix spectral diagnostics did not converge"
                ) from exc
            eigvals = converged
    ordered = np.sort(np.abs(eigvals))[::-1]
    return float(ordered[1])


def _is_connected(adjacency: np.ndarray) -> bool:
    n = int(adjacency.shape[0])
    if n == 1:
        return True
    seen = {0}
    stack = [0]
    while stack:
        node = stack.pop()
        for neighbor in np.flatnonzero(adjacency[node] > 0.0):
            item = int(neighbor)
            if item not in seen:
                seen.add(item)
                stack.append(item)
    return len(seen) == n


def _validate_adjacency(adjacency: np.ndarray) -> np.ndarray:
    A = np.asarray(adjacency, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"adjacency must be square, got {A.shape}")
    if not np.all(np.isfinite(A)):
        raise ValueError("adjacency must be finite")
    if np.any(A < 0.0):
        raise ValueError("adjacency must be nonnegative")
    if not np.allclose(A, A.T, atol=1e-12):
        raise ValueError("v1 requires an undirected/symmetric adjacency matrix")
    if np.any(np.diag(A) != 0.0):
        A = A.copy()
        np.fill_diagonal(A, 0.0)
    return (A > 0.0).astype(np.float64)


def build_mixing_matrix(adjacency: np.ndarray, method: str = "metropolis") -> np.ndarray:
    """Build a doubly-stochastic Metropolis mixing matrix."""

    graph = _validate_adjacency(adjacency)
    method = str(method).lower().strip()
    if method != "metropolis":
        raise ValueError("v1 only supports method='metropolis'")
    n = int(graph.shape[0])
    degrees = graph.sum(axis=1)
    mixing = np.zeros_like(graph, dtype=np.float64)
    for i in range(n):
        for j in np.flatnonzero(graph[i] > 0.0):
            mixing[i, j] = 1.0 / (1.0 + max(float(degrees[i]), float(degrees[j])))
    for i in range(n):
        mixing[i, i] = 1.0 - float(mixing[i].sum())
    if np.any(mixing < -1e-12):
        raise ValueError("Metropolis weights produced a negative diagonal")
    return np.clip(mixing, 0.0, None)


def check_mixing_matrix(
    A: np.ndarray,
    adjacency: np.ndarray | None = None,
    tol: float = 1e-10,
) -> dict[str, bool | float]:
    """Return stochasticity, sparsity, and spectral diagnostics."""

    mixing = np.asarray(A, dtype=np.float64)
    if mixing.ndim != 2 or mixing.shape[0] != mixing.shape[1]:
        raise ValueError(f"A must be square, got {mixing.shape}")
    if not np.all(np.isfinite(mixing)):
        raise ValueError("A must be finite")
    n = int(mixing.shape[0])
    row = np.allclose(mixing.sum(axis=1), np.ones(n), atol=float(tol))
    col = np.allclose(mixing.sum(axis=0), np.ones(n), atol=float(tol))
    nonnegative = bool(np.all(mixing >= -float(tol)))
    symmetric = bool(np.allclose(mixing, mixing.T, atol=float(tol)))

    respects_sparsity = True
    connected = True
    if adjacency is not None:
        graph = _validate_adjacency(adjacency)
        mask = (graph > 0.0) | np.eye(n, dtype=bool)
        respects_sparsity = bool(np.all(np.abs(mixing[~mask]) <= float(tol)))
        connected = _is_connected(graph)

    if n == 1:
        slem = 0.0
    elif symmetric:
        slem = _symmetric_slem(mixing, tol=float(tol))
    else:
        eigvals = np.linalg.eigvals(mixing)
        ordered = np.sort(np.abs(eigvals))[::-1]
        slem = float(ordered[1]) if ordered.size > 1 else 0.0
    slem = min(max(slem, 0.0), 1.0)
    return {
        "is_row_stochastic": bool(row),
        "is_column_stochastic": bool(col),
        "is_nonnegative": nonnegative,
        "is_symmetric": symmetric,
        "respects_sparsity": respects_sparsity,
        "is_connected": bool(connected),
        "slem": slem,
        "spectral_gap": float(max(0.0, 1.0 - slem)),
    }
