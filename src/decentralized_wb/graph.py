from __future__ import annotations

import math

import numpy as np


def _empty_adjacency(num_nodes: int) -> np.ndarray:
    if int(num_nodes) <= 0:
        raise ValueError("num_nodes must be positive")
    return np.zeros((int(num_nodes), int(num_nodes)), dtype=np.float64)


def _normalize_topology_key(topology: str) -> str:
    return str(topology).lower().strip().replace("-", "_").replace("ő", "o").replace("é", "e")


def _validate_grid_shape(num_nodes: int, grid_shape: tuple[int, int] | None) -> tuple[int, int]:
    if grid_shape is None:
        side = math.isqrt(int(num_nodes))
        if side * side != int(num_nodes):
            raise ValueError("grid topology requires K to be a perfect square or explicit rows * cols = K")
        return side, side
    rows, cols = int(grid_shape[0]), int(grid_shape[1])
    if rows <= 0 or cols <= 0 or rows * cols != int(num_nodes):
        raise ValueError("grid_shape must satisfy positive rows * cols = num_nodes")
    return rows, cols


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


def build_graph_topology(
    num_nodes: int,
    topology: str,
    *,
    grid_shape: tuple[int, int] | None = None,
    edge_prob: float | None = None,
    geometric_radius: float | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Build an undirected graph adjacency matrix without self-loops."""

    n = int(num_nodes)
    adjacency = _empty_adjacency(n)
    topology = _normalize_topology_key(topology)

    if topology == "ring":
        if n == 1:
            return adjacency
        for i in range(n):
            adjacency[i, (i - 1) % n] = 1.0
            adjacency[i, (i + 1) % n] = 1.0
        np.fill_diagonal(adjacency, 0.0)
        return adjacency

    if topology in {"fully_connected", "complete"}:
        adjacency[:] = 1.0
        np.fill_diagonal(adjacency, 0.0)
        return adjacency

    if topology == "star":
        if n == 1:
            return adjacency
        adjacency[0, 1:] = 1.0
        adjacency[1:, 0] = 1.0
        return adjacency

    if topology == "grid":
        rows, cols = _validate_grid_shape(n, grid_shape)
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                if r > 0:
                    adjacency[idx, (r - 1) * cols + c] = 1.0
                if r + 1 < rows:
                    adjacency[idx, (r + 1) * cols + c] = 1.0
                if c > 0:
                    adjacency[idx, r * cols + c - 1] = 1.0
                if c + 1 < cols:
                    adjacency[idx, r * cols + c + 1] = 1.0
        return adjacency

    if topology == "random_connected":
        p = 0.2 if edge_prob is None else float(edge_prob)
        if p < 0.0 or p > 1.0:
            raise ValueError("edge_prob must be in [0, 1]")
        rng = np.random.default_rng(int(seed))
        for i in range(1, n):
            j = int(rng.integers(0, i))
            adjacency[i, j] = 1.0
            adjacency[j, i] = 1.0
        for i in range(n):
            for j in range(i + 1, n):
                if adjacency[i, j] == 0.0 and float(rng.random()) < p:
                    adjacency[i, j] = 1.0
                    adjacency[j, i] = 1.0
        if not _is_connected(adjacency):
            raise RuntimeError("random_connected construction produced a disconnected graph")
        return adjacency

    if topology == "erdos_renyi":
        p = 0.35 if edge_prob is None else float(edge_prob)
        if p < 0.0 or p > 1.0:
            raise ValueError("edge_prob must be in [0, 1]")
        if n == 1:
            return adjacency
        rng = np.random.default_rng(int(seed))
        max_attempts = 10_000
        for _ in range(max_attempts):
            upper = rng.random((n, n)) < p
            upper = np.triu(upper, k=1)
            candidate = (upper | upper.T).astype(np.float64)
            if _is_connected(candidate):
                return candidate
        raise RuntimeError("erdos_renyi construction did not sample a connected graph")

    if topology == "exponential":
        if n == 1:
            return adjacency
        offset = 1
        offsets: list[int] = []
        while offset < n:
            offsets.append(offset)
            offset *= 2
        for i in range(n):
            for step in offsets:
                j = (i + step) % n
                if i != j:
                    adjacency[i, j] = 1.0
                    adjacency[j, i] = 1.0
        np.fill_diagonal(adjacency, 0.0)
        return adjacency

    raise ValueError(f"Unknown topology: {topology}")
