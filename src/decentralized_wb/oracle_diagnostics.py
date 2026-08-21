from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from decentralized_wb.continuous import ContinuousMeasure
from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.gossip import gossip_message_passing
from decentralized_wb.metrics import estimated_consensus_barycenter_objective


def normalize_node_weights(
    weights: np.ndarray,
    *,
    num_nodes: int,
    num_atoms: int,
) -> np.ndarray:
    """Return one normalized barycenter-weight vector per node."""

    values = np.asarray(weights, dtype=np.float64)
    if values.ndim == 1:
        if values.shape != (int(num_atoms),):
            raise ValueError(f"weights must have shape [{num_atoms}], got {values.shape}")
        values = np.repeat(values[None, :], repeats=int(num_nodes), axis=0)
    elif values.shape != (int(num_nodes), int(num_atoms)):
        raise ValueError(
            f"node weights must have shape [{num_nodes}, {num_atoms}], got {values.shape}"
        )
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("weights must be finite and nonnegative")
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError("every node weight vector must have positive mass")
    return values / totals


def validate_node_supports(supports: np.ndarray) -> np.ndarray:
    values = np.asarray(supports, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"supports must have shape [n, m, d], got {values.shape}")
    if any(int(size) <= 0 for size in values.shape):
        raise ValueError("supports must be non-empty on every axis")
    if not np.all(np.isfinite(values)):
        raise ValueError("supports must be finite")
    return values


def single_node_global_objective(
    support: np.ndarray,
    weights: np.ndarray,
    measures: Sequence[DiscreteMeasure | ContinuousMeasure],
    *,
    solver: str = "emd",
    sinkhorn_reg: float = 0.05,
    num_workers: int = 1,
) -> float:
    """Evaluate F(B_i) against the complete evaluator measure collection."""

    return float(
        estimated_consensus_barycenter_objective(
            np.asarray(support, dtype=np.float64),
            np.asarray(weights, dtype=np.float64),
            measures,
            solver=str(solver),
            sinkhorn_reg=float(sinkhorn_reg),
            num_workers=int(num_workers),
            audit_scope="exact_emd_evaluation",
            allow_emd_fallback=False,
        )
    )


def objective_distribution(values: np.ndarray) -> dict[str, Any]:
    objectives = np.asarray(values, dtype=np.float64)
    if objectives.ndim != 1 or objectives.size == 0:
        raise ValueError("objective values must be a non-empty vector")
    if not np.all(np.isfinite(objectives)):
        raise ValueError("objective values must be finite")
    return {
        "count": int(objectives.size),
        "mean": float(np.mean(objectives)),
        "std_population": float(np.std(objectives, ddof=0)),
        "std_sample": float(np.std(objectives, ddof=1)) if objectives.size > 1 else 0.0,
        "min": float(np.min(objectives)),
        "p05": float(np.quantile(objectives, 0.05)),
        "median": float(np.median(objectives)),
        "p95": float(np.quantile(objectives, 0.95)),
        "max": float(np.max(objectives)),
        "best_node_index": int(np.argmin(objectives)),
        "worst_node_index": int(np.argmax(objectives)),
    }


def support_disagreement_diagnostics(supports: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Return per-node normalized support disagreement and its summary.

    The normalized RMS is sqrt(mean_i ||B_i - B_bar||_F^2 / m), matching
    the normalization used in the reviewer-facing diagnostic.
    """

    values = validate_node_supports(supports)
    mean_support = np.mean(values, axis=0, keepdims=True)
    squared_frobenius = np.sum(np.square(values - mean_support), axis=(1, 2))
    per_node = np.sqrt(squared_frobenius / float(values.shape[1]))
    raw_rms = float(np.sqrt(np.mean(squared_frobenius)))
    normalized_rms = float(np.sqrt(np.mean(np.square(per_node))))
    summary = objective_distribution(per_node)
    summary.update(
        {
            "definition": "sqrt(||B_i - B_bar||_F^2 / m)",
            "raw_consensus_error_rms": raw_rms,
            "normalized_consensus_error_rms": normalized_rms,
            "num_atoms": int(values.shape[1]),
            "dimension": int(values.shape[2]),
        }
    )
    return per_node, summary


def apply_final_consensus(
    supports: np.ndarray,
    mixing_matrix: np.ndarray,
    *,
    steps: int,
) -> np.ndarray:
    values = validate_node_supports(supports)
    mixed = np.asarray(
        gossip_message_passing(values, np.asarray(mixing_matrix, dtype=np.float64), int(steps)),
        dtype=np.float64,
    )
    if not np.allclose(mixed.mean(axis=0), values.mean(axis=0), atol=1e-12, rtol=1e-12):
        raise FloatingPointError("final consensus did not preserve the network-average support")
    return mixed


def final_consensus_communication(
    mixing_matrix: np.ndarray,
    *,
    steps: int,
    payload_dim: int,
    bytes_per_scalar: int = 8,
) -> dict[str, int]:
    mixing = np.asarray(mixing_matrix, dtype=np.float64)
    if mixing.ndim != 2 or mixing.shape[0] != mixing.shape[1]:
        raise ValueError("mixing_matrix must be square")
    if int(steps) < 0 or int(payload_dim) <= 0 or int(bytes_per_scalar) <= 0:
        raise ValueError("steps must be nonnegative and payload dimensions must be positive")
    off_diagonal = (mixing > 0.0) & ~np.eye(mixing.shape[0], dtype=bool)
    directed_per_step = int(np.count_nonzero(off_diagonal))
    messages = int(directed_per_step * int(steps))
    scalars = int(messages * int(payload_dim))
    return {
        "steps": int(steps),
        "directed_messages_per_step": directed_per_step,
        "directed_messages": messages,
        "payload_dim": int(payload_dim),
        "communication_scalars": scalars,
        "communication_bytes": int(scalars * int(bytes_per_scalar)),
        "bytes_per_scalar": int(bytes_per_scalar),
    }
