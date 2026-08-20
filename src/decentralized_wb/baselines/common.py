from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
from scipy import sparse

from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.gossip import SPARSE_BACKEND_MIN_NODES
from decentralized_wb.metrics import estimated_consensus_barycenter_objective

EPS = 1e-300
BYTES_PER_SCALAR = 8


@dataclass(frozen=True)
class BaselineRunResult:
    method_id: str
    paper: str
    support: np.ndarray
    weights: np.ndarray
    trajectory: dict[str, Any]
    communication: dict[str, int | float]
    computation: dict[str, int]
    runtime: dict[str, float]
    extra: dict[str, Any]


def simplex_normalize(values: np.ndarray) -> np.ndarray:
    array = np.clip(np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0), 0.0, None)
    total = float(array.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.full_like(array, 1.0 / float(array.shape[0]))
    return array / total


def simplex_rows(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.stack([simplex_normalize(row) for row in array], axis=0)


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    shifted = values - np.max(values, axis=1, keepdims=True)
    exp_values = np.exp(np.clip(shifted, -745.0, 80.0))
    return exp_values / np.maximum(np.sum(exp_values, axis=1, keepdims=True), EPS)


def measure_to_histogram_on_support(fixed_support: np.ndarray, measure: DiscreteMeasure) -> np.ndarray:
    support = np.asarray(fixed_support, dtype=np.float64)
    diff = support[:, None, :] - measure.support[None, :, :]
    nearest = np.argmin(np.sum(np.square(diff), axis=2), axis=0)
    histogram = np.zeros(support.shape[0], dtype=np.float64)
    np.add.at(histogram, nearest, measure.weights)
    return simplex_normalize(histogram)


def histograms_on_support(fixed_support: np.ndarray, measures: list[DiscreteMeasure]) -> np.ndarray:
    return np.stack([measure_to_histogram_on_support(fixed_support, measure) for measure in measures], axis=0)


def consensus_residual(weights_stack: np.ndarray) -> float:
    values = np.asarray(weights_stack, dtype=np.float64)
    mean = values.mean(axis=0, keepdims=True)
    return float(np.mean(np.sum(np.square(values - mean), axis=1)))


def weight_update_residual(next_weights: np.ndarray, previous_weights: np.ndarray) -> float:
    new = np.asarray(next_weights, dtype=np.float64)
    old = np.asarray(previous_weights, dtype=np.float64)
    return float(np.mean(np.sum(np.square(new - old), axis=1)))


def has_converged_by_update(
    update_values: list[float],
    *,
    tolerance: float | None,
    patience: int = 1,
    min_rounds: int = 1,
) -> bool:
    if tolerance is None or float(tolerance) <= 0.0:
        return False
    if int(patience) <= 0:
        raise ValueError("convergence_patience must be positive")
    if int(min_rounds) < 0:
        raise ValueError("min_rounds must be nonnegative")
    if len(update_values) < max(int(min_rounds), int(patience)):
        return False
    recent = update_values[-int(patience) :]
    return all(float(value) <= float(tolerance) for value in recent)


def has_converged_by_objective(
    objective_values: list[float],
    *,
    tolerance: float | None,
    relative_tolerance: float = 0.0,
    patience: int = 1,
    min_rounds: int = 1,
) -> bool:
    if tolerance is None or float(tolerance) <= 0.0:
        return False
    if int(patience) <= 0:
        raise ValueError("convergence_patience must be positive")
    if int(min_rounds) < 0:
        raise ValueError("min_rounds must be nonnegative")
    if len(objective_values) < max(int(min_rounds), int(patience) + 1):
        return False
    values = [float(item) for item in objective_values]
    recent = values[-(int(patience) + 1) :]
    for previous, current in zip(recent[:-1], recent[1:]):
        scale = max(abs(previous), 1.0)
        threshold = float(tolerance) + float(relative_tolerance) * scale
        if abs(previous - current) > threshold:
            return False
    return True


def directed_message_count(mixing_matrix: np.ndarray) -> int:
    mixing = np.asarray(mixing_matrix, dtype=np.float64)
    off_diagonal = (mixing > 0.0) & ~np.eye(mixing.shape[0], dtype=bool)
    return int(np.count_nonzero(off_diagonal))


def communication_from_payload(
    mixing_matrix: np.ndarray,
    *,
    rounds: int,
    payload_dim: int,
    gossip_steps: int = 1,
) -> dict[str, int]:
    directed_per_gossip = directed_message_count(mixing_matrix)
    total_messages = int(directed_per_gossip * int(gossip_steps) * int(rounds))
    scalars = int(total_messages * int(payload_dim))
    return {
        "num_directed_messages_per_gossip": directed_per_gossip,
        "num_undirected_edges": int(directed_per_gossip // 2),
        "gossip_steps": int(gossip_steps),
        "rounds": int(rounds),
        "payload_dim": int(payload_dim),
        "communication_scalars": scalars,
        "communication_bytes": int(scalars * BYTES_PER_SCALAR),
    }


def fixed_support_objective(
    fixed_support: np.ndarray,
    weights: np.ndarray,
    measures: list[DiscreteMeasure],
    *,
    solver: str = "emd",
    sinkhorn_reg: float = 0.05,
    num_workers: int = 1,
) -> float:
    return float(
        estimated_consensus_barycenter_objective(
            fixed_support,
            simplex_normalize(weights),
            measures,
            solver=solver,
            sinkhorn_reg=float(sinkhorn_reg),
            num_workers=num_workers,
        )
    )


def prepare_mixing_operator(mixing_matrix: np.ndarray | sparse.spmatrix) -> np.ndarray | sparse.csr_matrix:
    if sparse.issparse(mixing_matrix):
        return sparse.csr_matrix(mixing_matrix, dtype=np.float64)
    mixing = np.asarray(mixing_matrix, dtype=np.float64)
    if mixing.ndim != 2 or mixing.shape[0] != mixing.shape[1]:
        raise ValueError("mixing_matrix must be square")
    if int(mixing.shape[0]) >= SPARSE_BACKEND_MIN_NODES:
        return sparse.csr_matrix(mixing)
    return mixing


def mix_rows(
    values: np.ndarray,
    mixing_matrix: np.ndarray | sparse.spmatrix,
    gossip_steps: int,
) -> np.ndarray:
    mixed = np.asarray(values, dtype=np.float64)
    mixing = prepare_mixing_operator(mixing_matrix)
    for _ in range(int(gossip_steps)):
        mixed = np.asarray(mixing @ mixed, dtype=np.float64)
    return mixed


def trajectory_payload(
    *,
    rounds: list[int],
    objective_values: list[float],
    consensus_values: list[float],
    update_values: list[float],
    objective_source: str,
) -> dict[str, Any]:
    return {
        "rounds": [int(item) for item in rounds],
        "objective_source": str(objective_source),
        "objective_values": [float(item) for item in objective_values],
        "consensus_residual": [float(item) for item in consensus_values],
        "weight_update_residual": [float(item) for item in update_values],
    }


def computation_payload(
    *,
    measures: list[DiscreteMeasure],
    support_size: int,
    rounds: int,
    objective_eval_count: int,
    stochastic_sample_count: int = 0,
) -> dict[str, int]:
    local_measure_size = int(sum(measure.size for measure in measures))
    per_full_eval = int(local_measure_size * int(support_size))
    return {
        "rounds": int(rounds),
        "support_size": int(support_size),
        "num_measures": int(len(measures)),
        "local_measure_points": local_measure_size,
        "training_cost_entries": int(per_full_eval * int(rounds)),
        "objective_eval_count": int(objective_eval_count),
        "objective_cost_entries": int(per_full_eval * int(objective_eval_count)),
        "stochastic_sample_count": int(stochastic_sample_count),
    }


def elapsed(start: float) -> float:
    return float(time.perf_counter() - start)
