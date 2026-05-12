from __future__ import annotations

import numpy as np
import ot

from decentralized_wb.continuous import Continuous1DMeasure, ContinuousMeasure, semi_discrete_objective_1d
from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.gossip import dense_A_power_gossip, gossip_message_passing
from decentralized_wb.ot_solver import compute_ot_plan


def consensus_residual(supports: np.ndarray) -> float:
    values = np.asarray(supports, dtype=np.float64)
    mean_support = values.mean(axis=0, keepdims=True)
    return float(np.mean(np.sum(np.square(values - mean_support), axis=(1, 2))))


def support_update_residual(new_supports: np.ndarray, old_supports: np.ndarray) -> float:
    new = np.asarray(new_supports, dtype=np.float64)
    old = np.asarray(old_supports, dtype=np.float64)
    return float(np.mean(np.sum(np.square(new - old), axis=(1, 2))))


def estimated_global_barycenter_objective(
    supports: np.ndarray,
    weights: np.ndarray,
    measures: list[DiscreteMeasure | ContinuousMeasure],
    *,
    solver: str = "emd",
    sinkhorn_reg: float = 1e-2,
) -> float:
    """Diagnostic average of local W2 costs.

    This is not a support-matching objective across nodes; it depends on the v1
    support-index alignment convention when supports are averaged elsewhere.
    """

    values = np.asarray(supports, dtype=np.float64)
    costs: list[float] = []
    for support, measure in zip(values, measures, strict=True):
        if isinstance(measure, DiscreteMeasure):
            plan = compute_ot_plan(support, weights, measure, solver=solver, sinkhorn_reg=sinkhorn_reg)
            cost = ot.dist(support, measure.support, metric="sqeuclidean")
            costs.append(float(np.sum(plan * cost)))
        elif isinstance(measure, Continuous1DMeasure):
            costs.append(float(semi_discrete_objective_1d(support, weights, measure)))
        elif isinstance(measure, ContinuousMeasure):
            costs.append(float("nan"))
        else:
            raise TypeError(f"unsupported local measure type: {type(measure)!r}")
    return float(np.mean(costs)) if costs else 0.0


def estimated_consensus_barycenter_objective(
    consensus_support: np.ndarray,
    weights: np.ndarray,
    measures: list[DiscreteMeasure | ContinuousMeasure],
    *,
    solver: str = "emd",
    sinkhorn_reg: float = 1e-2,
) -> float:
    """Average OT cost from one consensus estimate to all local measures."""

    support = np.asarray(consensus_support, dtype=np.float64)
    if support.ndim != 2:
        raise ValueError(f"consensus_support must have shape [m, d], got {support.shape}")
    repeated = np.repeat(support[None, :, :], repeats=len(measures), axis=0)
    return estimated_global_barycenter_objective(
        repeated,
        weights,
        measures,
        solver=solver,
        sinkhorn_reg=sinkhorn_reg,
    )


def gossip_equivalence_error(Y: np.ndarray, A: np.ndarray, L: int) -> float:
    message = gossip_message_passing(Y, A, L)
    dense = dense_A_power_gossip(Y, A, L)
    return float(np.linalg.norm(message - dense))


def compute_round_metrics(
    previous_supports: np.ndarray,
    interpolated_supports: np.ndarray,
    next_supports: np.ndarray,
    measures: list[DiscreteMeasure | ContinuousMeasure],
    weights: np.ndarray,
    A: np.ndarray,
    L: int,
    *,
    solver: str = "emd",
    sinkhorn_reg: float = 1e-2,
    interpolation_base_supports: np.ndarray | None = None,
    gossip_input_supports: np.ndarray | None = None,
) -> dict[str, float]:
    interpolation_base = previous_supports if interpolation_base_supports is None else interpolation_base_supports
    gossip_input = interpolated_supports if gossip_input_supports is None else gossip_input_supports
    return {
        "consensus_residual": consensus_residual(next_supports),
        "successive_update_residual": support_update_residual(next_supports, previous_supports),
        "local_interpolation_residual": support_update_residual(interpolated_supports, interpolation_base),
        "estimated_global_barycenter_objective": estimated_global_barycenter_objective(
            next_supports,
            weights,
            measures,
            solver=solver,
            sinkhorn_reg=sinkhorn_reg,
        ),
        "gossip_equivalence_error": gossip_equivalence_error(gossip_input, A, L),
    }
