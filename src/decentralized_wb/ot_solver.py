from __future__ import annotations

import numpy as np
import ot

from decentralized_wb.distributions import DiscreteMeasure, normalize_weights


def _has_valid_marginals(
    plan: np.ndarray,
    row_weights: np.ndarray,
    col_weights: np.ndarray,
    marginal_tol: float,
) -> bool:
    if plan.ndim != 2:
        return False
    if plan.shape != (row_weights.shape[0], col_weights.shape[0]):
        return False
    if not np.all(np.isfinite(plan)) or np.any(plan < -float(marginal_tol)):
        return False
    clipped = np.clip(plan, 0.0, None)
    return bool(
        np.allclose(clipped.sum(axis=1), row_weights, atol=float(marginal_tol), rtol=float(marginal_tol))
        and np.allclose(clipped.sum(axis=0), col_weights, atol=float(marginal_tol), rtol=float(marginal_tol))
    )


def compute_ot_plan(
    bary_support: np.ndarray,
    bary_weights: np.ndarray,
    measure: DiscreteMeasure,
    *,
    solver: str = "emd",
    sinkhorn_reg: float = 1e-2,
    marginal_tol: float = 1e-6,
) -> np.ndarray:
    """Compute a coupling between a barycenter estimate and a local measure."""

    support = np.asarray(bary_support, dtype=np.float64)
    if support.ndim != 2 or support.shape[0] <= 0 or support.shape[1] <= 0:
        raise ValueError(f"bary_support must have shape [m, d], got {support.shape}")
    if support.shape[1] != measure.dimension:
        raise ValueError("bary_support and measure support dimensions must match")
    if not np.all(np.isfinite(support)):
        raise ValueError("bary_support must be finite")
    weights = normalize_weights(bary_weights, support.shape[0], name="bary_weights")

    cost = ot.dist(support, measure.support, metric="sqeuclidean")
    cost = np.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=0.0)
    solver = str(solver).lower().strip()
    if solver == "sinkhorn":
        plan = ot.sinkhorn(weights, measure.weights, cost, reg=float(sinkhorn_reg))
        plan = np.asarray(plan, dtype=np.float64)
        if not _has_valid_marginals(plan, weights, measure.weights, float(marginal_tol)):
            plan = np.asarray(ot.emd(weights, measure.weights, cost), dtype=np.float64)
    elif solver == "emd":
        plan = np.asarray(ot.emd(weights, measure.weights, cost), dtype=np.float64)
    else:
        raise ValueError("solver must be 'emd' or 'sinkhorn'")

    if not np.all(np.isfinite(plan)):
        raise FloatingPointError("OT solver returned a non-finite plan")
    plan = np.clip(np.nan_to_num(plan, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    if float(plan.sum()) <= 0.0:
        raise FloatingPointError("OT solver returned an empty plan")
    if not _has_valid_marginals(plan, weights, measure.weights, float(marginal_tol)):
        raise FloatingPointError("OT solver returned a plan with invalid marginals")
    return plan
