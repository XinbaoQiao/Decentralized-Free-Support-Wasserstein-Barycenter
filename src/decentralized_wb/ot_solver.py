from __future__ import annotations

import numpy as np
import ot

from decentralized_wb.distributions import DiscreteMeasure, normalize_weights


def compute_ot_plan(
    bary_support: np.ndarray,
    bary_weights: np.ndarray,
    measure: DiscreteMeasure,
    *,
    solver: str = "emd",
    sinkhorn_reg: float = 1e-2,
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
        if not np.all(np.isfinite(plan)) or float(plan.sum()) <= 0.0:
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
    return plan
