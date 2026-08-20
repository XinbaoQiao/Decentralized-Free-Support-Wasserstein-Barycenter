from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from decentralized_wb.continuous import Continuous1DMeasure, ContinuousMeasure, semi_discrete_projection_1d
from decentralized_wb.distributions import DiscreteMeasure, normalize_weights
from decentralized_wb.ot_solver import compute_ot_plan


@dataclass(frozen=True)
class InterpolationResult:
    projected_support: np.ndarray
    interpolated_support: np.ndarray
    ot_plan: np.ndarray | None
    projection_info: object | None = None


def barycentric_projection(
    plan: np.ndarray,
    local_support: np.ndarray,
    bary_weights: np.ndarray,
    *,
    tol: float = 1e-6,
) -> np.ndarray:
    """Project barycenter support locations through a local OT plan."""

    coupling = np.asarray(plan, dtype=np.float64)
    support = np.asarray(local_support, dtype=np.float64)
    if coupling.ndim != 2:
        raise ValueError(f"plan must have shape [m, n], got {coupling.shape}")
    if support.ndim != 2 or support.shape[0] != coupling.shape[1]:
        raise ValueError("local_support must have shape [n, d] matching plan columns")
    weights = normalize_weights(bary_weights, coupling.shape[0], name="bary_weights")
    row_mass = coupling.sum(axis=1)
    if not np.allclose(row_mass, weights, atol=float(tol), rtol=float(tol)):
        raise ValueError("OT plan row marginals do not match barycenter weights")
    return (coupling @ support) / weights[:, None]


def interpolate_support(
    support: np.ndarray,
    measure: DiscreteMeasure | ContinuousMeasure,
    bary_weights: np.ndarray,
    eta: float,
    *,
    solver: str = "emd",
    sinkhorn_reg: float = 1e-2,
    allow_emd_fallback: bool = True,
) -> InterpolationResult:
    """Run the local Interpolate step for one node."""

    current = np.asarray(support, dtype=np.float64)
    if current.ndim != 2:
        raise ValueError(f"support must have shape [m, d], got {current.shape}")
    eta_value = float(eta)
    if eta_value < 0.0 or eta_value > 1.0:
        raise ValueError("eta must be in [0, 1]")
    weights = normalize_weights(bary_weights, current.shape[0], name="bary_weights")
    if int(getattr(measure, "dimension", -1)) != int(current.shape[1]):
        raise ValueError("support and local measure dimensions must match")

    projection_info = None
    if isinstance(measure, DiscreteMeasure):
        plan = compute_ot_plan(
            current,
            weights,
            measure,
            solver=solver,
            sinkhorn_reg=float(sinkhorn_reg),
            audit_scope="update_local_ot",
            allow_emd_fallback=bool(allow_emd_fallback),
        )
        projected = barycentric_projection(plan, measure.support, weights)
    elif isinstance(measure, Continuous1DMeasure):
        continuous_projection = semi_discrete_projection_1d(current, weights, measure)
        projected = continuous_projection.projected_support
        projection_info = continuous_projection.info
        plan = None
    elif isinstance(measure, ContinuousMeasure):
        raise NotImplementedError("continuous projection is currently implemented only for Continuous1DMeasure")
    else:
        raise TypeError(f"unsupported local measure type: {type(measure)!r}")

    interpolated = (1.0 - eta_value) * current + eta_value * projected
    if not np.all(np.isfinite(interpolated)):
        raise FloatingPointError("interpolated support contains non-finite values")
    return InterpolationResult(
        projected_support=projected,
        interpolated_support=interpolated,
        ot_plan=plan,
        projection_info=projection_info,
    )
