from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from decentralized_wb.distributions import DiscreteMeasure


@dataclass(frozen=True)
class CentralizedFixedSupportResult:
    weights: np.ndarray
    objective: float
    solver: str
    status: int
    message: str
    success: bool
    iterations: int
    runtime_seconds: float
    variable_count: int
    equality_constraint_count: int
    equality_nonzero_count: int
    maximum_equality_residual: float
    simplex_sum_error: float
    minimum_weight: float


def _squared_euclidean(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    delta = left[:, None, :] - right[None, :, :]
    return np.einsum("ijk,ijk->ij", delta, delta, optimize=True)


def solve_centralized_fixed_support_lp(
    fixed_support: np.ndarray,
    measures: Sequence[DiscreteMeasure],
    *,
    primal_feasibility_tolerance: float = 1.0e-9,
    dual_feasibility_tolerance: float = 1.0e-9,
    ipm_optimality_tolerance: float = 1.0e-10,
) -> CentralizedFixedSupportResult:
    """Solve the fixed-support Wasserstein barycenter problem as one sparse LP.

    The optimized variables are the common barycenter weights and one transport
    plan per input measure. The objective is the uniform mean of squared-W2
    transport costs. The final target-marginal constraint of each plan is
    omitted because it follows from the source marginals, the remaining target
    marginals, and the barycenter simplex constraint.
    """

    support = np.asarray(fixed_support, dtype=np.float64)
    if support.ndim != 2 or support.shape[0] == 0 or support.shape[1] == 0:
        raise ValueError("fixed_support must be a non-empty [m, d] array")
    if not np.all(np.isfinite(support)):
        raise ValueError("fixed_support must contain only finite values")
    if not measures:
        raise ValueError("measures must be non-empty")
    if any(measure.dimension != support.shape[1] for measure in measures):
        raise ValueError("all measures must match the fixed-support dimension")

    support_size = int(support.shape[0])
    measure_count = len(measures)
    plan_sizes = [support_size * measure.size for measure in measures]
    plan_offsets = np.cumsum([support_size, *plan_sizes[:-1]], dtype=np.int64)
    variable_count = int(support_size + sum(plan_sizes))
    equality_constraint_count = int(
        measure_count * support_size
        + sum(measure.size - 1 for measure in measures)
        + 1
    )
    equality_nonzero_count = int(
        sum(
            support_size * measure.size
            + support_size
            + support_size * (measure.size - 1)
            for measure in measures
        )
        + support_size
    )

    objective = np.zeros(variable_count, dtype=np.float64)
    row_indices = np.empty(equality_nonzero_count, dtype=np.int32)
    column_indices = np.empty(equality_nonzero_count, dtype=np.int32)
    values = np.empty(equality_nonzero_count, dtype=np.float64)
    right_hand_side = np.zeros(equality_constraint_count, dtype=np.float64)

    cursor = 0
    row_cursor = 0
    uniform_measure_weight = 1.0 / float(measure_count)
    for measure_index, (measure, plan_offset) in enumerate(
        zip(measures, plan_offsets, strict=True)
    ):
        target_size = measure.size
        plan_size = support_size * target_size
        plan_columns = plan_offset + np.arange(plan_size, dtype=np.int64)
        objective[plan_offset : plan_offset + plan_size] = (
            uniform_measure_weight
            * _squared_euclidean(support, measure.support).reshape(-1)
        )

        source_rows = row_cursor + np.repeat(
            np.arange(support_size, dtype=np.int64), target_size
        )
        end = cursor + plan_size
        row_indices[cursor:end] = source_rows
        column_indices[cursor:end] = plan_columns
        values[cursor:end] = 1.0
        cursor = end

        end = cursor + support_size
        row_indices[cursor:end] = row_cursor + np.arange(
            support_size, dtype=np.int64
        )
        column_indices[cursor:end] = np.arange(support_size, dtype=np.int64)
        values[cursor:end] = -1.0
        cursor = end
        row_cursor += support_size

        retained_target_size = target_size - 1
        retained_columns = (
            plan_offset
            + (
                np.arange(support_size, dtype=np.int64)[:, None] * target_size
                + np.arange(retained_target_size, dtype=np.int64)[None, :]
            ).reshape(-1)
        )
        retained_count = support_size * retained_target_size
        end = cursor + retained_count
        row_indices[cursor:end] = row_cursor + np.tile(
            np.arange(retained_target_size, dtype=np.int64), support_size
        )
        column_indices[cursor:end] = retained_columns
        values[cursor:end] = 1.0
        cursor = end
        right_hand_side[
            row_cursor : row_cursor + retained_target_size
        ] = measure.weights[:-1]
        row_cursor += retained_target_size

    end = cursor + support_size
    row_indices[cursor:end] = row_cursor
    column_indices[cursor:end] = np.arange(support_size, dtype=np.int64)
    values[cursor:end] = 1.0
    right_hand_side[row_cursor] = 1.0
    cursor = end
    row_cursor += 1
    if cursor != equality_nonzero_count or row_cursor != equality_constraint_count:
        raise RuntimeError("internal sparse LP assembly count mismatch")

    constraints = coo_matrix(
        (values, (row_indices, column_indices)),
        shape=(equality_constraint_count, variable_count),
    ).tocsr()
    start = time.perf_counter()
    result = linprog(
        objective,
        A_eq=constraints,
        b_eq=right_hand_side,
        bounds=(0.0, None),
        method="highs",
        options={
            "presolve": True,
            "primal_feasibility_tolerance": float(primal_feasibility_tolerance),
            "dual_feasibility_tolerance": float(dual_feasibility_tolerance),
            "ipm_optimality_tolerance": float(ipm_optimality_tolerance),
        },
    )
    runtime_seconds = time.perf_counter() - start
    if not result.success or result.x is None or result.fun is None:
        raise RuntimeError(
            f"centralized fixed-support LP failed with status {result.status}: "
            f"{result.message}"
        )

    weights = np.asarray(result.x[:support_size], dtype=np.float64)
    residual = np.asarray(result.eqlin.residual, dtype=np.float64)
    return CentralizedFixedSupportResult(
        weights=weights,
        objective=float(result.fun),
        solver="scipy.optimize.linprog(method='highs')",
        status=int(result.status),
        message=str(result.message),
        success=bool(result.success),
        iterations=int(result.nit),
        runtime_seconds=float(runtime_seconds),
        variable_count=variable_count,
        equality_constraint_count=equality_constraint_count,
        equality_nonzero_count=equality_nonzero_count,
        maximum_equality_residual=float(np.max(np.abs(residual))),
        simplex_sum_error=float(abs(weights.sum() - 1.0)),
        minimum_weight=float(weights.min()),
    )
