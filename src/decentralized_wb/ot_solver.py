from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Any, Literal

import numpy as np
import ot

from decentralized_wb.distributions import DiscreteMeasure, normalize_weights


SINKHORN_METHOD = "sinkhorn"
SINKHORN_NUM_ITER_MAX = 1000
SINKHORN_STOP_THR = 1e-9
SINKHORN_DTYPE = np.dtype(np.float64)
DEFAULT_MARGINAL_TOL = 1e-6
AuditScope = Literal[
    "update_local_ot",
    "round_diagnostic",
    "exact_emd_evaluation",
    "unspecified",
]
AUDIT_SCOPES: tuple[AuditScope, ...] = (
    "update_local_ot",
    "round_diagnostic",
    "exact_emd_evaluation",
    "unspecified",
)


@dataclass
class _SolverAuditCounters:
    solver_requested: dict[str, int]
    effective_solver: dict[str, int]
    sinkhorn_calls: int = 0
    sinkhorn_converged: int = 0
    sinkhorn_not_converged: int = 0
    sinkhorn_iteration_count: int = 0
    sinkhorn_iteration_total: int = 0
    sinkhorn_iteration_min: int | None = None
    sinkhorn_iteration_max: int | None = None
    max_sinkhorn_final_error: float | None = None
    emd_fallbacks: int = 0


def _empty_audit_counters() -> _SolverAuditCounters:
    return _SolverAuditCounters(
        solver_requested={"emd": 0, "sinkhorn": 0},
        effective_solver={"emd": 0, "sinkhorn": 0},
    )


def _empty_ot_solver_audit() -> dict[str, _SolverAuditCounters]:
    return {
        "aggregate": _empty_audit_counters(),
        **{scope: _empty_audit_counters() for scope in AUDIT_SCOPES},
    }


_OT_SOLVER_AUDIT_LOCK = Lock()
_OT_SOLVER_AUDIT = _empty_ot_solver_audit()


def reset_ot_solver_audit() -> None:
    """Reset the process-level OT solver audit atomically."""

    global _OT_SOLVER_AUDIT
    with _OT_SOLVER_AUDIT_LOCK:
        _OT_SOLVER_AUDIT = _empty_ot_solver_audit()


def _snapshot_counters(counters: _SolverAuditCounters) -> dict[str, Any]:
    requested = dict(counters.solver_requested)
    effective = dict(counters.effective_solver)
    if effective.get("sinkhorn", 0) and effective.get("emd", 0):
        effective_status = "mixed"
    elif effective.get("sinkhorn", 0):
        effective_status = "sinkhorn"
    elif effective.get("emd", 0):
        effective_status = "emd"
    else:
        effective_status = "none"
    iteration_count = counters.sinkhorn_iteration_count
    iteration_total = counters.sinkhorn_iteration_total
    snapshot = {
        "solver_requested": requested,
        "effective_solver": effective,
        "effective_solver_status": effective_status,
        "sinkhorn_calls": counters.sinkhorn_calls,
        "converged_count": counters.sinkhorn_converged,
        "nonconverged_count": counters.sinkhorn_not_converged,
        "fallback_count": counters.emd_fallbacks,
        "sinkhorn_converged": counters.sinkhorn_converged,
        "sinkhorn_not_converged": counters.sinkhorn_not_converged,
        "iterations": {
            "count": iteration_count,
            "total": iteration_total,
            "min": counters.sinkhorn_iteration_min,
            "max": counters.sinkhorn_iteration_max,
            "mean": None if iteration_count == 0 else float(iteration_total / iteration_count),
        },
        "max_final_error": counters.max_sinkhorn_final_error,
        "emd_fallbacks": counters.emd_fallbacks,
    }
    snapshot["sinkhorn_iterations"] = dict(snapshot["iterations"])
    snapshot["max_sinkhorn_final_error"] = snapshot["max_final_error"]
    return snapshot


def get_ot_solver_audit() -> dict[str, Any]:
    """Return a JSON-serializable snapshot of aggregate and purpose-scoped OT use."""

    with _OT_SOLVER_AUDIT_LOCK:
        snapshot = _snapshot_counters(_OT_SOLVER_AUDIT["aggregate"])
        snapshot["scopes"] = {
            scope: _snapshot_counters(_OT_SOLVER_AUDIT[scope])
            for scope in AUDIT_SCOPES
        }
        snapshot["numeric_contract"] = {
            "library": "POT",
            "method": SINKHORN_METHOD,
            "numItermax": SINKHORN_NUM_ITER_MAX,
            "stopThr": SINKHORN_STOP_THR,
            "warn": True,
            "warmstart": None,
            "dtype": SINKHORN_DTYPE.name,
            "cost_metric": "sqeuclidean",
            "cost_scaling": "none",
            "marginal_tol": DEFAULT_MARGINAL_TOL,
            "fallback_policy": "caller_controlled_allow_emd_fallback_default_true",
            "convergence_policy": "final_error_lt_stopThr_and_niter_lt_numItermax_minus_one",
            "iterations_semantics": "executed_iterations_equals_niter_plus_one",
        }
    return snapshot


def snapshot_ot_solver_audit() -> dict[str, Any]:
    """Compatibility alias with an explicit snapshot-oriented name."""

    return get_ot_solver_audit()


def _audit_targets(scope: AuditScope) -> tuple[_SolverAuditCounters, _SolverAuditCounters]:
    return _OT_SOLVER_AUDIT["aggregate"], _OT_SOLVER_AUDIT[scope]


def _record_solver_requested(solver: str, scope: AuditScope) -> None:
    with _OT_SOLVER_AUDIT_LOCK:
        for counters in _audit_targets(scope):
            counters.solver_requested[solver] = counters.solver_requested.get(solver, 0) + 1


def _record_effective_solver(solver: str, scope: AuditScope) -> None:
    with _OT_SOLVER_AUDIT_LOCK:
        for counters in _audit_targets(scope):
            counters.effective_solver[solver] = counters.effective_solver.get(solver, 0) + 1


def _record_sinkhorn_result(
    *,
    scope: AuditScope,
    converged: bool,
    iterations: int | None,
    final_error: float | None,
) -> None:
    with _OT_SOLVER_AUDIT_LOCK:
        for counters in _audit_targets(scope):
            counters.sinkhorn_calls += 1
            if converged:
                counters.sinkhorn_converged += 1
            else:
                counters.sinkhorn_not_converged += 1
            if iterations is not None:
                counters.sinkhorn_iteration_count += 1
                counters.sinkhorn_iteration_total += iterations
                current_min = counters.sinkhorn_iteration_min
                current_max = counters.sinkhorn_iteration_max
                counters.sinkhorn_iteration_min = iterations if current_min is None else min(current_min, iterations)
                counters.sinkhorn_iteration_max = iterations if current_max is None else max(current_max, iterations)
            if final_error is not None and np.isfinite(final_error):
                current_error = counters.max_sinkhorn_final_error
                counters.max_sinkhorn_final_error = (
                    final_error if current_error is None else max(current_error, final_error)
                )


def _record_emd_fallback(scope: AuditScope) -> None:
    with _OT_SOLVER_AUDIT_LOCK:
        for counters in _audit_targets(scope):
            counters.emd_fallbacks += 1


@dataclass(frozen=True)
class EMDWithDualResult:
    plan: np.ndarray
    cost_matrix: np.ndarray
    objective: float
    source_dual: np.ndarray | None
    target_dual: np.ndarray | None
    log: dict[str, object]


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
    marginal_tol: float = DEFAULT_MARGINAL_TOL,
    num_iter_max: int = 100000,
    num_threads: int = 1,
    audit_scope: AuditScope = "unspecified",
    allow_emd_fallback: bool = True,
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
    cost = np.ascontiguousarray(
        np.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=0.0),
        dtype=SINKHORN_DTYPE,
    )
    solver = str(solver).lower().strip()
    _record_solver_requested(solver, audit_scope)
    if solver == "sinkhorn":
        returned = ot.sinkhorn(
            np.ascontiguousarray(weights, dtype=SINKHORN_DTYPE),
            np.ascontiguousarray(measure.weights, dtype=SINKHORN_DTYPE),
            cost,
            reg=float(sinkhorn_reg),
            method=SINKHORN_METHOD,
            numItermax=SINKHORN_NUM_ITER_MAX,
            stopThr=SINKHORN_STOP_THR,
            log=True,
            warn=True,
            warmstart=None,
        )
        if isinstance(returned, tuple) and len(returned) == 2:
            plan, sinkhorn_log = returned
        else:
            plan, sinkhorn_log = returned, {}
        plan = np.asarray(plan, dtype=np.float64)
        valid_sinkhorn_plan = _has_valid_marginals(plan, weights, measure.weights, float(marginal_tol))
        errors = sinkhorn_log.get("err", []) if isinstance(sinkhorn_log, dict) else []
        final_error = None
        if np.size(errors):
            candidate_error = float(np.asarray(errors, dtype=np.float64).reshape(-1)[-1])
            if np.isfinite(candidate_error):
                final_error = candidate_error
        iterations_value: object = sinkhorn_log.get("niter") if isinstance(sinkhorn_log, dict) else None
        niter = int(iterations_value) if isinstance(iterations_value, (int, np.integer)) else None
        executed_iterations = None if niter is None or niter < 0 else niter + 1
        converged = bool(
            valid_sinkhorn_plan
            and final_error is not None
            and final_error < SINKHORN_STOP_THR
            and niter is not None
            and niter < SINKHORN_NUM_ITER_MAX - 1
        )
        _record_sinkhorn_result(
            scope=audit_scope,
            converged=converged,
            iterations=executed_iterations,
            final_error=final_error,
        )
        if not valid_sinkhorn_plan:
            if not allow_emd_fallback:
                raise FloatingPointError(
                    "Sinkhorn returned invalid marginals and EMD fallback is disabled"
                )
            _record_emd_fallback(audit_scope)
            plan = np.asarray(
                ot.emd(
                    weights,
                    measure.weights,
                    cost,
                    numItermax=int(num_iter_max),
                    numThreads=num_threads,
                ),
                dtype=np.float64,
            )
            _record_effective_solver("emd", audit_scope)
        elif not converged:
            raise FloatingPointError(
                "Sinkhorn returned valid marginals but did not satisfy the frozen convergence contract"
            )
        else:
            _record_effective_solver("sinkhorn", audit_scope)
    elif solver == "emd":
        plan = np.asarray(
            ot.emd(
                weights,
                measure.weights,
                cost,
                numItermax=int(num_iter_max),
                numThreads=num_threads,
            ),
            dtype=np.float64,
        )
        _record_effective_solver("emd", audit_scope)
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


def _as_optional_dual(value: object, expected_size: int) -> np.ndarray | None:
    if value is None:
        return None
    dual = np.asarray(value, dtype=np.float64)
    if dual.shape != (int(expected_size),):
        return None
    if not np.all(np.isfinite(dual)):
        return None
    return dual


def compute_emd_plan_with_dual(
    bary_support: np.ndarray,
    bary_weights: np.ndarray,
    measure: DiscreteMeasure,
    *,
    marginal_tol: float = 1e-6,
    require_dual: bool = True,
    num_iter_max: int = 100000,
    num_threads: int = 1,
) -> EMDWithDualResult:
    """Compute exact EMD plus POT dual potentials for a discrete local measure."""

    support = np.asarray(bary_support, dtype=np.float64)
    if support.ndim != 2 or support.shape[0] <= 0 or support.shape[1] <= 0:
        raise ValueError(f"bary_support must have shape [m, d], got {support.shape}")
    if support.shape[1] != measure.dimension:
        raise ValueError("bary_support and measure support dimensions must match")
    if not np.all(np.isfinite(support)):
        raise ValueError("bary_support must be finite")
    weights = normalize_weights(bary_weights, support.shape[0], name="bary_weights")

    cost = ot.dist(support, measure.support, metric="sqeuclidean")
    cost = np.ascontiguousarray(
        np.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=0.0),
        dtype=np.float64,
    )
    returned = ot.emd(
        weights,
        measure.weights,
        cost,
        log=True,
        center_dual=True,
        numItermax=int(num_iter_max),
        numThreads=int(num_threads),
    )
    if not isinstance(returned, tuple) or len(returned) != 2:
        raise FloatingPointError("POT EMD did not return a (plan, log) tuple")
    plan, log = returned
    if not isinstance(log, dict):
        log = {}
    source_dual = _as_optional_dual(log.get("u"), support.shape[0])
    target_dual = _as_optional_dual(log.get("v"), measure.size)
    if require_dual and source_dual is None:
        raise RuntimeError("POT EMD dual potential is required but log['u'] is unavailable or invalid")

    plan = np.asarray(plan, dtype=np.float64)
    if not np.all(np.isfinite(plan)):
        raise FloatingPointError("OT solver returned a non-finite plan")
    plan = np.clip(np.nan_to_num(plan, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    if float(plan.sum()) <= 0.0:
        raise FloatingPointError("OT solver returned an empty plan")
    if not _has_valid_marginals(plan, weights, measure.weights, float(marginal_tol)):
        raise FloatingPointError("OT solver returned a plan with invalid marginals")
    return EMDWithDualResult(
        plan=plan,
        cost_matrix=cost,
        objective=float(np.sum(plan * cost)),
        source_dual=source_dual,
        target_dual=target_dual,
        log=log,
    )
