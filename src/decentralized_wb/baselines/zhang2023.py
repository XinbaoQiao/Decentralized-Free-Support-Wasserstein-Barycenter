from __future__ import annotations

import hashlib
import time
from typing import Any

import numpy as np

from decentralized_wb.baselines.common import (
    BYTES_PER_SCALAR,
    BaselineRunResult,
    computation_payload,
    consensus_residual,
    fixed_support_objective,
    has_converged_by_objective,
    has_converged_by_update,
    trajectory_payload,
    weight_update_residual,
)
from decentralized_wb.distributions import DiscreteMeasure

METHOD_ID = "zhang_2023_a2dwb"
PAPER = "Zhang, Qian, and Xie 2023, An Asynchronous Decentralized Algorithm for Wasserstein Barycenter Problem"
ACTIVATION_SCHEDULE = "random_permutation_sweep"
NUMERICAL_AUDIT_PROTOCOL = "a2dwb_softmax_centered_extended_precision_v2"
FLOAT64_UNIT_ROUNDOFF = float(np.finfo(np.float64).eps / 2.0)
DUAL_RECONSTRUCTION_GAMMA3 = float(
    3.0 * FLOAT64_UNIT_ROUNDOFF / (1.0 - 3.0 * FLOAT64_UNIT_ROUNDOFF)
)
MAX_EXPRESSION_RELATIVE_ERROR = float(32.0 * DUAL_RECONSTRUCTION_GAMMA3)
MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR = 1.0e-12
MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR = 1.0e-10


def _validate_inputs(
    measures: list[DiscreteMeasure],
    fixed_support: np.ndarray,
    adjacency_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if not measures:
        raise ValueError("measures must be non-empty")
    if not all(isinstance(measure, DiscreteMeasure) for measure in measures):
        raise TypeError("A2DWB currently supports only DiscreteMeasure inputs")

    support = np.asarray(fixed_support, dtype=np.float64)
    if support.ndim != 2 or support.shape[0] <= 0 or support.shape[1] <= 0:
        raise ValueError("fixed_support must have non-empty shape [support_size, dimension]")
    if not np.all(np.isfinite(support)):
        raise ValueError("fixed_support must be finite")
    if any(measure.dimension != support.shape[1] for measure in measures):
        raise ValueError("all measures must match fixed_support dimension")

    num_nodes = len(measures)
    adjacency = np.asarray(adjacency_matrix, dtype=np.float64)
    if adjacency.shape != (num_nodes, num_nodes):
        raise ValueError(f"adjacency_matrix must have shape [{num_nodes}, {num_nodes}]")
    if not np.all(np.isfinite(adjacency)):
        raise ValueError("adjacency_matrix must be finite")
    if np.any(adjacency < 0.0):
        raise ValueError("adjacency_matrix must be nonnegative")
    if not np.allclose(adjacency, adjacency.T, rtol=0.0, atol=1e-12):
        raise ValueError("adjacency_matrix must be symmetric")
    if not np.allclose(np.diag(adjacency), 0.0, rtol=0.0, atol=1e-12):
        raise ValueError("adjacency_matrix diagonal must be zero")

    if num_nodes > 1:
        reached = {0}
        frontier = [0]
        while frontier:
            node = frontier.pop()
            for neighbor in np.flatnonzero(adjacency[node] > 0.0):
                neighbor_idx = int(neighbor)
                if neighbor_idx not in reached:
                    reached.add(neighbor_idx)
                    frontier.append(neighbor_idx)
        if len(reached) != num_nodes:
            raise ValueError("adjacency_matrix must describe a connected graph")
    return np.array(support, dtype=np.float64, copy=True), np.array(adjacency, dtype=np.float64, copy=True)


def _adjacency_from_mixing(mixing_matrix: np.ndarray, *, num_nodes: int) -> np.ndarray:
    mixing = np.asarray(mixing_matrix, dtype=np.float64)
    if mixing.shape != (num_nodes, num_nodes):
        raise ValueError(f"mixing_matrix must have shape [{num_nodes}, {num_nodes}]")
    if not np.all(np.isfinite(mixing)):
        raise ValueError("mixing_matrix must be finite")
    if np.any(mixing < 0.0):
        raise ValueError("mixing_matrix must be nonnegative")
    off_diagonal = (mixing > 0.0) & ~np.eye(num_nodes, dtype=bool)
    return np.maximum(off_diagonal, off_diagonal.T).astype(np.float64)


def _resolve_theta_initialization(
    theta_initialization: str | float,
    *,
    num_nodes: int,
    support_size: int,
) -> tuple[float, str]:
    if isinstance(theta_initialization, str):
        key = theta_initialization.lower().strip()
        if key == "inverse_num_nodes":
            return 1.0 / float(num_nodes), key
        if key == "paper_literal_inverse_support_size":
            return 1.0 / float(support_size), key
        raise ValueError(
            "theta_initialization must be 'inverse_num_nodes', "
            "'paper_literal_inverse_support_size', or a positive float"
        )
    theta = float(theta_initialization)
    if not np.isfinite(theta) or not 0.0 < theta <= 1.0:
        raise ValueError("numeric theta_initialization must be finite and in (0, 1]")
    return theta, "explicit_numeric"


def _theta_next(theta: float) -> float:
    theta_squared = float(theta) ** 2
    return float((np.sqrt(theta_squared**2 + 4.0 * theta_squared) - theta_squared) / 2.0)


def _softmax_columns(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("A2DWB logits contain non-finite values")
    shifted = values - np.max(values, axis=0, keepdims=True)
    exponentials = np.exp(np.clip(shifted, -745.0, 0.0))
    normalizers = np.sum(exponentials, axis=0, keepdims=True)
    if not np.all(np.isfinite(normalizers)) or np.any(normalizers <= 0.0):
        raise FloatingPointError("A2DWB softmax normalization is non-finite or non-positive")
    probabilities = exponentials / normalizers
    if not np.all(np.isfinite(probabilities)):
        raise FloatingPointError("A2DWB softmax probabilities contain non-finite values")
    return probabilities


def _strict_simplex_normalize(weights: np.ndarray, *, context: str) -> np.ndarray:
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{context} must be a nonempty vector")
    if not np.all(np.isfinite(values)):
        raise FloatingPointError(f"{context} contains non-finite values")
    if np.min(values) < -1.0e-12:
        raise FloatingPointError(f"{context} contains materially negative values")
    clipped = np.maximum(values, 0.0)
    total = float(np.sum(clipped))
    if not np.isfinite(total) or total <= 0.0:
        raise FloatingPointError(f"{context} has non-finite or non-positive mass")
    normalized = clipped / total
    if not np.all(np.isfinite(normalized)):
        raise FloatingPointError(f"{context} normalization produced non-finite values")
    return normalized


def _cost_to_points(fixed_support: np.ndarray, points: np.ndarray) -> np.ndarray:
    difference = fixed_support[:, None, :] - points[None, :, :]
    return np.sum(np.square(difference), axis=2)


def _exact_primal_weights(
    dual_row: np.ndarray,
    fixed_support: np.ndarray,
    measure: DiscreteMeasure,
    regularization: float,
) -> np.ndarray:
    cost = _cost_to_points(fixed_support, measure.support)
    probabilities = _softmax_columns((dual_row[:, None] - cost) / float(regularization))
    return _strict_simplex_normalize(
        probabilities @ measure.weights,
        context="A2DWB exact primal weights",
    )


def _require_extended_reference_precision() -> np.finfo:
    float64_info = np.finfo(np.float64)
    reference_info = np.finfo(np.longdouble)
    if reference_info.nmant <= float64_info.nmant:
        raise RuntimeError(
            "A2DWB numerical audit protocol v2 requires np.longdouble "
            "to have a wider mantissa than float64"
        )
    return reference_info


def _extended_precision_dual_audit(
    u: np.ndarray,
    v: np.ndarray,
    theta: float,
    beta: float,
    *,
    observed: np.ndarray | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    """Compare the float64 dual expression with a wider-precision recomputation."""

    reference_info = _require_extended_reference_precision()
    u_float64 = np.asarray(u, dtype=np.float64)
    v_float64 = np.asarray(v, dtype=np.float64)
    observed_float64 = (
        u_float64 + float(theta) ** 2 * v_float64
        if observed is None
        else np.asarray(observed, dtype=np.float64)
    )
    if u_float64.shape != v_float64.shape or observed_float64.shape != u_float64.shape:
        raise ValueError("A2DWB dual audit inputs must have identical shapes")
    if u_float64.ndim not in {1, 2}:
        raise ValueError("A2DWB dual audit inputs must be one- or two-dimensional")
    if not np.isfinite(beta) or float(beta) <= 0.0:
        raise ValueError("A2DWB dual audit beta must be finite and positive")

    u_reference = u_float64.astype(np.longdouble)
    v_reference = v_float64.astype(np.longdouble)
    theta_reference = np.longdouble(float(theta))
    theta_squared_v_reference = theta_reference**2 * v_reference
    reference = u_reference + theta_squared_v_reference
    observed_reference_dtype = observed_float64.astype(np.longdouble)

    expression_scale = np.abs(u_reference) + np.abs(theta_squared_v_reference)
    expression_error = np.abs(observed_reference_dtype - reference)
    expression_relative_error = np.divide(
        expression_error,
        expression_scale,
        out=np.zeros_like(expression_error),
        where=expression_scale > 0.0,
    )

    row_axis = u_float64.ndim - 1
    observed_centered = observed_reference_dtype - np.mean(
        observed_reference_dtype, axis=row_axis, keepdims=True
    )
    reference_centered = reference - np.mean(reference, axis=row_axis, keepdims=True)
    softmax_input_error = np.max(
        np.abs(observed_centered - reference_centered) / np.longdouble(float(beta))
    )

    centered_u = u_reference - np.mean(u_reference, axis=row_axis, keepdims=True)
    centered_theta_squared_v = theta_squared_v_reference - np.mean(
        theta_squared_v_reference, axis=row_axis, keepdims=True
    )
    centered_u_norm = np.max(np.abs(centered_u), axis=row_axis)
    centered_v_norm = np.max(np.abs(centered_theta_squared_v), axis=row_axis)
    centered_reference_norm = np.max(np.abs(reference_centered), axis=row_axis)
    centered_component_norm = centered_u_norm + centered_v_norm
    centered_condition_denominator = np.maximum(
        centered_reference_norm,
        reference_info.eps * centered_component_norm,
    )
    centered_condition = np.divide(
        centered_component_norm,
        centered_condition_denominator,
        out=np.zeros_like(centered_reference_norm),
        where=centered_component_norm > 0.0,
    )

    theta_squared_v_float64 = float(theta) ** 2 * v_float64
    legacy_numerator = np.maximum(np.abs(u_float64), np.abs(theta_squared_v_float64))
    legacy_denominator = np.maximum(
        np.abs(observed_float64),
        np.finfo(np.float64).eps,
    )
    return (
        {
            "max_centered_normwise_condition_proxy": float(np.max(centered_condition)),
            "max_expression_relative_error": float(np.max(expression_relative_error)),
            "max_softmax_input_reconstruction_error": float(softmax_input_error),
            "max_cancellation_ratio": float(np.max(legacy_numerator / legacy_denominator)),
        },
        reference,
    )


def _extended_precision_primal_weights(
    dual_row: np.ndarray,
    fixed_support: np.ndarray,
    measure: DiscreteMeasure,
    regularization: float,
) -> np.ndarray:
    """Reconstruct primal weights without narrowing the reference dual."""

    reference_info = _require_extended_reference_precision()
    dual_reference = np.asarray(dual_row, dtype=np.longdouble)
    support_reference = np.asarray(fixed_support, dtype=np.longdouble)
    measure_support_reference = np.asarray(measure.support, dtype=np.longdouble)
    difference = support_reference[:, None, :] - measure_support_reference[None, :, :]
    cost = np.sum(np.square(difference), axis=2, dtype=np.longdouble)
    logits = (dual_reference[:, None] - cost) / np.longdouble(float(regularization))
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exponentials = np.exp(np.maximum(shifted, np.log(reference_info.tiny)))
    probabilities = exponentials / np.sum(exponentials, axis=0, keepdims=True)
    weights = probabilities @ np.asarray(measure.weights, dtype=np.longdouble)
    weights = np.maximum(weights, np.longdouble(0.0))
    return weights / np.sum(weights, dtype=np.longdouble)


def _extended_precision_stochastic_primal_error(
    reference_dual_row: np.ndarray,
    fixed_support: np.ndarray,
    sampled_points: np.ndarray,
    regularization: float,
    observed_primal_weights: np.ndarray,
) -> float:
    """Audit one float64 stochastic primal vector against a longdouble oracle."""

    reference_info = _require_extended_reference_precision()
    dual_reference = np.asarray(reference_dual_row, dtype=np.longdouble)
    support_reference = np.asarray(fixed_support, dtype=np.longdouble)
    sampled_points_reference = np.asarray(sampled_points, dtype=np.longdouble)
    observed_reference_dtype = np.asarray(
        observed_primal_weights,
        dtype=np.longdouble,
    )
    if dual_reference.ndim != 1 or observed_reference_dtype.shape != dual_reference.shape:
        raise ValueError(
            "A2DWB stochastic primal audit dual and observed weights must be vectors "
            "with identical shapes"
        )
    if (
        support_reference.ndim != 2
        or sampled_points_reference.ndim != 2
        or support_reference.shape[0] != dual_reference.size
        or support_reference.shape[1] != sampled_points_reference.shape[1]
        or sampled_points_reference.shape[0] <= 0
    ):
        raise ValueError("A2DWB stochastic primal audit support shapes are incompatible")
    if not np.isfinite(regularization) or float(regularization) <= 0.0:
        raise ValueError("A2DWB stochastic primal audit regularization must be positive")

    difference = (
        support_reference[:, None, :] - sampled_points_reference[None, :, :]
    )
    cost = np.sum(np.square(difference), axis=2, dtype=np.longdouble)
    logits = (
        dual_reference[:, None] - cost
    ) / np.longdouble(float(regularization))
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exponentials = np.exp(np.maximum(shifted, np.log(reference_info.tiny)))
    probabilities = exponentials / np.sum(
        exponentials,
        axis=0,
        keepdims=True,
        dtype=np.longdouble,
    )
    reference_primal_weights = np.mean(
        probabilities,
        axis=1,
        dtype=np.longdouble,
    )
    return float(
        np.sum(
            np.abs(observed_reference_dtype - reference_primal_weights),
            dtype=np.longdouble,
        )
    )


def _checkpoint_numerical_audit(
    u: np.ndarray,
    v: np.ndarray,
    theta: float,
    beta: float,
    observed_dual: np.ndarray,
    observed_primal_weights: np.ndarray,
    fixed_support: np.ndarray,
    measures: list[DiscreteMeasure],
) -> dict[str, float]:
    metrics, reference_dual = _extended_precision_dual_audit(
        u,
        v,
        theta,
        beta,
        observed=observed_dual,
    )
    reference_weights = np.stack(
        [
            _extended_precision_primal_weights(
                reference_dual[node],
                fixed_support,
                measure,
                beta,
            )
            for node, measure in enumerate(measures)
        ],
        axis=0,
    )
    observed_weights_reference_dtype = np.asarray(
        observed_primal_weights,
        dtype=np.longdouble,
    )
    metrics["max_primal_weight_l1_reconstruction_error"] = float(
        np.max(
            np.sum(
                np.abs(observed_weights_reference_dtype - reference_weights),
                axis=1,
                dtype=np.longdouble,
            )
        )
    )
    return metrics


def _stochastic_gradient(
    dual_row: np.ndarray,
    fixed_support: np.ndarray,
    measure: DiscreteMeasure,
    *,
    regularization: float,
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    sample_indices = rng.choice(measure.size, size=int(batch_size), replace=True, p=measure.weights)
    sampled_points = measure.support[np.asarray(sample_indices, dtype=np.int64)]
    cost = _cost_to_points(fixed_support, sampled_points)
    probabilities = _softmax_columns((dual_row[:, None] - cost) / float(regularization))
    gradient = np.mean(probabilities, axis=1)
    if not np.all(np.isfinite(gradient)):
        raise FloatingPointError("A2DWB stochastic gradient contains non-finite values")
    return gradient, sampled_points


def _local_laplacian_direction(
    laplacian: np.ndarray,
    node: int,
    self_gradient: np.ndarray,
    gradient_cache: np.ndarray,
    neighbors: np.ndarray,
) -> np.ndarray:
    direction = laplacian[node, node] * self_gradient
    for neighbor in neighbors:
        neighbor_idx = int(neighbor)
        direction = direction + laplacian[node, neighbor_idx] * gradient_cache[neighbor_idx]
    return np.asarray(direction, dtype=np.float64)


def run(
    *,
    measures: list[DiscreteMeasure],
    fixed_support: np.ndarray,
    rounds: int,
    adjacency_matrix: np.ndarray | None = None,
    mixing_matrix: np.ndarray | None = None,
    regularization: float = 0.05,
    step_size: float = 0.1,
    beta: float | None = None,
    gamma: float | None = None,
    batch_size: int = 100,
    activation_schedule: str = ACTIVATION_SCHEDULE,
    activation_trace_limit: int = 0,
    retain_activation_orders: bool = False,
    theta_initialization: str | float = "inverse_num_nodes",
    evaluation_measures: list[DiscreteMeasure] | None = None,
    evaluation_solver: str = "emd",
    sinkhorn_reg: float = 0.05,
    seed: int = 0,
    convergence_tolerance: float | None = None,
    convergence_metric: str = "successive_update_residual",
    convergence_patience: int = 1,
    min_rounds: int = 1,
    num_workers: int = 1,
    **_: Any,
) -> BaselineRunResult:
    """Run a controlled A²DWB baseline following Algorithm 3 and Eq. (5)-(6).

    A reported round is one seed-deterministic random-permutation activation
    sweep. Objective evaluation is offline exact EMD and is not part of the
    paper's entropy-regularized stochastic training update.
    """

    start = time.perf_counter()
    if beta is not None:
        regularization = float(beta)
    if gamma is not None:
        step_size = float(gamma)
    if int(rounds) < 0:
        raise ValueError("rounds must be nonnegative")
    if not np.isfinite(regularization) or float(regularization) <= 0.0:
        raise ValueError("regularization must be finite and positive")
    if not np.isfinite(step_size) or float(step_size) <= 0.0:
        raise ValueError("step_size must be finite and positive")
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    if int(activation_trace_limit) < 0:
        raise ValueError("activation_trace_limit must be nonnegative")
    if str(activation_schedule).lower().strip() != ACTIVATION_SCHEDULE:
        raise ValueError(f"activation_schedule must be '{ACTIVATION_SCHEDULE}'")
    if str(evaluation_solver).lower().strip() != "emd":
        raise ValueError("A2DWB controlled-baseline evaluation_solver must be 'emd'")
    metric = str(convergence_metric).lower().strip()
    if metric not in {"successive_update_residual", "objective_change"}:
        raise ValueError("convergence_metric must be 'successive_update_residual' or 'objective_change'")

    num_nodes = len(measures)
    if adjacency_matrix is None:
        if mixing_matrix is None:
            raise ValueError("adjacency_matrix is required when mixing_matrix is not provided")
        adjacency_matrix = _adjacency_from_mixing(mixing_matrix, num_nodes=num_nodes)
        graph_source = "derived_from_positive_off_diagonal_mixing_entries"
    else:
        graph_source = "explicit_adjacency_matrix"
    support, adjacency = _validate_inputs(measures, fixed_support, adjacency_matrix)
    reference_precision = _require_extended_reference_precision()
    objective_measures = measures if evaluation_measures is None else evaluation_measures
    if not objective_measures or any(measure.dimension != support.shape[1] for measure in objective_measures):
        raise ValueError("evaluation_measures must be non-empty and match fixed_support dimension")

    support_size = int(support.shape[0])
    theta, theta_mode = _resolve_theta_initialization(
        theta_initialization,
        num_nodes=num_nodes,
        support_size=support_size,
    )
    initial_theta = float(theta)
    laplacian = np.diag(np.sum(adjacency, axis=1)) - adjacency
    neighbors = [np.flatnonzero(adjacency[node] > 0.0) for node in range(num_nodes)]
    initial_active_broadcasts = int(num_nodes)
    initial_directed_messages = int(sum(neighbor_ids.size for neighbor_ids in neighbors))
    initial_communication_scalars = int(initial_directed_messages * support_size)
    rng = np.random.default_rng(int(seed))

    u = np.zeros((num_nodes, support_size), dtype=np.float64)
    v = np.zeros_like(u)
    initial_dual = u + theta**2 * v
    gradient_cache = np.stack(
        [
            _exact_primal_weights(initial_dual[node], support, measure, float(regularization))
            for node, measure in enumerate(measures)
        ],
        axis=0,
    )
    cache_versions = np.zeros(num_nodes, dtype=np.int64)
    previous_weights = np.array(gradient_cache, dtype=np.float64, copy=True)

    initial_consensus_weights = _strict_simplex_normalize(
        previous_weights.mean(axis=0),
        context="A2DWB initial offline network mean",
    )
    round_numbers: list[int] = [0]
    objective_values: list[float] = [
        fixed_support_objective(
            support,
            initial_consensus_weights,
            objective_measures,
            solver="emd",
            sinkhorn_reg=sinkhorn_reg,
            num_workers=num_workers,
        )
    ]
    consensus_values: list[float] = [consensus_residual(previous_weights)]
    update_values: list[float] = [0.0]
    cumulative_activations: list[int] = [0]
    cumulative_broadcasts: list[int] = [initial_active_broadcasts]
    cumulative_messages: list[int] = [initial_directed_messages]
    cumulative_samples: list[int] = [0]
    cumulative_runtime_seconds: list[float] = [float(time.perf_counter() - start)]
    full_expectation_entries = int(sum(measure.size for measure in measures) * support_size)
    objective_entries_per_evaluation = int(
        sum(measure.size for measure in objective_measures) * support_size
    )
    cumulative_compute_cost_entries: list[int] = [
        full_expectation_entries + objective_entries_per_evaluation
    ]
    cumulative_communication_scalars: list[int] = [initial_communication_scalars]
    initial_centered_dual = initial_dual - np.mean(initial_dual, axis=1, keepdims=True)
    initial_numerical_audit = _checkpoint_numerical_audit(
        u,
        v,
        theta,
        float(regularization),
        initial_dual,
        previous_weights,
        support,
        measures,
    )
    state_audit_checkpoints: list[dict[str, Any]] = [
        {
            "round": 0,
            "theta": float(theta),
            "max_abs_u": float(np.max(np.abs(u))),
            "max_abs_theta_squared_v": 0.0,
            "max_abs_omega": float(np.max(np.abs(initial_dual))),
            "max_abs_delta": 0.0,
            "max_abs_centered_dual": float(np.max(np.abs(initial_centered_dual))),
            "max_simplex_sum_error": float(
                np.max(np.abs(np.sum(previous_weights, axis=1) - 1.0))
            ),
            "min_primal_weight": float(np.min(previous_weights)),
            "max_effective_step_coefficient": 0.0,
            **initial_numerical_audit,
        }
    ]
    activation_audit_maxima = {
        "max_centered_normwise_condition_proxy": 0.0,
        "max_expression_relative_error": 0.0,
        "max_softmax_input_reconstruction_error": 0.0,
        "max_primal_weight_l1_reconstruction_error": 0.0,
        "max_cancellation_ratio": 0.0,
    }
    activation_orders: list[list[int]] = []
    activation_order_summaries: list[dict[str, Any]] = []
    activation_trace: list[dict[str, Any]] = []
    activation_trace_total = 0
    last_broadcast_activation = np.zeros(num_nodes, dtype=np.int64)
    staleness_age_sum = 0
    staleness_age_max = 0
    staleness_observation_count = 0
    activations = 0
    broadcasts = initial_active_broadcasts
    messages = initial_directed_messages
    stochastic_samples = 0
    converged_by_policy = False
    stopping_reason = "max_rounds"

    for sweep_idx in range(int(rounds)):
        order = [int(node) for node in rng.permutation(num_nodes)]
        sweep_max_abs_omega = 0.0
        sweep_max_abs_delta = 0.0
        sweep_max_effective_step_coefficient = 0.0
        sweep_activation_audit_maxima = {
            field: 0.0 for field in activation_audit_maxima
        }
        encoded_order = ",".join(str(node) for node in order).encode("ascii")
        activation_order_summaries.append(
            {
                "sweep": int(sweep_idx + 1),
                "num_nodes": int(num_nodes),
                "sha256": hashlib.sha256(encoded_order).hexdigest(),
                "first_nodes": order[: min(4, num_nodes)],
                "last_nodes": order[max(0, num_nodes - 4) :],
            }
        )
        if bool(retain_activation_orders):
            activation_orders.append(order)
        for node in order:
            omega = u[node] + theta**2 * v[node]
            if not np.all(np.isfinite(omega)):
                raise FloatingPointError("A2DWB omega contains non-finite values")
            activation_numerical_audit, reference_omega = _extended_precision_dual_audit(
                u[node],
                v[node],
                theta,
                float(regularization),
                observed=omega,
            )
            sweep_max_abs_omega = max(
                sweep_max_abs_omega,
                float(np.max(np.abs(omega))),
            )
            should_trace = len(activation_trace) < int(activation_trace_limit)
            neighbor_versions = (
                {str(int(neighbor)): int(cache_versions[int(neighbor)]) for neighbor in neighbors[node]}
                if should_trace
                else None
            )
            neighbor_ages = [
                int(activations - last_broadcast_activation[int(neighbor)]) for neighbor in neighbors[node]
            ]
            staleness_age_sum += int(sum(neighbor_ages))
            staleness_age_max = max(staleness_age_max, max(neighbor_ages, default=0))
            staleness_observation_count += len(neighbor_ages)
            fresh_gradient, sampled_points = _stochastic_gradient(
                omega,
                support,
                measures[node],
                regularization=float(regularization),
                batch_size=int(batch_size),
                rng=rng,
            )
            activation_numerical_audit[
                "max_primal_weight_l1_reconstruction_error"
            ] = _extended_precision_stochastic_primal_error(
                reference_omega,
                support,
                sampled_points,
                float(regularization),
                fresh_gradient,
            )
            for field in activation_audit_maxima:
                activation_audit_maxima[field] = max(
                    activation_audit_maxima[field],
                    activation_numerical_audit[field],
                )
                sweep_activation_audit_maxima[field] = max(
                    sweep_activation_audit_maxima[field],
                    activation_numerical_audit[field],
                )
            previous_self_version = int(cache_versions[node])
            gradient_cache[node] = fresh_gradient
            cache_versions[node] += 1

            # Algorithm 3 writes ``g_i + sum_j W_ij stale_g_j``.  Eq. (5)
            # requires the complete local Laplacian row, including W_ii g_i.
            laplacian_gradient = _local_laplacian_direction(
                laplacian,
                node,
                fresh_gradient,
                gradient_cache,
                neighbors[node],
            )

            effective_step_coefficient = float(step_size) / (float(num_nodes) * theta)
            delta = effective_step_coefficient * laplacian_gradient
            if not np.all(np.isfinite(delta)):
                raise FloatingPointError("A2DWB delta contains non-finite values")
            sweep_max_abs_delta = max(
                sweep_max_abs_delta,
                float(np.max(np.abs(delta))),
            )
            sweep_max_effective_step_coefficient = max(
                sweep_max_effective_step_coefficient,
                effective_step_coefficient,
            )
            u[node] -= delta
            v[node] += (1.0 - float(num_nodes) * theta) / (theta**2) * delta
            if not np.all(np.isfinite(u[node])) or not np.all(np.isfinite(v[node])):
                raise FloatingPointError("A2DWB accelerated state contains non-finite values")

            activations += 1
            last_broadcast_activation[node] = int(activations)
            broadcasts += 1
            messages += int(neighbors[node].size)
            stochastic_samples += int(batch_size)
            activation_trace_total += 1
            if should_trace:
                activation_trace.append(
                    {
                        "sweep": int(sweep_idx + 1),
                        "node": int(node),
                        "self_gradient_version_before": previous_self_version,
                        "self_gradient_version_after": int(cache_versions[node]),
                        "neighbor_cache_versions_used": neighbor_versions,
                        **activation_numerical_audit,
                    }
                )
            theta = _theta_next(theta)

        dual = u + theta**2 * v
        node_weights = np.stack(
            [
                _exact_primal_weights(dual[node], support, measure, float(regularization))
                for node, measure in enumerate(measures)
            ],
            axis=0,
        )
        consensus_weights = _strict_simplex_normalize(
            node_weights.mean(axis=0),
            context="A2DWB offline network mean",
        )
        theta_squared_v = theta**2 * v
        if not np.all(np.isfinite(dual)) or not np.all(np.isfinite(theta_squared_v)):
            raise FloatingPointError("A2DWB checkpoint state contains non-finite values")
        centered_dual = dual - np.mean(dual, axis=1, keepdims=True)
        checkpoint_numerical_audit = _checkpoint_numerical_audit(
            u,
            v,
            theta,
            float(regularization),
            dual,
            node_weights,
            support,
            measures,
        )
        for field in sweep_activation_audit_maxima:
            checkpoint_numerical_audit[field] = max(
                checkpoint_numerical_audit[field],
                sweep_activation_audit_maxima[field],
            )
        state_audit_checkpoints.append(
            {
                "round": int(sweep_idx + 1),
                "theta": float(theta),
                "max_abs_u": float(np.max(np.abs(u))),
                "max_abs_theta_squared_v": float(np.max(np.abs(theta_squared_v))),
                "max_abs_omega": float(sweep_max_abs_omega),
                "max_abs_delta": float(sweep_max_abs_delta),
                "max_abs_centered_dual": float(np.max(np.abs(centered_dual))),
                "max_simplex_sum_error": float(
                    np.max(np.abs(np.sum(node_weights, axis=1) - 1.0))
                ),
                "min_primal_weight": float(np.min(node_weights)),
                "max_effective_step_coefficient": float(
                    sweep_max_effective_step_coefficient
                ),
                **checkpoint_numerical_audit,
            }
        )
        round_numbers.append(sweep_idx + 1)
        objective_values.append(
            fixed_support_objective(
                support,
                consensus_weights,
                objective_measures,
                solver="emd",
                sinkhorn_reg=sinkhorn_reg,
                num_workers=num_workers,
            )
        )
        consensus_values.append(consensus_residual(node_weights))
        update_values.append(weight_update_residual(node_weights, previous_weights))
        previous_weights = node_weights
        cumulative_activations.append(activations)
        cumulative_broadcasts.append(broadcasts)
        cumulative_messages.append(messages)
        cumulative_samples.append(stochastic_samples)
        cumulative_runtime_seconds.append(float(time.perf_counter() - start))
        completed_sweeps = sweep_idx + 1
        cumulative_compute_cost_entries.append(
            int(
                full_expectation_entries
                + stochastic_samples * support_size
                + completed_sweeps * full_expectation_entries
                + (completed_sweeps + 1) * objective_entries_per_evaluation
            )
        )
        cumulative_communication_scalars.append(int(messages * support_size))

        if metric == "objective_change":
            converged = has_converged_by_objective(
                objective_values,
                tolerance=convergence_tolerance,
                patience=int(convergence_patience),
                min_rounds=int(min_rounds),
            )
        else:
            converged = has_converged_by_update(
                update_values[1:],
                tolerance=convergence_tolerance,
                patience=int(convergence_patience),
                min_rounds=int(min_rounds),
            )
        if converged:
            converged_by_policy = True
            stopping_reason = f"{metric}_tolerance"
            break

    if len(round_numbers) > 1:
        final_node_weights = previous_weights
    else:
        final_node_weights = np.stack(
            [
                _exact_primal_weights(initial_dual[node], support, measure, float(regularization))
                for node, measure in enumerate(measures)
            ],
            axis=0,
        )
    weights = _strict_simplex_normalize(
        final_node_weights.mean(axis=0),
        context="A2DWB final offline network mean",
    )
    completed_rounds = len(round_numbers) - 1
    directed_messages_per_sweep = int(sum(item.size for item in neighbors))
    communication_scalars = int(messages * support_size)
    trajectory = trajectory_payload(
        rounds=round_numbers,
        objective_values=objective_values,
        consensus_values=consensus_values,
        update_values=update_values,
        objective_source="offline_fixed_support_exact_emd_on_node_average_primal_weights",
    )
    trajectory.update(
        {
            "cumulative_node_activations": cumulative_activations,
            "cumulative_broadcasts": cumulative_broadcasts,
            "cumulative_directed_messages": cumulative_messages,
            "cumulative_stochastic_samples": cumulative_samples,
            "cumulative_runtime_seconds": cumulative_runtime_seconds,
            "cumulative_compute_cost_entries": cumulative_compute_cost_entries,
            "cumulative_communication_scalars": cumulative_communication_scalars,
        }
    )
    computation = computation_payload(
        measures=measures,
        support_size=support_size,
        rounds=completed_rounds,
        objective_eval_count=len(objective_values),
        stochastic_sample_count=stochastic_samples,
    )
    computation.update(
        {
            "training_cost_entries": int(
                full_expectation_entries
                + stochastic_samples * support_size
                + completed_rounds * full_expectation_entries
            ),
            "objective_cost_entries": int(
                len(objective_values) * objective_entries_per_evaluation
            ),
            "initial_cache_cost_entries": full_expectation_entries,
            "primal_reconstruction_cost_entries": int(completed_rounds * full_expectation_entries),
            "stochastic_samples": int(stochastic_samples),
            "objective_cost_entries_per_evaluation": objective_entries_per_evaluation,
        }
    )
    checkpoint_audit_maxima = {
        field: float(max(item[field] for item in state_audit_checkpoints))
        for field in (
            "max_centered_normwise_condition_proxy",
            "max_expression_relative_error",
            "max_softmax_input_reconstruction_error",
            "max_primal_weight_l1_reconstruction_error",
            "max_cancellation_ratio",
        )
    }
    overall_audit_maxima = dict(checkpoint_audit_maxima)
    audit_limits = {
        "max_expression_relative_error": MAX_EXPRESSION_RELATIVE_ERROR,
        "max_softmax_input_reconstruction_error": (
            MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
        ),
        "max_primal_weight_l1_reconstruction_error": (
            MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
        ),
    }
    passes_numerical_audit = all(
        overall_audit_maxima[field] <= limit for field, limit in audit_limits.items()
    )

    return BaselineRunResult(
        method_id=METHOD_ID,
        paper=PAPER,
        support=np.array(support, dtype=np.float64, copy=True),
        weights=weights,
        trajectory=trajectory,
        communication={
            "rounds": int(completed_rounds),
            "payload_dim": support_size,
            "num_undirected_edges": int(directed_messages_per_sweep // 2),
            "num_directed_messages_per_sweep": directed_messages_per_sweep,
            "initialization_broadcasts": initial_active_broadcasts,
            "initialization_directed_messages": initial_directed_messages,
            "initialization_communication_scalars": initial_communication_scalars,
            "initialization_communication_bytes": int(
                initial_communication_scalars * BYTES_PER_SCALAR
            ),
            "node_activations": int(activations),
            "broadcasts": int(broadcasts),
            "num_broadcasts": int(broadcasts),
            "directed_messages": int(messages),
            "num_directed_messages": int(messages),
            "communication_scalars": communication_scalars,
            "communication_bytes": int(communication_scalars * BYTES_PER_SCALAR),
        },
        computation=computation,
        runtime={"total_seconds": float(time.perf_counter() - start)},
        extra={
            "algorithm_family": "asynchronous_accelerated_decentralized_wasserstein_barycenter",
            "numerical_audit_protocol": NUMERICAL_AUDIT_PROTOCOL,
            "claim_tier": "controlled-baseline",
            "paper_exact_promotion_status": "blocked_no_official_code_or_complete_settings",
            "blocking_inputs": [
                "official_author_code",
                "complete_experiment_hyperparameters_and_activation_timing",
                "paper_exact_data_preprocessing_and_seed_contract",
            ],
            "proxy_inputs": [
                "project_empirical_discrete_measures_for_the_paper_semidiscrete_sampling_oracle",
                "project_fixed_support_and_graph",
                "random_permutation_sweep_as_a_deterministic_round_budget",
            ],
            "metric_name": "exact_emd_wb_objective",
            "paper_regularized_setting": "entropy_regularized_semi_discrete_wasserstein_barycenter",
            "beta": float(regularization),
            "gamma": float(step_size),
            "regularization_beta": float(regularization),
            "step_size_gamma": float(step_size),
            "batch_size": int(batch_size),
            "activation_schedule": ACTIVATION_SCHEDULE,
            "round_definition": "one_seed_deterministic_random_permutation_activation_sweep",
            "display_round_semantics": "random_permutation_sweep_of_all_nodes",
            "readout_type": "offline_network_mean",
            "centralized_at_evaluation": True,
            "paper_id": "2304.11653",
            "paper_version": "v1",
            "theta_initialization": theta_mode,
            "theta_initial_value": initial_theta,
            "theta_final_value": float(theta),
            "theta_notation_resolution": (
                "default uses Algorithm 1/Theorem 2 theta_1=1/m with m=num_nodes; "
                "Algorithm 3's theta_1=1/n can be selected literally as inverse support size"
            ),
            "laplacian_gradient_resolution": (
                "Eq.(5)-consistent complete local row L_ii*g_i + sum_{j in neighbors} "
                "L_ij*stale_g_j; this resolves Algorithm 3's literal unscaled g_i ambiguity"
            ),
            "gradient_cache_semantics": (
                "one most-recent broadcast gradient per source node; a neighbor uses that "
                "source's last broadcast until the source activates again"
            ),
            "gradient_cache_shape": [int(num_nodes), support_size],
            "initial_cache_priming": (
                "deterministic full-support empirical expectation at zero dual, outside "
                "measured activation sweeps but included in communication counters"
            ),
            "initial_cache_broadcasts_charged": True,
            "initial_cache_messages_charged": True,
            "initial_cache_active_broadcasts": initial_active_broadcasts,
            "initial_cache_directed_messages": initial_directed_messages,
            "initial_cache_communication_scalars": initial_communication_scalars,
            "initial_cache_broadcast_model": (
                "each node broadcasts its support-sized gradient once to its neighbors; "
                "one directed message is charged per positive off-diagonal adjacency entry"
            ),
            "initial_communication_accounting": (
                "Algorithm 3 cache priming is represented by deterministic initialization and "
                "charged at round 0 as one full-graph initial gradient-sharing phase"
            ),
            "evaluation_protocol": (
                "offline exact EMD on the average of all node primal weights; evaluation "
                "does not alter the entropy-regularized stochastic training state"
            ),
            "graph_source": graph_source,
            "activation_orders": activation_orders,
            "activation_orders_retained": bool(retain_activation_orders),
            "activation_order_summaries": activation_order_summaries,
            "activation_trace": activation_trace,
            "activation_trace_limit": int(activation_trace_limit),
            "activation_trace_total": int(activation_trace_total),
            "activation_trace_retained": int(len(activation_trace)),
            "activation_trace_dropped": int(activation_trace_total - len(activation_trace)),
            "staleness_summary": {
                "unit": "intervening_node_activations_since_neighbor_last_broadcast",
                "observation_count": int(staleness_observation_count),
                "mean": (
                    float(staleness_age_sum) / float(staleness_observation_count)
                    if staleness_observation_count
                    else 0.0
                ),
                "max": int(staleness_age_max),
            },
            "state_audit": {
                "protocol": NUMERICAL_AUDIT_PROTOCOL,
                "strict_simplex_normalization": True,
                "raw_state_nonfinite_count": 0,
                "simplex_fallback_count": 0,
                "reference_precision": {
                    "dtype": "longdouble",
                    "bits": int(reference_precision.nmant + 1),
                    "eps": float(reference_precision.eps),
                    "float64_bits": int(np.finfo(np.float64).nmant + 1),
                },
                "reference_precision_bits": int(reference_precision.nmant + 1),
                "reference_precision_eps": float(reference_precision.eps),
                "float64_unit_roundoff": FLOAT64_UNIT_ROUNDOFF,
                "dual_reconstruction_gamma3": DUAL_RECONSTRUCTION_GAMMA3,
                "limits": audit_limits,
                "binding_metrics": [
                    "max_expression_relative_error",
                    "max_softmax_input_reconstruction_error",
                    "max_primal_weight_l1_reconstruction_error",
                ],
                "passes_numerical_audit": bool(passes_numerical_audit),
                "checkpoints": state_audit_checkpoints,
                "activation_summary": {
                    "activation_count": int(activation_trace_total),
                    **activation_audit_maxima,
                },
                "max_abs_centered_dual": float(
                    max(item["max_abs_centered_dual"] for item in state_audit_checkpoints)
                ),
                **overall_audit_maxima,
                "state_decomposition_condition_proxy": {
                    "metric": "max_cancellation_ratio",
                    "binding": False,
                    "reason": (
                        "legacy elementwise telemetry is unbounded near zero reconstructed "
                        "dual entries and is not a forward-error acceptance criterion"
                    ),
                    "max": overall_audit_maxima["max_cancellation_ratio"],
                },
                "max_simplex_sum_error": float(
                    max(item["max_simplex_sum_error"] for item in state_audit_checkpoints)
                ),
                "min_primal_weight": float(
                    min(item["min_primal_weight"] for item in state_audit_checkpoints)
                ),
            },
            "documented_deviations": [
                "controlled random-permutation sweeps replace wall-clock activation and network-delay simulation",
                "finite empirical DiscreteMeasure sampling replaces the paper's continuous-measure oracle",
                "initial gradient caches use deterministic full-support expectations rather than stochastic samples",
                "offline centralized network-mean primal readout with exact EMD is used only for comparison",
                "Eq.(5)'s complete Laplacian row resolves Algorithm 3's unscaled self-gradient ambiguity",
                "theta_1 defaults to inverse num_nodes following Algorithm 1/Theorem 2 rather than Algorithm 3's n notation",
            ],
            "requested_rounds": int(rounds),
            "completed_rounds": int(completed_rounds),
            "converged": bool(converged_by_policy),
            "stopping_reason": stopping_reason,
            "convergence_metric": metric,
            "convergence_tolerance": None if convergence_tolerance is None else float(convergence_tolerance),
            "convergence_patience": int(convergence_patience),
            "min_rounds": int(min_rounds),
            "support_fixed_error": 0.0,
        },
    )
