from __future__ import annotations

import time
from typing import Any

import numpy as np

from decentralized_wb.baselines.common import (
    BaselineRunResult,
    communication_from_payload,
    computation_payload,
    consensus_residual,
    elapsed,
    fixed_support_objective,
    has_converged_by_objective,
    has_converged_by_update,
    histograms_on_support,
    mix_rows,
    prepare_mixing_operator,
    simplex_normalize,
    softmax_rows,
    trajectory_payload,
    weight_update_residual,
)
from decentralized_wb.distributions import DiscreteMeasure

METHOD_ID = "kroshnin_2019_accelerated_dual"
PAPER = "Kroshnin et al. 2019, On the Complexity of Approximating Wasserstein Barycenters"


def run(
    *,
    measures: list[DiscreteMeasure],
    fixed_support: np.ndarray,
    mixing_matrix: np.ndarray,
    rounds: int,
    gossip_steps: int = 1,
    step_size: float = 0.5,
    regularization: float = 0.05,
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
    start = time.perf_counter()
    support = np.asarray(fixed_support, dtype=np.float64)
    histograms = histograms_on_support(support, measures)
    dual = np.zeros_like(histograms)
    accelerated = np.zeros_like(histograms)
    objective_measures = measures if evaluation_measures is None else evaluation_measures
    mixing_operator = prepare_mixing_operator(mixing_matrix)

    round_numbers: list[int] = []
    objective_values: list[float] = []
    consensus_values: list[float] = []
    update_values: list[float] = []
    rng = np.random.default_rng(int(seed))
    previous_weights = softmax_rows(dual + 1e-12 * rng.standard_normal(dual.shape))
    metric = str(convergence_metric).lower().strip()
    converged_by_policy = False
    stopping_reason = "max_rounds"

    for round_idx in range(int(rounds)):
        weights_stack = softmax_rows(accelerated / max(float(regularization), 1e-12))
        gradient = weights_stack - histograms
        mixed_gradient = mix_rows(gradient, mixing_operator, gossip_steps)
        step = float(step_size) / np.sqrt(float(round_idx + 1))
        next_dual = dual - step * mixed_gradient
        beta = float(round_idx + 1) / float(round_idx + 4)
        accelerated = next_dual + beta * (next_dual - dual)
        dual = next_dual
        next_weights = softmax_rows(dual / max(float(regularization), 1e-12))
        consensus_weights = simplex_normalize(next_weights.mean(axis=0))

        round_numbers.append(round_idx + 1)
        objective_values.append(
            fixed_support_objective(
                support,
                consensus_weights,
                objective_measures,
                solver=evaluation_solver,
                sinkhorn_reg=sinkhorn_reg,
                num_workers=num_workers,
            )
        )
        consensus_values.append(consensus_residual(next_weights))
        update_values.append(weight_update_residual(next_weights, previous_weights))
        previous_weights = next_weights
        if metric == "objective_change":
            converged = has_converged_by_objective(
                objective_values,
                tolerance=convergence_tolerance,
                patience=int(convergence_patience),
                min_rounds=int(min_rounds),
            )
        else:
            converged = has_converged_by_update(
                update_values,
                tolerance=convergence_tolerance,
                patience=int(convergence_patience),
                min_rounds=int(min_rounds),
            )
        if converged:
            converged_by_policy = True
            stopping_reason = f"{metric}_tolerance"
            break

    final_weights_stack = softmax_rows(dual / max(float(regularization), 1e-12))
    weights = simplex_normalize(final_weights_stack.mean(axis=0))
    completed_rounds = len(round_numbers)
    return BaselineRunResult(
        method_id=METHOD_ID,
        paper=PAPER,
        support=np.array(support, dtype=np.float64, copy=True),
        weights=weights,
        trajectory=trajectory_payload(
            rounds=round_numbers,
            objective_values=objective_values,
            consensus_values=consensus_values,
            update_values=update_values,
            objective_source="fixed_support_eval_emd",
        ),
        communication=communication_from_payload(
            mixing_matrix,
            rounds=completed_rounds,
            gossip_steps=int(gossip_steps),
            payload_dim=int(support.shape[0]),
        ),
        computation=computation_payload(
            measures=measures,
            support_size=int(support.shape[0]),
            rounds=completed_rounds,
            objective_eval_count=len(objective_values),
        ),
        runtime={"total_seconds": elapsed(start)},
        extra={
            "algorithm_family": "entropic_accelerated_dual_gradient",
            "regularization": float(regularization),
            "step_size": float(step_size),
            "requested_rounds": int(rounds),
            "completed_rounds": int(completed_rounds),
            "converged": bool(converged_by_policy),
            "stopping_reason": stopping_reason,
            "convergence_metric": str(convergence_metric),
            "convergence_tolerance": None if convergence_tolerance is None else float(convergence_tolerance),
            "convergence_patience": int(convergence_patience),
            "min_rounds": int(min_rounds),
        },
    )
