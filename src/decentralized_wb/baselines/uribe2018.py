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

METHOD_ID = "uribe_2018_distributed_agd"
PAPER = "Uribe et al. 2018, Distributed Computation of Wasserstein Barycenters over Networks"


def run(
    *,
    measures: list[DiscreteMeasure],
    fixed_support: np.ndarray,
    mixing_matrix: np.ndarray,
    rounds: int,
    gossip_steps: int = 1,
    step_size: float = 0.8,
    smoothing: float = 0.1,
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
    logits = np.zeros_like(histograms)
    momentum = np.array(logits, dtype=np.float64, copy=True)
    objective_measures = measures if evaluation_measures is None else evaluation_measures
    mixing_operator = prepare_mixing_operator(mixing_matrix)

    round_numbers: list[int] = []
    objective_values: list[float] = []
    consensus_values: list[float] = []
    update_values: list[float] = []
    rng = np.random.default_rng(int(seed))
    previous_weights = softmax_rows(logits + 1e-12 * rng.standard_normal(logits.shape))
    step = float(step_size) / max(float(smoothing), 1e-12)
    metric = str(convergence_metric).lower().strip()
    converged_by_policy = False
    stopping_reason = "max_rounds"

    for round_idx in range(int(rounds)):
        weights_stack = softmax_rows(momentum)
        gradient = weights_stack - histograms
        mixed_gradient = mix_rows(gradient, mixing_operator, gossip_steps)
        next_logits = logits - step * mixed_gradient
        beta = float(round_idx + 1) / float(round_idx + 4)
        momentum = next_logits + beta * (next_logits - logits)
        logits = next_logits
        next_weights = softmax_rows(logits)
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

    final_weights_stack = softmax_rows(logits)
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
            "algorithm_family": "distributed_accelerated_gradient",
            "smoothing": float(smoothing),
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
