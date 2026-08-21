from __future__ import annotations

import time
from typing import Any

import numpy as np

from decentralized_wb.baselines.common import (
    BaselineRunResult,
    communication_from_payload,
    computation_payload,
    fixed_support_objective,
    has_converged_by_objective,
    has_converged_by_update,
    simplex_normalize,
    trajectory_payload,
)
from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.fixed_support import DvurechenskiiAPDSGDFixedSupportRunner

METHOD_ID = "dvurechenskii_2018_apdsgd"
PAPER = "Dvurechenskii et al. 2018, Decentralize and Randomize: Faster Algorithm for Wasserstein Barycenters"


def _adjacency_from_mixing(mixing_matrix: np.ndarray) -> np.ndarray:
    mixing = np.asarray(mixing_matrix, dtype=np.float64)
    adjacency = ((mixing > 0.0) & ~np.eye(mixing.shape[0], dtype=bool)).astype(np.float64)
    return np.maximum(adjacency, adjacency.T)


def run(
    *,
    measures: list[DiscreteMeasure],
    fixed_support: np.ndarray,
    mixing_matrix: np.ndarray,
    adjacency_matrix: np.ndarray | None = None,
    rounds: int,
    gamma: float = 0.1,
    batch_size: int = 100,
    node_batch_size: int = 32,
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
    adjacency = _adjacency_from_mixing(mixing_matrix) if adjacency_matrix is None else np.asarray(adjacency_matrix, dtype=np.float64)
    runner = DvurechenskiiAPDSGDFixedSupportRunner(
        measures=measures,
        fixed_support=support,
        adjacency_matrix=adjacency,
        rounds=int(rounds),
        gamma=float(gamma),
        batch_size=int(batch_size),
        node_batch_size=int(node_batch_size),
        seed=int(seed),
    )
    objective_measures = measures if evaluation_measures is None else evaluation_measures
    round_numbers: list[int] = []
    objective_values: list[float] = []
    consensus_values: list[float] = []
    update_values: list[float] = []
    metric = str(convergence_metric).lower().strip()
    converged_by_policy = False
    stopping_reason = "max_rounds"
    stochastic_sample_count = 0
    support_fixed_error = 0.0
    for _ in range(int(rounds)):
        item = runner.step()
        stochastic_sample_count += int(item.metrics["sample_count"])
        support_fixed_error = max(support_fixed_error, float(item.metrics["support_fixed_error"]))
        weights = simplex_normalize(np.asarray(item.next_weights, dtype=np.float64).mean(axis=0))
        round_numbers.append(int(item.round_idx) + 1)
        objective_values.append(
            fixed_support_objective(
                support,
                weights,
                objective_measures,
                solver=evaluation_solver,
                sinkhorn_reg=sinkhorn_reg,
                num_workers=num_workers,
            )
        )
        consensus_values.append(float(item.metrics["weight_consensus_residual"]))
        update_values.append(float(item.metrics["successive_weight_update_residual"]))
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

    communication = communication_from_payload(
        mixing_matrix,
        rounds=len(round_numbers),
        gossip_steps=1,
        payload_dim=int(support.shape[0]),
    )
    completed_rounds = len(round_numbers)
    return BaselineRunResult(
        method_id=METHOD_ID,
        paper=PAPER,
        support=np.array(runner.fixed_support, dtype=np.float64, copy=True),
        weights=simplex_normalize(runner.state.weights.mean(axis=0)),
        trajectory=trajectory_payload(
            rounds=round_numbers,
            objective_values=objective_values,
            consensus_values=consensus_values,
            update_values=update_values,
            objective_source="fixed_support_eval_emd",
        ),
        communication=communication,
        computation=computation_payload(
            measures=measures,
            support_size=int(support.shape[0]),
            rounds=completed_rounds,
            objective_eval_count=len(objective_values),
            stochastic_sample_count=stochastic_sample_count,
        ),
        runtime={"total_seconds": float(time.perf_counter() - start)},
        extra={
            "algorithm_family": "accelerated_primal_dual_stochastic_gradient",
            "gamma": float(gamma),
            "batch_size": int(batch_size),
            "node_batch_size": int(node_batch_size),
            "support_fixed_error": float(support_fixed_error),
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
