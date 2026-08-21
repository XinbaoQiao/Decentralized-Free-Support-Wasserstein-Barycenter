from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import time

import numpy as np
from scipy import sparse

from decentralized_wb.agent_parallel import ordered_agent_map, validate_num_workers
from decentralized_wb.distributions import DiscreteMeasure, normalize_weights
from decentralized_wb.gossip import SPARSE_BACKEND_MIN_NODES, gossip_message_passing
from decentralized_wb.ot_solver import compute_emd_plan_with_dual
from decentralized_wb.runner import _validate_mixing_matrix


DEFAULT_MIN_WEIGHT = 1e-300


@dataclass
class FixedSupportState:
    weights: np.ndarray
    round_idx: int = 0


@dataclass(frozen=True)
class FixedSupportRoundResult:
    round_idx: int
    previous_weights: np.ndarray
    local_weights: np.ndarray
    next_weights: np.ndarray
    metrics: dict[str, float]
    gradient_sources: tuple[str, ...]
    communication_payload_shape: tuple[int, ...]


@dataclass(frozen=True)
class FixedSupportRunResult:
    history: list[FixedSupportRoundResult]
    final_state: FixedSupportState
    fixed_support: np.ndarray
    consensus_weights: np.ndarray


def _constant_step_size(step_size: float) -> Callable[[int], float]:
    def schedule(_round_idx: int) -> float:
        return float(step_size)

    return schedule


def _validate_fixed_support(fixed_support: np.ndarray) -> np.ndarray:
    support = np.asarray(fixed_support, dtype=np.float64)
    if support.ndim != 2 or support.shape[0] <= 0 or support.shape[1] <= 0:
        raise ValueError(f"fixed_support must have shape [m, d], got {support.shape}")
    if not np.all(np.isfinite(support)):
        raise ValueError("fixed_support must contain only finite values")
    copied = np.array(support, dtype=np.float64, copy=True)
    copied.setflags(write=False)
    return copied


def _as_node_weights(weights: np.ndarray | None, *, num_nodes: int, support_size: int) -> np.ndarray:
    if weights is None:
        return np.full((int(num_nodes), int(support_size)), 1.0 / float(support_size), dtype=np.float64)
    values = np.asarray(weights, dtype=np.float64)
    if values.shape == (int(support_size),):
        row = normalize_weights(values, support_size, name="initial_weights")
        return np.repeat(row[None, :], repeats=int(num_nodes), axis=0)
    if values.shape != (int(num_nodes), int(support_size)):
        raise ValueError(f"initial_weights must have shape [{support_size}] or [{num_nodes}, {support_size}]")
    return np.stack(
        [normalize_weights(row, support_size, name="initial_weights") for row in values],
        axis=0,
    )


def _renormalize_simplex(weights: np.ndarray, *, min_weight: float = DEFAULT_MIN_WEIGHT) -> np.ndarray:
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"weights must have shape [m], got {values.shape}")
    clipped = np.clip(np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0), float(min_weight), None)
    total = float(clipped.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.full_like(clipped, 1.0 / float(clipped.shape[0]))
    return clipped / total


def project_to_simplex(values: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex."""

    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"values must have shape [m], got {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError("values must be finite")
    ordered = np.sort(vector)[::-1]
    cssv = np.cumsum(ordered) - 1.0
    indices = np.arange(1, vector.shape[0] + 1, dtype=np.float64)
    condition = ordered - cssv / indices > 0.0
    if not np.any(condition):
        return np.full_like(vector, 1.0 / float(vector.shape[0]))
    rho = int(np.flatnonzero(condition)[-1])
    theta = float(cssv[rho] / float(rho + 1))
    return np.maximum(vector - theta, 0.0)


def exponentiated_gradient_step(
    weights: np.ndarray,
    centered_dual: np.ndarray,
    *,
    step_size: float,
    min_weight: float = 1e-300,
) -> np.ndarray:
    current = _renormalize_simplex(weights, min_weight=float(min_weight))
    dual = np.asarray(centered_dual, dtype=np.float64)
    if dual.shape != current.shape:
        raise ValueError("centered_dual must match weights shape")
    if not np.all(np.isfinite(dual)):
        raise ValueError("centered_dual must be finite")
    log_update = np.log(np.maximum(current, float(min_weight))) - float(step_size) * dual
    log_update = log_update - float(np.max(log_update))
    return _renormalize_simplex(np.exp(log_update), min_weight=float(min_weight))


def _weight_consensus_residual(weights: np.ndarray) -> float:
    values = np.asarray(weights, dtype=np.float64)
    mean = values.mean(axis=0, keepdims=True)
    return float(np.mean(np.sum(np.square(values - mean), axis=1)))


def _weight_update_residual(new_weights: np.ndarray, old_weights: np.ndarray) -> float:
    new = np.asarray(new_weights, dtype=np.float64)
    old = np.asarray(old_weights, dtype=np.float64)
    return float(np.mean(np.sum(np.square(new - old), axis=1)))


def communication_metrics(
    mixing_matrix: np.ndarray,
    *,
    gossip_steps: int,
    rounds: int,
    payload_dim: int,
    bytes_per_scalar: int = 8,
) -> dict[str, int]:
    mixing = np.asarray(mixing_matrix, dtype=np.float64)
    if mixing.ndim != 2 or mixing.shape[0] != mixing.shape[1]:
        raise ValueError("mixing_matrix must be square")
    off_diagonal = (mixing > 0.0) & ~np.eye(mixing.shape[0], dtype=bool)
    num_directed_messages = int(np.count_nonzero(off_diagonal))
    num_undirected_edges = num_directed_messages // 2
    scalars = int(num_directed_messages * int(gossip_steps) * int(rounds) * int(payload_dim))
    return {
        "num_undirected_edges": num_undirected_edges,
        "num_directed_messages": num_directed_messages,
        "gossip_steps": int(gossip_steps),
        "rounds": int(rounds),
        "payload_dim": int(payload_dim),
        "communication_scalars": scalars,
        "communication_bytes": int(scalars * int(bytes_per_scalar)),
    }


def _validate_undirected_adjacency(adjacency_matrix: np.ndarray, *, num_nodes: int) -> np.ndarray:
    adjacency = np.asarray(adjacency_matrix, dtype=np.float64)
    if adjacency.shape != (int(num_nodes), int(num_nodes)):
        raise ValueError(f"adjacency_matrix must have shape [{num_nodes}, {num_nodes}]")
    if not np.all(np.isfinite(adjacency)):
        raise ValueError("adjacency_matrix must be finite")
    if np.any(adjacency < 0.0):
        raise ValueError("adjacency_matrix must be nonnegative")
    if not np.allclose(adjacency, adjacency.T, atol=1e-12):
        raise ValueError("Dvurechenskii APDSGD requires an undirected adjacency matrix")
    graph = (adjacency > 0.0).astype(np.float64)
    np.fill_diagonal(graph, 0.0)
    if int(num_nodes) <= 1:
        return graph
    seen = {0}
    stack = [0]
    while stack:
        node = stack.pop()
        for neighbor in np.flatnonzero(graph[node] > 0.0):
            item = int(neighbor)
            if item not in seen:
                seen.add(item)
                stack.append(item)
    if len(seen) != int(num_nodes):
        raise ValueError("Dvurechenskii APDSGD requires a connected graph")
    return graph


def _graph_laplacian(adjacency: np.ndarray) -> np.ndarray:
    graph = np.asarray(adjacency, dtype=np.float64)
    degrees = np.sum(graph, axis=1)
    return np.diag(degrees) - graph


def _prepare_laplacian_operator(laplacian: np.ndarray) -> np.ndarray | sparse.csr_matrix:
    matrix = np.asarray(laplacian, dtype=np.float64)
    if int(matrix.shape[0]) >= SPARSE_BACKEND_MIN_NODES:
        return sparse.csr_matrix(matrix)
    return matrix


def _directed_messages_from_adjacency(adjacency: np.ndarray) -> int:
    graph = np.asarray(adjacency, dtype=np.float64)
    return int(np.count_nonzero((graph > 0.0) & ~np.eye(graph.shape[0], dtype=bool)))


def _stable_softmax_rows(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    shifted = values - np.max(values, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    totals = np.sum(exp_values, axis=1, keepdims=True)
    return exp_values / totals


class DvurechenskiiAPDSGDFixedSupportRunner:
    """Algorithm 2 style fixed-support decentralized regularized WB runner.

    This is a clean-room implementation of the entropic stochastic primal-dual
    fixed-support formulation from Dvurechenskii et al. (NeurIPS 2018). It keeps
    the barycenter support fixed and updates only node-local barycenter weights.
    """

    def __init__(
        self,
        *,
        measures: list[DiscreteMeasure],
        fixed_support: np.ndarray,
        adjacency_matrix: np.ndarray,
        rounds: int,
        gamma: float = 0.1,
        batch_size: int = 100,
        node_batch_size: int = 32,
        seed: int = 0,
    ) -> None:
        if not measures:
            raise ValueError("measures must be non-empty")
        if not all(isinstance(measure, DiscreteMeasure) for measure in measures):
            raise TypeError("Dvurechenskii APDSGD currently supports only DiscreteMeasure inputs")
        support = _validate_fixed_support(fixed_support)
        if any(measure.dimension != support.shape[1] for measure in measures):
            raise ValueError("all measures must match fixed support dimension")
        if int(rounds) < 0:
            raise ValueError("rounds must be nonnegative")
        if float(gamma) <= 0.0:
            raise ValueError("gamma must be positive")
        if int(batch_size) <= 0:
            raise ValueError("batch_size must be positive")
        if int(node_batch_size) <= 0:
            raise ValueError("node_batch_size must be positive")

        graph = _validate_undirected_adjacency(adjacency_matrix, num_nodes=len(measures))
        laplacian = _graph_laplacian(graph)
        lambda_max = float(np.linalg.eigvalsh(laplacian).max()) if laplacian.shape[0] > 0 else 0.0

        self.measures = list(measures)
        self.fixed_support = support
        self._initial_fixed_support = np.array(support, dtype=np.float64, copy=True)
        self.adjacency = graph
        self.laplacian = laplacian
        self._laplacian_operator = _prepare_laplacian_operator(laplacian)
        self.rounds = int(rounds)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.node_batch_size = int(node_batch_size)
        self.rng = np.random.default_rng(int(seed))
        self.lambda_max_laplacian = lambda_max
        self.smoothness = max(lambda_max, 1.0) / self.gamma
        self.C = 0.0
        self.eta_bar = np.zeros((len(measures), support.shape[0]), dtype=np.float64)
        self.zeta_bar = np.zeros_like(self.eta_bar)
        self.lambda_bar = np.zeros_like(self.eta_bar)
        self.state = FixedSupportState(
            weights=np.zeros((len(measures), support.shape[0]), dtype=np.float64),
            round_idx=0,
        )
        support_shapes = {tuple(measure.support.shape) for measure in measures}
        weight_shapes = {tuple(measure.weights.shape) for measure in measures}
        if len(support_shapes) == 1 and len(weight_shapes) == 1:
            self._dense_measure_supports = np.stack([measure.support for measure in measures], axis=0)
            cdf = np.cumsum(np.stack([measure.weights for measure in measures], axis=0), axis=1)
            cdf[:, -1] = 1.0
            self._dense_measure_cdf = cdf
        else:
            self._dense_measure_supports = None
            self._dense_measure_cdf = None
        self._num_directed_messages = _directed_messages_from_adjacency(graph)
        self._cost_entries_per_round = int(len(measures) * self.batch_size * support.shape[0])

    def _next_acceleration(self) -> tuple[float, float]:
        smoothness = float(self.smoothness)
        alpha = (1.0 + np.sqrt(1.0 + 8.0 * smoothness * self.C)) / (4.0 * smoothness)
        next_C = self.C + float(alpha)
        tau = float(alpha) / float(next_C)
        self.C = float(next_C)
        return float(alpha), tau

    def _sample_indices(self, measure: DiscreteMeasure) -> np.ndarray:
        return self.rng.choice(measure.size, size=self.batch_size, replace=True, p=measure.weights)

    def _softmax_oracle(self, lambda_row: np.ndarray, measure: DiscreteMeasure) -> tuple[np.ndarray, np.ndarray]:
        indices = self._sample_indices(measure)
        samples = measure.support[indices]
        diff = self.fixed_support[None, :, :] - samples[:, None, :]
        costs = np.sum(np.square(diff), axis=2)
        logits = (np.asarray(lambda_row, dtype=np.float64)[None, :] - costs) / self.gamma
        probabilities = _stable_softmax_rows(logits)
        return probabilities.mean(axis=0), indices

    def _softmax_oracle_all(self) -> tuple[np.ndarray, int]:
        if self._dense_measure_supports is None or self._dense_measure_cdf is None:
            primal_rows: list[np.ndarray] = []
            sampled_counts: list[int] = []
            for node_idx, measure in enumerate(self.measures):
                row, indices = self._softmax_oracle(self.lambda_bar[node_idx], measure)
                primal_rows.append(row)
                sampled_counts.append(int(indices.shape[0]))
            return np.stack(primal_rows, axis=0), int(sum(sampled_counts))

        rows: list[np.ndarray] = []
        sample_count = 0
        for start in range(0, len(self.measures), self.node_batch_size):
            stop = min(start + self.node_batch_size, len(self.measures))
            random_values = self.rng.random((stop - start, self.batch_size))
            cdf = self._dense_measure_cdf[start:stop]
            indices = np.sum(random_values[:, :, None] > cdf[:, None, :], axis=2)
            node_indices = np.arange(start, stop)[:, None]
            samples = self._dense_measure_supports[node_indices, indices]
            diff = self.fixed_support[None, None, :, :] - samples[:, :, None, :]
            costs = np.sum(np.square(diff), axis=3)
            logits = (self.lambda_bar[start:stop, None, :] - costs) / self.gamma
            shifted = logits - np.max(logits, axis=2, keepdims=True)
            exp_values = np.exp(shifted)
            probabilities = exp_values / np.sum(exp_values, axis=2, keepdims=True)
            rows.append(probabilities.mean(axis=1))
            sample_count += int(indices.size)
        return np.concatenate(rows, axis=0), sample_count

    def step(self) -> FixedSupportRoundResult:
        round_start = time.perf_counter()
        round_idx = int(self.state.round_idx)
        previous_weights = np.array(self.state.weights, dtype=np.float64, copy=True)
        alpha, tau = self._next_acceleration()
        previous_eta = np.array(self.eta_bar, dtype=np.float64, copy=True)

        local_start = time.perf_counter()
        self.lambda_bar = tau * self.zeta_bar + (1.0 - tau) * self.eta_bar
        stochastic_gradients, sample_count = self._softmax_oracle_all()
        local_seconds = time.perf_counter() - local_start

        exchange_start = time.perf_counter()
        laplacian_gradient = np.asarray(self._laplacian_operator @ stochastic_gradients, dtype=np.float64)
        self.zeta_bar = self.zeta_bar - float(alpha) * laplacian_gradient
        self.eta_bar = tau * self.zeta_bar + (1.0 - tau) * previous_eta
        next_weights = tau * stochastic_gradients + (1.0 - tau) * previous_weights
        next_weights = np.stack([_renormalize_simplex(row) for row in next_weights], axis=0)
        exchange_seconds = time.perf_counter() - exchange_start
        support_fixed_error = float(np.max(np.abs(self.fixed_support - self._initial_fixed_support)))
        payload_dim = int(next_weights.shape[1])
        communication_scalars = int(self._num_directed_messages * payload_dim)

        metrics = {
            "alpha": float(alpha),
            "tau": float(tau),
            "C": float(self.C),
            "gamma": float(self.gamma),
            "batch_size": float(self.batch_size),
            "node_batch_size": float(self.node_batch_size),
            "lambda_max_laplacian": float(self.lambda_max_laplacian),
            "smoothness": float(self.smoothness),
            "weight_consensus_residual": _weight_consensus_residual(next_weights),
            "successive_weight_update_residual": _weight_update_residual(next_weights, previous_weights),
            "simplex_sum_error": float(np.max(np.abs(next_weights.sum(axis=1) - 1.0))),
            "min_weight": float(np.min(next_weights)),
            "support_fixed_error": support_fixed_error,
            "sample_count": float(sample_count),
            "softmax_cost_entries": float(sample_count * self.fixed_support.shape[0]),
            "num_directed_messages": float(self._num_directed_messages),
            "num_undirected_edges": float(self._num_directed_messages // 2),
            "communication_scalars": float(communication_scalars),
            "communication_bytes": float(communication_scalars * 8),
            "local_update_seconds": float(local_seconds),
            "neighbor_exchange_seconds": float(exchange_seconds),
            "round_seconds": float(time.perf_counter() - round_start),
        }
        self.state = FixedSupportState(weights=next_weights, round_idx=round_idx + 1)
        return FixedSupportRoundResult(
            round_idx=round_idx,
            previous_weights=previous_weights,
            local_weights=stochastic_gradients,
            next_weights=next_weights,
            metrics=metrics,
            gradient_sources=tuple("entropic_stochastic_dual" for _ in self.measures),
            communication_payload_shape=(payload_dim,),
        )

    def run(self) -> FixedSupportRunResult:
        history = [self.step() for _ in range(self.rounds)]
        consensus = _renormalize_simplex(self.state.weights.mean(axis=0))
        return FixedSupportRunResult(
            history=history,
            final_state=self.state,
            fixed_support=np.array(self.fixed_support, dtype=np.float64, copy=True),
            consensus_weights=consensus,
        )


class FixedSupportDecentralizedWBRunner:
    """Decentralized fixed-support WB baseline that optimizes only grid weights."""

    def __init__(
        self,
        *,
        measures: list[DiscreteMeasure],
        fixed_support: np.ndarray,
        mixing_matrix: np.ndarray,
        gossip_steps: int,
        rounds: int,
        step_size: float = 0.05,
        step_size_schedule: Callable[[int], float] | None = None,
        optimizer: str = "exponentiated_gradient",
        initial_weights: np.ndarray | None = None,
        require_emd_dual: bool = True,
        allow_debug_fallback: bool = False,
        min_weight: float = 1e-300,
        emd_num_iter_max: int = 100000,
        emd_num_threads: int = 1,
        num_workers: int = 1,
    ) -> None:
        if not measures:
            raise ValueError("measures must be non-empty")
        if not all(isinstance(measure, DiscreteMeasure) for measure in measures):
            raise TypeError("fixed-support baseline currently supports only DiscreteMeasure inputs")
        support = _validate_fixed_support(fixed_support)
        if any(measure.dimension != support.shape[1] for measure in measures):
            raise ValueError("all measures must match fixed support dimension")
        mixing = _validate_mixing_matrix(mixing_matrix, num_nodes=len(measures))
        if int(gossip_steps) < 0:
            raise ValueError("gossip_steps must be nonnegative")
        if int(rounds) < 0:
            raise ValueError("rounds must be nonnegative")
        optimizer_key = str(optimizer).lower().strip().replace("-", "_")
        if optimizer_key not in {"exponentiated_gradient", "mirror_descent", "projected_subgradient"}:
            raise ValueError("optimizer must be exponentiated_gradient, mirror_descent, or projected_subgradient")

        self.measures = list(measures)
        self.fixed_support = support
        self._initial_fixed_support = np.array(support, dtype=np.float64, copy=True)
        self.A = mixing
        self.gossip_steps = int(gossip_steps)
        self.rounds = int(rounds)
        self.step_size_schedule = step_size_schedule or _constant_step_size(float(step_size))
        self.optimizer = "exponentiated_gradient" if optimizer_key == "mirror_descent" else optimizer_key
        self.require_emd_dual = bool(require_emd_dual)
        self.allow_debug_fallback = bool(allow_debug_fallback)
        self.min_weight = float(min_weight)
        self.emd_num_iter_max = int(emd_num_iter_max)
        self.emd_num_threads = int(emd_num_threads)
        self.num_workers = validate_num_workers(num_workers)
        if self.num_workers > 1 and self.emd_num_threads != 1:
            raise ValueError("parallel agent-local OT requires emd_num_threads=1")
        self._cost_entries_per_round = int(sum(support.shape[0] * measure.size for measure in self.measures))
        self.state = FixedSupportState(
            weights=_as_node_weights(initial_weights, num_nodes=len(measures), support_size=support.shape[0]),
            round_idx=0,
        )

    def _gradient_from_plan_surrogate(self, plan: np.ndarray, cost: np.ndarray, weights: np.ndarray) -> np.ndarray:
        row_cost = np.sum(np.asarray(plan, dtype=np.float64) * np.asarray(cost, dtype=np.float64), axis=1)
        gradient = row_cost / np.maximum(np.asarray(weights, dtype=np.float64), self.min_weight)
        return gradient - float(np.mean(gradient))

    def _local_update(self, node_idx: int, weights: np.ndarray, step_size: float) -> tuple[np.ndarray, str, float]:
        result = compute_emd_plan_with_dual(
            self.fixed_support,
            weights,
            self.measures[int(node_idx)],
            require_dual=self.require_emd_dual,
            num_iter_max=self.emd_num_iter_max,
            num_threads=self.emd_num_threads,
        )
        if result.source_dual is None:
            if not self.allow_debug_fallback:
                raise RuntimeError("EMD dual potential is unavailable and debug fallback is disabled")
            centered = self._gradient_from_plan_surrogate(result.plan, result.cost_matrix, weights)
            source = "row_cost_surrogate"
        else:
            centered = result.source_dual - float(np.mean(result.source_dual))
            source = "emd_dual"
        if self.optimizer == "projected_subgradient":
            updated = project_to_simplex(np.asarray(weights, dtype=np.float64) - float(step_size) * centered)
        else:
            updated = exponentiated_gradient_step(
                weights,
                centered,
                step_size=float(step_size),
                min_weight=self.min_weight,
            )
        return updated, source, float(result.objective)

    def step(self) -> FixedSupportRoundResult:
        round_start = time.perf_counter()
        round_idx = int(self.state.round_idx)
        step_size = float(self.step_size_schedule(round_idx))
        previous = np.array(self.state.weights, dtype=np.float64, copy=True)
        local_start = time.perf_counter()
        local_results = ordered_agent_map(
            lambda item: self._local_update(item[0], item[1], step_size),
            enumerate(previous),
            num_workers=self.num_workers,
        )
        local_rows = [result[0] for result in local_results]
        gradient_sources = [result[1] for result in local_results]
        local_objectives = [result[2] for result in local_results]
        local_weights = np.stack(local_rows, axis=0)
        local_seconds = time.perf_counter() - local_start

        gossip_start = time.perf_counter()
        gossiped = gossip_message_passing(local_weights[:, :, None], self.A, self.gossip_steps)[:, :, 0]
        next_weights = np.stack([_renormalize_simplex(row, min_weight=self.min_weight) for row in gossiped], axis=0)
        gossip_seconds = time.perf_counter() - gossip_start
        support_fixed_error = float(np.max(np.abs(self.fixed_support - self._initial_fixed_support)))
        consensus_weights = _renormalize_simplex(next_weights.mean(axis=0), min_weight=self.min_weight)
        objective_start = time.perf_counter()
        objective_values = ordered_agent_map(
            lambda measure: compute_emd_plan_with_dual(
                self.fixed_support,
                consensus_weights,
                measure,
                require_dual=False,
                num_iter_max=self.emd_num_iter_max,
                num_threads=self.emd_num_threads,
            ).objective,
            self.measures,
            num_workers=self.num_workers,
        )
        consensus_objective = float(np.mean(objective_values))
        objective_seconds = time.perf_counter() - objective_start
        metrics = {
            "step_size": step_size,
            "weight_consensus_residual": _weight_consensus_residual(next_weights),
            "successive_weight_update_residual": _weight_update_residual(next_weights, previous),
            "local_weight_step_residual": _weight_update_residual(local_weights, previous),
            "estimated_local_objective": float(np.mean(local_objectives)) if local_objectives else 0.0,
            "estimated_consensus_barycenter_objective": float(consensus_objective),
            "simplex_sum_error": float(np.max(np.abs(next_weights.sum(axis=1) - 1.0))),
            "min_weight": float(np.min(next_weights)),
            "support_fixed_error": support_fixed_error,
            "emd_call_count": float(len(self.measures)),
            "ot_cost_matrix_entries": float(self._cost_entries_per_round),
            "local_update_seconds": float(local_seconds),
            "gossip_seconds": float(gossip_seconds),
            "objective_seconds": float(objective_seconds),
            "round_seconds": float(time.perf_counter() - round_start),
        }
        self.state = FixedSupportState(weights=next_weights, round_idx=round_idx + 1)
        return FixedSupportRoundResult(
            round_idx=round_idx,
            previous_weights=previous,
            local_weights=local_weights,
            next_weights=next_weights,
            metrics=metrics,
            gradient_sources=tuple(gradient_sources),
            communication_payload_shape=(int(next_weights.shape[1]),),
        )

    def run(self, *, retain_history: bool = True) -> FixedSupportRunResult:
        if retain_history:
            history = [self.step() for _ in range(self.rounds)]
        else:
            for _ in range(self.rounds):
                self.step()
            history = []
        consensus = _renormalize_simplex(self.state.weights.mean(axis=0), min_weight=self.min_weight)
        return FixedSupportRunResult(
            history=history,
            final_state=self.state,
            fixed_support=np.array(self.fixed_support, dtype=np.float64, copy=True),
            consensus_weights=consensus,
        )
