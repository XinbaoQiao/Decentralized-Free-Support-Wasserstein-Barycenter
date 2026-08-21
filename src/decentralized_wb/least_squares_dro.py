"""Clean-room IEEE 8910389 least-squares DRO numerical core.

This module reconstructs the public paper-setting protocol.  It deliberately
keeps terminal decentralized states so nodewise validation losses can be
reported without replacing them by a post-hoc oracle average.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


PAPER_AUGMENTING_EDGES: tuple[tuple[int, int], ...] = (
    (0, 3),
    (1, 4),
    (2, 6),
    (5, 9),
)


@dataclass(frozen=True)
class LeastSquaresDROConfig:
    agent_count: int = 10
    samples_per_agent: int = 30
    validation_samples: int = 10_000
    feature_dim: int = 4
    true_beta: tuple[float, ...] = (1.0, 4.0, 3.0, 2.0)
    true_intercept: float = 0.0
    noise_low: float = -1.0
    noise_high: float = 1.0
    epsilon: float = 0.05
    cooperative_alpha_x: float = 0.01
    alpha_lambda: float = 0.08
    cooperative_max_iterations: int = 20_000
    wdro_alpha_x: float = 0.02
    wdro_max_iterations: int = 20_000
    min_iterations: int = 20
    objective_increment_tolerance: float = 1.0e-4
    lambda_margin: float = 1.0
    gradient_clip_norm: float = 150.0
    init_x_low: float = 0.0
    init_x_high: float = 5.0
    init_lambda_low: float = 30.0
    init_lambda_high: float = 80.0

    def __post_init__(self) -> None:
        if self.agent_count < 1 or self.samples_per_agent < 1 or self.validation_samples < 1:
            raise ValueError("agent and sample counts must be positive")
        if self.feature_dim < 1 or len(self.true_beta) != self.feature_dim:
            raise ValueError("true_beta must match feature_dim")
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        if self.min_iterations < 0:
            raise ValueError("min_iterations must be nonnegative")


@dataclass(frozen=True)
class RegressionData:
    agent_features: np.ndarray
    agent_targets: np.ndarray
    validation_features: np.ndarray
    validation_targets: np.ndarray

    @property
    def agent_samples(self) -> tuple[np.ndarray, ...]:
        return tuple(
            np.column_stack((self.agent_features[index], self.agent_targets[index]))
            for index in range(self.agent_features.shape[0])
        )


@dataclass(frozen=True)
class CentralizedWDROResult:
    decision: np.ndarray
    lambda_value: float
    validation_loss: float
    objective_value: float
    iterations: int
    status: str


@dataclass(frozen=True)
class CooperativeDROResult:
    x_values: np.ndarray
    lambda_values: np.ndarray
    mean_decision: np.ndarray
    mean_lambda: float
    mean_state_loss: float
    node_losses: np.ndarray
    node_loss_dispersion_rms: float
    node_loss_max_minus_min: float
    consensus_error: float
    objective_value: float
    iterations: int
    status: str
    mixing_matrix: np.ndarray


def generate_seed_data(config: LeastSquaresDROConfig, seed: int) -> RegressionData:
    """Generate the paper-setting normal covariates and U[-1, 1] noise."""

    rng = np.random.default_rng(int(seed))
    beta = np.asarray(config.true_beta, dtype=float)
    features = np.empty(
        (config.agent_count, config.samples_per_agent, config.feature_dim),
        dtype=float,
    )
    targets = np.empty((config.agent_count, config.samples_per_agent), dtype=float)
    for index in range(config.agent_count):
        features[index], targets[index] = _sample_regression(
            rng, config.samples_per_agent, beta, config
        )
    val_features, val_targets = _sample_regression(
        rng, config.validation_samples, beta, config
    )
    return RegressionData(features, targets, val_features, val_targets)


def ieee_augmented_ring_mixing(
    agent_count: int,
    additional_edges: tuple[tuple[int, int], ...] = PAPER_AUGMENTING_EDGES,
) -> np.ndarray:
    """Return the paper graph's self-loop, row-normalized mixing matrix.

    This intentionally differs from the core Runner's doubly-stochastic mixing
    contract and is kept local to the IEEE baseline adapter.
    """

    count = int(agent_count)
    if count < 1:
        raise ValueError("agent_count must be positive")
    adjacency = np.eye(count, dtype=float)
    if count > 1:
        for index in range(count):
            neighbor = (index + 1) % count
            adjacency[index, neighbor] = 1.0
            adjacency[neighbor, index] = 1.0
    for left, right in additional_edges:
        if 0 <= left < count and 0 <= right < count and left != right:
            adjacency[left, right] = 1.0
            adjacency[right, left] = 1.0
    return adjacency / adjacency.sum(axis=1, keepdims=True)


def validation_loss(
    decision: np.ndarray,
    features: np.ndarray,
    targets: np.ndarray,
) -> float:
    x = np.asarray(decision, dtype=float)
    design = np.column_stack((np.asarray(features, dtype=float), np.ones(len(features))))
    residual = design @ x - np.asarray(targets, dtype=float)
    return float(np.mean(residual * residual))


def shared_wdro_initial_state(
    config: LeastSquaresDROConfig, seed: int
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(_solver_seed(seed, 0))
    decision = rng.uniform(config.init_x_low, config.init_x_high, config.feature_dim + 1)
    lambda_value = float(rng.uniform(config.init_lambda_low, config.init_lambda_high))
    return decision, _project_lambda(decision, lambda_value, config)


def solve_cooperative_dro(
    data: RegressionData,
    config: LeastSquaresDROConfig,
    seed: int,
    *,
    mixing_matrix: np.ndarray | None = None,
) -> CooperativeDROResult:
    count = config.agent_count
    mixing = (
        ieee_augmented_ring_mixing(count)
        if mixing_matrix is None
        else np.asarray(mixing_matrix, dtype=float)
    )
    if mixing.shape != (count, count) or not np.allclose(mixing.sum(axis=1), 1.0):
        raise ValueError("mixing_matrix must be row-stochastic and match agent_count")
    initial_x, initial_lambda = shared_wdro_initial_state(config, seed)
    x_values = np.repeat(initial_x[None, :], count, axis=0)
    lambda_values = np.full(count, initial_lambda, dtype=float)
    previous_objective: float | None = None
    objective = float("inf")
    status = "wdro_max_iterations"
    completed = 0
    for iteration in range(config.cooperative_max_iterations + 1):
        mean_x = x_values.mean(axis=0)
        mean_lambda = float(lambda_values.mean())
        pooled_features = data.agent_features.reshape(-1, config.feature_dim)
        pooled_targets = data.agent_targets.reshape(-1)
        objective, _, _ = _robust_value_and_gradient(
            mean_x, mean_lambda, pooled_features, pooled_targets, config
        )
        completed = iteration
        if (
            iteration >= config.min_iterations
            and previous_objective is not None
            and abs(objective - previous_objective)
            <= config.objective_increment_tolerance
        ):
            status = "ok"
            break
        if iteration == config.cooperative_max_iterations:
            break
        previous_objective = objective
        grad_x = np.empty_like(x_values)
        grad_lambda = np.empty_like(lambda_values)
        for agent in range(count):
            _, gx, gl = _robust_value_and_gradient(
                x_values[agent],
                lambda_values[agent],
                data.agent_features[agent],
                data.agent_targets[agent],
                config,
            )
            grad_x[agent], grad_lambda[agent] = _clip_gradient(
                gx, gl, config.gradient_clip_norm
            )
        x_values -= config.cooperative_alpha_x * grad_x
        lambda_values -= config.alpha_lambda * grad_lambda
        for agent in range(count):
            lambda_values[agent] = _project_lambda(
                x_values[agent], lambda_values[agent], config
            )
        x_values = mixing @ x_values
        lambda_values = mixing @ lambda_values
        for agent in range(count):
            lambda_values[agent] = _project_lambda(
                x_values[agent], lambda_values[agent], config
            )
    mean_x = x_values.mean(axis=0)
    mean_lambda = float(lambda_values.mean())
    node_losses = np.asarray(
        [
            validation_loss(x, data.validation_features, data.validation_targets)
            for x in x_values
        ]
    )
    loss_mean = float(node_losses.mean())
    dispersion = float(np.sqrt(np.mean((node_losses - loss_mean) ** 2)))
    consensus = float(
        np.sqrt(np.mean((x_values - mean_x) ** 2))
        + np.sqrt(np.mean((lambda_values - mean_lambda) ** 2))
    )
    return CooperativeDROResult(
        x_values=x_values.copy(),
        lambda_values=lambda_values.copy(),
        mean_decision=mean_x,
        mean_lambda=mean_lambda,
        mean_state_loss=validation_loss(
            mean_x, data.validation_features, data.validation_targets
        ),
        node_losses=node_losses,
        node_loss_dispersion_rms=dispersion,
        node_loss_max_minus_min=float(np.ptp(node_losses)),
        consensus_error=consensus,
        objective_value=float(objective),
        iterations=completed,
        status=status if np.isfinite(objective) else "nonfinite_objective",
        mixing_matrix=mixing.copy(),
    )


def solve_centralized_wdro(
    support: np.ndarray,
    data: RegressionData,
    config: LeastSquaresDROConfig,
    seed: int,
    *,
    initial_state: tuple[np.ndarray, float] | None = None,
) -> CentralizedWDROResult:
    """Solve downstream WDRO for either a mean support or one node support."""

    xi = np.asarray(support, dtype=float)
    if xi.ndim != 2 or xi.shape[1] != config.feature_dim + 1:
        raise ValueError("support must have feature_dim + 1 columns")
    x, lambda_value = (
        shared_wdro_initial_state(config, seed)
        if initial_state is None
        else (np.asarray(initial_state[0], dtype=float).copy(), float(initial_state[1]))
    )
    features, targets = xi[:, :-1], xi[:, -1]
    previous_objective: float | None = None
    objective = float("inf")
    status = "wdro_max_iterations"
    completed = 0
    for iteration in range(config.wdro_max_iterations + 1):
        objective, gx, gl = _robust_value_and_gradient(
            x, lambda_value, features, targets, config
        )
        completed = iteration
        if (
            iteration >= config.min_iterations
            and previous_objective is not None
            and abs(objective - previous_objective)
            <= config.objective_increment_tolerance
        ):
            status = "ok"
            break
        if iteration == config.wdro_max_iterations:
            break
        previous_objective = objective
        gx, gl = _clip_gradient(gx, gl, config.gradient_clip_norm)
        x -= config.wdro_alpha_x * gx
        lambda_value = _project_lambda(
            x, lambda_value - config.alpha_lambda * gl, config
        )
    return CentralizedWDROResult(
        decision=x,
        lambda_value=float(lambda_value),
        validation_loss=validation_loss(
            x, data.validation_features, data.validation_targets
        ),
        objective_value=float(objective),
        iterations=completed,
        status=status if np.isfinite(objective) else "nonfinite_objective",
    )


def _sample_regression(
    rng: np.random.Generator,
    count: int,
    beta: np.ndarray,
    config: LeastSquaresDROConfig,
) -> tuple[np.ndarray, np.ndarray]:
    features = rng.normal(0.0, 1.0, (count, config.feature_dim))
    noise = rng.uniform(config.noise_low, config.noise_high, count)
    targets = features @ beta + config.true_intercept + noise
    return features, targets


def _robust_value_and_gradient(
    decision: np.ndarray,
    lambda_value: float,
    features: np.ndarray,
    targets: np.ndarray,
    config: LeastSquaresDROConfig,
) -> tuple[float, np.ndarray, float]:
    x = np.asarray(decision, dtype=float)
    beta = x[:-1]
    spectral_radius = float(beta @ beta + 1.0)
    lam = max(float(lambda_value), spectral_radius + config.lambda_margin)
    design = np.column_stack((features, np.ones(len(features))))
    residual = design @ x - targets
    squared = residual * residual
    denominator = lam - spectral_radius
    value = lam * config.epsilon**2 + float(
        np.mean(lam * squared / denominator)
    )
    gradient = np.empty_like(x)
    gradient[:-1] = np.mean(
        lam
        * (
            2.0 * residual[:, None] * features / denominator
            + squared[:, None] * 2.0 * beta / denominator**2
        ),
        axis=0,
    )
    gradient[-1] = float(np.mean(lam * 2.0 * residual / denominator))
    grad_lambda = config.epsilon**2 - float(
        np.mean(squared * spectral_radius / denominator**2)
    )
    return value, gradient, grad_lambda


def _project_lambda(
    decision: np.ndarray, lambda_value: float, config: LeastSquaresDROConfig
) -> float:
    floor = float(decision[:-1] @ decision[:-1] + 1.0 + config.lambda_margin)
    return float(max(lambda_value, floor))


def _clip_gradient(
    grad_x: np.ndarray, grad_lambda: float, maximum: float
) -> tuple[np.ndarray, float]:
    norm = float(np.sqrt(grad_x @ grad_x + grad_lambda**2))
    if maximum <= 0.0 or norm <= maximum:
        return grad_x, float(grad_lambda)
    scale = maximum / norm
    return grad_x * scale, float(grad_lambda * scale)


def _solver_seed(seed: int, active_agent_count: int) -> int:
    return int(seed * 1009 + active_agent_count * 9176 + 17)


def json_ready(value: Any) -> Any:
    """Recursively convert protocol dataclasses/arrays to JSON-compatible values."""

    if hasattr(value, "__dataclass_fields__"):
        return {
            name: json_ready(getattr(value, name))
            for name in value.__dataclass_fields__
        }
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (tuple, list)):
        return [json_ready(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    return value
