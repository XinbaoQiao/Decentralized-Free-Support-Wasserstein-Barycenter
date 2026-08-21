"""Clean-room orchestration for nodewise free-support WBDRO evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.gossip import gossip_message_passing
from decentralized_wb.interpolate import interpolate_support

from .least_squares_dro import (
    PAPER_AUGMENTING_EDGES,
    CentralizedWDROResult,
    CooperativeDROResult,
    LeastSquaresDROConfig,
    RegressionData,
    generate_seed_data,
    ieee_augmented_ring_mixing,
    json_ready,
    shared_wdro_initial_state,
    solve_centralized_wdro,
    solve_cooperative_dro,
)


@dataclass(frozen=True)
class NodewiseProtocolConfig:
    dro: LeastSquaresDROConfig = field(default_factory=LeastSquaresDROConfig)
    support_size: int = 30
    barycenter_eta: float = 0.9
    gossip_steps: int = 3
    barycenter_max_iterations: int = 120
    barycenter_objective_relative_tolerance: float = 1.0e-5
    support_consensus_diagnostic_tolerance: float = 1.0e-5
    additional_edges: tuple[tuple[int, int], ...] = PAPER_AUGMENTING_EDGES

    def __post_init__(self) -> None:
        if self.support_size < 1 or self.gossip_steps < 0:
            raise ValueError("support_size must be positive and gossip_steps nonnegative")
        if not 0.0 <= self.barycenter_eta <= 1.0:
            raise ValueError("barycenter_eta must lie in [0, 1]")
        if self.barycenter_max_iterations < 1:
            raise ValueError("barycenter_max_iterations must be positive")
        if self.barycenter_objective_relative_tolerance <= 0.0:
            raise ValueError("barycenter objective tolerance must be positive")
        if self.support_consensus_diagnostic_tolerance <= 0.0:
            raise ValueError("support consensus diagnostic tolerance must be positive")


@dataclass(frozen=True)
class ITGBarycenterResult:
    local_supports: np.ndarray
    mean_support: np.ndarray
    support_consensus_rmse: float
    support_consensus_diagnostic_tolerance: float
    support_consensus_diagnostic_tolerance_met: bool
    objective_history: tuple[float, ...]
    iterations: int
    communication_rounds: int
    status: str


@dataclass(frozen=True)
class NodewiseProtocolResult:
    seed: int
    cooperative: CooperativeDROResult
    barycenter: ITGBarycenterResult
    mean_support_wdro: CentralizedWDROResult
    node_support_wdro: tuple[CentralizedWDROResult, ...]
    node_losses: np.ndarray
    node_loss_dispersion_rms: float
    node_loss_max_minus_min: float

    def to_dict(self) -> dict[str, object]:
        return json_ready(self)


def run_decentralized_itg(
    data: RegressionData,
    config: NodewiseProtocolConfig,
    seed: int,
    *,
    mixing_matrix: np.ndarray | None = None,
) -> ITGBarycenterResult:
    """Run exact-EMD ITG in pooled standardized coordinates.

    Seeded pooled initialization and the standardized-coordinate execution are
    the compatibility-critical paper-setting choices.  Terminal supports are
    returned in the original regression-sample coordinates.
    """

    samples = data.agent_samples
    pooled = np.vstack(samples)
    mean = pooled.mean(axis=0)
    scale = pooled.std(axis=0)
    scale = np.where(scale > 1.0e-12, scale, 1.0)
    standardized = tuple((sample - mean) / scale for sample in samples)
    rng = np.random.default_rng(int(seed) + 97_531)
    replace = config.support_size > pooled.shape[0]
    indices = rng.choice(pooled.shape[0], config.support_size, replace=replace)
    initial = ((pooled[indices] - mean) / scale).copy()
    local_supports = np.repeat(initial[None, :, :], len(samples), axis=0)
    support_mass = np.full(config.support_size, 1.0 / config.support_size)
    measures = tuple(
        DiscreteMeasure(sample, np.full(len(sample), 1.0 / len(sample)))
        for sample in standardized
    )
    mixing = (
        ieee_augmented_ring_mixing(len(samples), config.additional_edges)
        if mixing_matrix is None
        else np.asarray(mixing_matrix, dtype=float)
    )
    objective_history: list[float] = []
    status = "objective_max_iterations"
    for _ in range(config.barycenter_max_iterations):
        interpolated = np.empty_like(local_supports)
        local_costs = []
        for agent, measure in enumerate(measures):
            result = interpolate_support(
                local_supports[agent],
                measure,
                support_mass,
                config.barycenter_eta,
                solver="emd",
            )
            if result.ot_plan is None:
                raise RuntimeError("discrete exact-EMD interpolation must return an OT plan")
            interpolated[agent] = result.interpolated_support
            difference = (
                local_supports[agent][:, None, :] - measure.support[None, :, :]
            )
            cost = np.sum(difference * difference, axis=2)
            local_costs.append(float(np.sum(result.ot_plan * cost)))
        gossiped = gossip_message_passing(
            interpolated, mixing, config.gossip_steps
        )
        if not isinstance(gossiped, np.ndarray):
            raise TypeError("gossip without history must return an array")
        local_supports = gossiped
        objective_history.append(float(np.mean(local_costs)))
        if (
            len(objective_history) >= 2
            and _relative_delta(objective_history[-2], objective_history[-1])
            <= config.barycenter_objective_relative_tolerance
        ):
            status = "objective_converged"
            break
    original_supports = local_supports * scale[None, None, :] + mean[None, None, :]
    mean_support = original_supports.mean(axis=0)
    consensus = float(
        np.sqrt(np.mean((original_supports - mean_support[None, :, :]) ** 2))
    )
    iterations = len(objective_history)
    return ITGBarycenterResult(
        local_supports=original_supports,
        mean_support=mean_support,
        support_consensus_rmse=consensus,
        support_consensus_diagnostic_tolerance=(
            config.support_consensus_diagnostic_tolerance
        ),
        support_consensus_diagnostic_tolerance_met=bool(
            consensus <= config.support_consensus_diagnostic_tolerance
        ),
        objective_history=tuple(objective_history),
        iterations=iterations,
        communication_rounds=iterations * config.gossip_steps,
        status=status,
    )


def run_seed_nodewise_protocol(
    config: NodewiseProtocolConfig, seed: int
) -> NodewiseProtocolResult:
    """Run cooperative DRO and node-preserving decentralized WBDRO for one seed."""

    data = generate_seed_data(config.dro, seed)
    mixing = ieee_augmented_ring_mixing(
        config.dro.agent_count, config.additional_edges
    )
    cooperative = solve_cooperative_dro(
        data, config.dro, seed, mixing_matrix=mixing
    )
    barycenter = run_decentralized_itg(
        data, config, seed, mixing_matrix=mixing
    )
    shared_initial = shared_wdro_initial_state(config.dro, seed)
    mean_result = solve_centralized_wdro(
        barycenter.mean_support,
        data,
        config.dro,
        seed,
        initial_state=shared_initial,
    )
    node_results = tuple(
        solve_centralized_wdro(
            support, data, config.dro, seed, initial_state=shared_initial
        )
        for support in barycenter.local_supports
    )
    losses = np.asarray([result.validation_loss for result in node_results])
    loss_mean = float(losses.mean())
    return NodewiseProtocolResult(
        seed=int(seed),
        cooperative=cooperative,
        barycenter=barycenter,
        mean_support_wdro=mean_result,
        node_support_wdro=node_results,
        node_losses=losses,
        node_loss_dispersion_rms=float(
            np.sqrt(np.mean((losses - loss_mean) ** 2))
        ),
        node_loss_max_minus_min=float(np.ptp(losses)),
    )


def _relative_delta(previous: float, current: float) -> float:
    return float(abs(current - previous) / max(abs(previous), 1.0e-12))
