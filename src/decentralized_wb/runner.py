from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from decentralized_wb.distributions import BarycenterState, DiscreteMeasure, normalize_weights
from decentralized_wb.gossip import gossip_message_passing
from decentralized_wb.graph import build_graph_topology
from decentralized_wb.initialization import initialize_support
from decentralized_wb.interpolate import interpolate_support
from decentralized_wb.metrics import compute_round_metrics
from decentralized_wb.mixing import build_mixing_matrix


@dataclass
class RunnerState:
    supports: np.ndarray
    weights: np.ndarray
    round_idx: int = 0


@dataclass(frozen=True)
class RoundResult:
    round_idx: int
    eta: float
    previous_supports: np.ndarray
    interpolated_supports: np.ndarray
    next_supports: np.ndarray
    metrics: dict[str, float]
    communication_payload_shape: tuple[int, int]


@dataclass(frozen=True)
class RunResult:
    history: list[RoundResult]
    final_state: RunnerState


def _constant_eta(eta: float) -> Callable[[int], float]:
    def schedule(_round_idx: int) -> float:
        return float(eta)

    return schedule


class InterpolateThenGossipRunner:
    """Synchronous Interpolate-then-Gossip runner."""

    def __init__(
        self,
        *,
        measures: list[DiscreteMeasure],
        initial_support: np.ndarray,
        mixing_matrix: np.ndarray,
        gossip_steps: int,
        rounds: int,
        eta_schedule: Callable[[int], float] | None = None,
        eta: float = 0.5,
        solver: str = "emd",
        sinkhorn_reg: float = 1e-2,
    ) -> None:
        if not measures:
            raise ValueError("measures must be non-empty")
        support = np.asarray(initial_support, dtype=np.float64)
        if support.ndim != 2:
            raise ValueError("initial_support must have shape [m, d]")
        if any(measure.dimension != support.shape[1] for measure in measures):
            raise ValueError("all measures must match initial support dimension")
        mixing = np.asarray(mixing_matrix, dtype=np.float64)
        if mixing.shape != (len(measures), len(measures)):
            raise ValueError("mixing_matrix must have shape [K, K]")
        if int(gossip_steps) < 0:
            raise ValueError("gossip_steps must be nonnegative")
        if int(rounds) < 0:
            raise ValueError("rounds must be nonnegative")

        weights = np.full((support.shape[0],), 1.0 / float(support.shape[0]), dtype=np.float64)
        weights = normalize_weights(weights, support.shape[0], name="barycenter weights")
        self.measures = list(measures)
        self.A = mixing
        self.gossip_steps = int(gossip_steps)
        self.rounds = int(rounds)
        self.eta_schedule = eta_schedule or _constant_eta(float(eta))
        self.solver = str(solver)
        self.sinkhorn_reg = float(sinkhorn_reg)
        stacked = np.repeat(support[None, :, :], repeats=len(measures), axis=0)
        self.state = RunnerState(supports=stacked, weights=weights, round_idx=0)

    @classmethod
    def from_config(
        cls,
        *,
        measures: list[DiscreteMeasure],
        num_support: int,
        dimension: int,
        seed: int,
        topology: str,
        gossip_steps: int,
        rounds: int,
        eta: float = 0.5,
        grid_shape: tuple[int, int] | None = None,
        edge_prob: float | None = None,
        mixing_method: str = "metropolis",
        solver: str = "emd",
        sinkhorn_reg: float = 1e-2,
        support_init_method: str = "random",
    ) -> "InterpolateThenGossipRunner":
        initial_support = initialize_support(
            seed=int(seed),
            m=int(num_support),
            d=int(dimension),
            method=support_init_method,
        )
        adjacency = build_graph_topology(
            len(measures),
            topology,
            grid_shape=grid_shape,
            edge_prob=edge_prob,
            seed=int(seed),
        )
        mixing = build_mixing_matrix(adjacency, method=mixing_method)
        return cls(
            measures=measures,
            initial_support=initial_support,
            mixing_matrix=mixing,
            gossip_steps=int(gossip_steps),
            rounds=int(rounds),
            eta=float(eta),
            solver=solver,
            sinkhorn_reg=float(sinkhorn_reg),
        )

    def node_states(self) -> list[BarycenterState]:
        return [
            BarycenterState(support=support.copy(), weights=self.state.weights.copy(), round_idx=self.state.round_idx)
            for support in self.state.supports
        ]

    def step(self) -> RoundResult:
        round_idx = int(self.state.round_idx)
        eta = float(self.eta_schedule(round_idx))
        previous = np.array(self.state.supports, dtype=np.float64, copy=True)
        interpolated_results = [
            interpolate_support(
                previous[i],
                self.measures[i],
                self.state.weights,
                eta,
                solver=self.solver,
                sinkhorn_reg=self.sinkhorn_reg,
            )
            for i in range(len(self.measures))
        ]
        # Only these [m, d] interpolated support tensors are passed to gossip.
        interpolated = np.stack([result.interpolated_support for result in interpolated_results], axis=0)
        next_supports = gossip_message_passing(interpolated, self.A, self.gossip_steps)
        metrics = compute_round_metrics(
            previous,
            interpolated,
            next_supports,
            self.measures,
            self.state.weights,
            self.A,
            self.gossip_steps,
            solver=self.solver,
            sinkhorn_reg=self.sinkhorn_reg,
        )
        self.state = RunnerState(
            supports=np.asarray(next_supports, dtype=np.float64),
            weights=self.state.weights.copy(),
            round_idx=round_idx + 1,
        )
        return RoundResult(
            round_idx=round_idx,
            eta=eta,
            previous_supports=previous,
            interpolated_supports=interpolated,
            next_supports=np.asarray(next_supports, dtype=np.float64),
            metrics=metrics,
            communication_payload_shape=tuple(interpolated.shape[1:]),
        )

    def run(self) -> RunResult:
        history = [self.step() for _ in range(self.rounds)]
        return RunResult(history=history, final_state=self.state)
