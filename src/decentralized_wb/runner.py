from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np

from decentralized_wb.agent_parallel import ordered_agent_map, validate_num_workers
from decentralized_wb.continuous import ContinuousMeasure
from decentralized_wb.distributions import BarycenterState, DiscreteMeasure, normalize_weights
from decentralized_wb.gossip import gossip_message_passing
from decentralized_wb.graph import build_graph_topology
from decentralized_wb.initialization import initialize_support
from decentralized_wb.interpolate import interpolate_support
from decentralized_wb.metrics import compute_round_metrics
from decentralized_wb.mixing import build_mixing_matrix

MIXING_TOL = 1e-10
SUPPORTED_ALGORITHM_VARIANTS = frozenset(
    {
        "interpolate_then_gossip",
        "gossip_then_interpolate",
    }
)


GossipStepsSchedule = Callable[[int], int]


@dataclass
class RunnerState:
    supports: np.ndarray
    weights: np.ndarray
    round_idx: int = 0


@dataclass(frozen=True)
class RoundResult:
    round_idx: int
    algorithm_variant: str
    eta: float
    gossip_steps: int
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


def _constant_gossip_steps(gossip_steps: int) -> GossipStepsSchedule:
    value = int(gossip_steps)
    if value < 0:
        raise ValueError("gossip_steps must be nonnegative")

    def schedule(_round_idx: int) -> int:
        return value

    return schedule


def build_gossip_steps_schedule(
    name: str = "constant",
    *,
    fixed_steps: int = 3,
) -> GossipStepsSchedule:
    """Build a deterministic per-round gossip-depth schedule.

    ``log_squared`` is the increasing-depth schedule
    ``ceil((log(r + 2)) ** 2)`` with the runner's zero-based round index
    ``r`` and the natural logarithm.  The schedule is deliberately exposed
    here so every caller uses the same semantics and the core training loop
    records the actual depth used on each round.
    """

    normalized = str(name).strip().lower().replace("-", "_")
    if normalized in {"constant", "fixed", "fixed_s"}:
        return _constant_gossip_steps(int(fixed_steps))
    if normalized in {"log_squared", "increasing_log_squared", "theoretical_log_squared"}:
        def schedule(round_idx: int) -> int:
            index = int(round_idx)
            if index < 0:
                raise ValueError("round_idx must be nonnegative")
            return int(math.ceil(math.log(float(index) + 2.0) ** 2))

        return schedule
    raise ValueError(
        "gossip depth schedule must be constant/fixed or log_squared/increasing_log_squared"
    )


def _resolve_gossip_steps(schedule: GossipStepsSchedule, round_idx: int) -> int:
    raw_value = schedule(int(round_idx))
    value = float(raw_value)
    if not math.isfinite(value) or not value.is_integer() or value < 0.0:
        raise ValueError(f"gossip_steps_schedule returned invalid depth at round {round_idx}: {raw_value!r}")
    return int(value)


def _validate_mixing_matrix(mixing_matrix: np.ndarray, num_nodes: int, tol: float = MIXING_TOL) -> np.ndarray:
    mixing = np.asarray(mixing_matrix, dtype=np.float64)
    expected_shape = (int(num_nodes), int(num_nodes))
    if mixing.shape != expected_shape:
        raise ValueError(f"mixing_matrix must have shape [K, K], got {mixing.shape}")
    if not np.all(np.isfinite(mixing)):
        raise ValueError("mixing_matrix must contain only finite values")
    if not np.allclose(mixing.sum(axis=1), np.ones(int(num_nodes)), atol=float(tol)):
        raise ValueError("mixing_matrix must be row-stochastic")
    if not np.allclose(mixing.sum(axis=0), np.ones(int(num_nodes)), atol=float(tol)):
        raise ValueError("mixing_matrix must be column-stochastic")
    if np.any(mixing < -float(tol)):
        raise ValueError("mixing_matrix must be nonnegative")
    return np.clip(mixing, 0.0, None)


def _validate_algorithm_variant(algorithm_variant: str) -> str:
    variant = str(algorithm_variant).strip().lower().replace("-", "_")
    if variant not in SUPPORTED_ALGORITHM_VARIANTS:
        supported = ", ".join(sorted(SUPPORTED_ALGORITHM_VARIANTS))
        raise ValueError(f"algorithm_variant must be one of: {supported}")
    return variant


class InterpolateThenGossipRunner:
    """Synchronous decentralized barycenter runner."""

    def __init__(
        self,
        *,
        measures: Sequence[DiscreteMeasure | ContinuousMeasure],
        initial_support: np.ndarray,
        mixing_matrix: np.ndarray,
        gossip_steps: int,
        rounds: int,
        gossip_steps_schedule: GossipStepsSchedule | None = None,
        eta_schedule: Callable[[int], float] | None = None,
        eta: float = 0.9,
        solver: str = "emd",
        sinkhorn_reg: float = 1e-2,
        algorithm_variant: str = "interpolate_then_gossip",
        num_workers: int = 1,
        compute_gossip_equivalence: bool = True,
        allow_emd_fallback: bool = True,
    ) -> None:
        if not measures:
            raise ValueError("measures must be non-empty")
        support = np.asarray(initial_support, dtype=np.float64)
        if support.ndim != 2:
            raise ValueError("initial_support must have shape [m, d]")
        if any(measure.dimension != support.shape[1] for measure in measures):
            raise ValueError("all measures must match initial support dimension")
        mixing = _validate_mixing_matrix(mixing_matrix, num_nodes=len(measures))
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
        self.gossip_steps_schedule = gossip_steps_schedule or _constant_gossip_steps(self.gossip_steps)
        self.eta_schedule = eta_schedule or _constant_eta(float(eta))
        self.solver = str(solver)
        self.sinkhorn_reg = float(sinkhorn_reg)
        self.algorithm_variant = _validate_algorithm_variant(algorithm_variant)
        self.num_workers = validate_num_workers(num_workers)
        self.compute_gossip_equivalence = bool(compute_gossip_equivalence)
        self.allow_emd_fallback = bool(allow_emd_fallback)
        stacked = np.repeat(support[None, :, :], repeats=len(measures), axis=0)
        self.state = RunnerState(supports=stacked, weights=weights, round_idx=0)

    @classmethod
    def from_config(
        cls,
        *,
        measures: Sequence[DiscreteMeasure | ContinuousMeasure],
        num_support: int,
        dimension: int,
        seed: int,
        topology: str,
        gossip_steps: int,
        rounds: int,
        gossip_steps_schedule: GossipStepsSchedule | None = None,
        eta: float = 0.9,
        grid_shape: tuple[int, int] | None = None,
        edge_prob: float | None = None,
        mixing_method: str = "metropolis",
        solver: str = "emd",
        sinkhorn_reg: float = 1e-2,
        support_init_method: str = "random",
        algorithm_variant: str = "interpolate_then_gossip",
        num_workers: int = 1,
        compute_gossip_equivalence: bool = True,
        allow_emd_fallback: bool = True,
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
            gossip_steps_schedule=gossip_steps_schedule,
            eta=float(eta),
            solver=solver,
            sinkhorn_reg=float(sinkhorn_reg),
            algorithm_variant=algorithm_variant,
            num_workers=int(num_workers),
            compute_gossip_equivalence=bool(compute_gossip_equivalence),
            allow_emd_fallback=bool(allow_emd_fallback),
        )

    def node_states(self) -> list[BarycenterState]:
        return [
            BarycenterState(support=support.copy(), weights=self.state.weights.copy(), round_idx=self.state.round_idx)
            for support in self.state.supports
        ]

    def step(self) -> RoundResult:
        round_idx = int(self.state.round_idx)
        eta = float(self.eta_schedule(round_idx))
        gossip_steps = _resolve_gossip_steps(self.gossip_steps_schedule, round_idx)
        previous = np.array(self.state.supports, dtype=np.float64, copy=True)
        if self.algorithm_variant == "interpolate_then_gossip":
            interpolation_base = previous
            interpolated_results = ordered_agent_map(
                lambda i: interpolate_support(
                    interpolation_base[i],
                    self.measures[i],
                    self.state.weights,
                    eta,
                    solver=self.solver,
                    sinkhorn_reg=self.sinkhorn_reg,
                    allow_emd_fallback=self.allow_emd_fallback,
                ),
                range(len(self.measures)),
                num_workers=self.num_workers,
            )
            interpolated = np.stack([result.interpolated_support for result in interpolated_results], axis=0)
            gossip_input = interpolated
            next_supports = np.asarray(
                gossip_message_passing(gossip_input, self.A, gossip_steps),
                dtype=np.float64,
            )
        elif self.algorithm_variant == "gossip_then_interpolate":
            gossip_input = previous
            interpolation_base = np.asarray(
                gossip_message_passing(gossip_input, self.A, gossip_steps),
                dtype=np.float64,
            )
            interpolated_results = ordered_agent_map(
                lambda i: interpolate_support(
                    interpolation_base[i],
                    self.measures[i],
                    self.state.weights,
                    eta,
                    solver=self.solver,
                    sinkhorn_reg=self.sinkhorn_reg,
                    allow_emd_fallback=self.allow_emd_fallback,
                ),
                range(len(self.measures)),
                num_workers=self.num_workers,
            )
            interpolated = np.stack([result.interpolated_support for result in interpolated_results], axis=0)
            next_supports = interpolated
        else:
            raise AssertionError(f"unhandled algorithm variant: {self.algorithm_variant}")
        metrics = compute_round_metrics(
            previous,
            interpolated,
            next_supports,
            self.measures,
            self.state.weights,
            self.A,
            gossip_steps,
            solver=self.solver,
            sinkhorn_reg=self.sinkhorn_reg,
            interpolation_base_supports=interpolation_base,
            gossip_input_supports=gossip_input,
            num_workers=self.num_workers,
            compute_gossip_equivalence=self.compute_gossip_equivalence,
            allow_emd_fallback=self.allow_emd_fallback,
        )
        self.state = RunnerState(
            supports=np.asarray(next_supports, dtype=np.float64),
            weights=self.state.weights.copy(),
            round_idx=round_idx + 1,
        )
        return RoundResult(
            round_idx=round_idx,
            algorithm_variant=self.algorithm_variant,
            eta=eta,
            gossip_steps=gossip_steps,
            previous_supports=previous,
            interpolated_supports=interpolated,
            next_supports=np.asarray(next_supports, dtype=np.float64),
            metrics=metrics,
            communication_payload_shape=tuple(gossip_input.shape[1:]),
        )

    def run(self, *, retain_history: bool = True) -> RunResult:
        if retain_history:
            history = [self.step() for _ in range(self.rounds)]
        else:
            for _ in range(self.rounds):
                self.step()
            history = []
        return RunResult(history=history, final_state=self.state)
