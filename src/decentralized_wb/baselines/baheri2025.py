from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np

from decentralized_wb.baselines.common import (
    BYTES_PER_SCALAR,
    EPS,
    BaselineRunResult,
    computation_payload,
    consensus_residual,
    directed_message_count,
    elapsed,
    fixed_support_objective,
    has_converged_by_objective,
    has_converged_by_update,
    histograms_on_support,
    simplex_normalize,
    softmax_rows,
    trajectory_payload,
    weight_update_residual,
)
from decentralized_wb.distributions import DiscreteMeasure

METHOD_ID = "baheri_2025_log_gossip_sinkhorn"
PAPER = "Baheri and Vahid 2025, Geometry-Aware Decentralized Sinkhorn for Wasserstein Barycenters"


def _squared_support_cost(support: np.ndarray) -> np.ndarray:
    points = np.asarray(support, dtype=np.float64)
    diff = points[:, None, :] - points[None, :, :]
    return np.sum(np.square(diff), axis=2)


def _fixed_range_quantize(
    values: np.ndarray,
    bits: int | None,
    *,
    clip_min: float,
    clip_max: float,
) -> np.ndarray:
    """Clip packet values and optionally quantize on one fixed shared range."""
    if not np.isfinite(clip_min) or not np.isfinite(clip_max) or clip_max <= clip_min:
        raise ValueError("message_clip_max must be greater than message_clip_min, with both finite")
    clipped = np.clip(np.asarray(values, dtype=np.float64), clip_min, clip_max)
    if bits is None:
        return clipped
    if isinstance(bits, bool) or int(bits) != bits or int(bits) <= 0:
        raise ValueError("quantization_bits must be a positive integer or None")
    levels = 2 ** int(bits)
    step = (clip_max - clip_min) / float(levels - 1)
    indices = np.rint((clipped - clip_min) / step)
    return clip_min + indices * step


def _initialize_state(kernel: np.ndarray, num_nodes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Algorithm 1 initialization: u=1, s=log(K^T u), z=s, s_last=s."""
    u = np.ones((int(num_nodes), int(kernel.shape[0])), dtype=np.float64)
    s = np.log(np.maximum(u @ np.asarray(kernel, dtype=np.float64), EPS))
    return u, s, np.array(s, copy=True), np.array(s, copy=True)


def _shared_barycenter_from_log_states(log_states: np.ndarray) -> np.ndarray:
    """Form the paper shared barycenter only after the inner loop completes."""

    values = np.asarray(log_states, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("log states must be a nonempty two-dimensional array")
    mean_log_state = np.mean(values, axis=0)
    shifted = mean_log_state - float(np.max(mean_log_state))
    return simplex_normalize(np.exp(np.clip(shifted, -745.0, 0.0)))


def _validate_doubly_stochastic(mixing_matrix: np.ndarray, num_nodes: int) -> np.ndarray:
    mixing = np.asarray(mixing_matrix, dtype=np.float64)
    if mixing.shape != (int(num_nodes), int(num_nodes)):
        raise ValueError("mixing_matrix shape must match the number of measures")
    if not np.all(np.isfinite(mixing)) or np.any(mixing < 0.0):
        raise ValueError("mixing_matrix must contain finite nonnegative weights")
    if not np.allclose(mixing.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("mixing_matrix must be row stochastic")
    if not np.allclose(mixing.sum(axis=0), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("mixing_matrix must be column stochastic")
    return mixing


def _edge_consensus_residual(values: np.ndarray, mixing_matrix: np.ndarray) -> float:
    """Maximum infinity-norm disagreement over directed graph edges."""
    edge_rows, edge_cols = np.nonzero(
        (mixing_matrix > 0.0) & ~np.eye(mixing_matrix.shape[0], dtype=bool)
    )
    if edge_rows.size == 0:
        return 0.0
    differences = np.abs(values[edge_rows] - values[edge_cols])
    return float(np.max(differences))


def _log_scaling_update_residuals(
    next_scalings: np.ndarray,
    previous_scalings: np.ndarray,
) -> tuple[float, float]:
    """Return gauge-invariant projective and raw log-scaling update residuals."""
    new = np.asarray(next_scalings, dtype=np.float64)
    old = np.asarray(previous_scalings, dtype=np.float64)
    if new.shape != old.shape or new.ndim != 2:
        raise ValueError("log-scaling states must be same-shaped two-dimensional arrays")
    delta = new - old
    per_node_projective = np.max(delta, axis=1) - np.min(delta, axis=1)
    return float(np.max(per_node_projective)), float(np.max(np.abs(delta)))


def _inner_gossip(
    messages: np.ndarray,
    mixing_matrix: np.ndarray,
    *,
    tolerance: float | None,
    step_cap: int,
    self_messages: np.ndarray | None = None,
    on_step: Callable[[np.ndarray, int, float], None] | None = None,
) -> tuple[np.ndarray, int, float]:
    """Run synchronous doubly-stochastic gossip up to tolerance or a fixed cap."""
    if int(step_cap) < 0:
        raise ValueError("inner_step_cap must be nonnegative")
    if tolerance is not None and (not np.isfinite(tolerance) or float(tolerance) < 0.0):
        raise ValueError("inner_tolerance must be finite and nonnegative or None")

    z = np.asarray(messages, dtype=np.float64)
    current_self = (
        None
        if self_messages is None
        else np.asarray(self_messages, dtype=np.float64)
    )
    if current_self is not None and current_self.shape != z.shape:
        raise ValueError("self_messages must have the same shape as messages")
    if current_self is not None and int(step_cap) == 0:
        residual = _edge_consensus_residual(current_self, mixing_matrix)
        return np.array(current_self, copy=True), 0, residual

    residual = _edge_consensus_residual(z, mixing_matrix)
    actual_steps = 0
    while actual_steps < int(step_cap):
        if (
            current_self is None
            and tolerance is not None
            and residual <= float(tolerance)
        ):
            break
        if actual_steps == 0 and current_self is not None:
            diagonal = np.diag(mixing_matrix)[:, None]
            off_diagonal = mixing_matrix - np.diag(np.diag(mixing_matrix))
            z = np.asarray(
                diagonal * current_self + off_diagonal @ z,
                dtype=np.float64,
            )
        else:
            z = np.asarray(mixing_matrix @ z, dtype=np.float64)
        actual_steps += 1
        residual = _edge_consensus_residual(z, mixing_matrix)
        if on_step is not None:
            on_step(z, actual_steps, residual)
        if tolerance is not None and residual <= float(tolerance):
            break
    return z, actual_steps, residual


def _communication_payload(
    *,
    mixing_matrix: np.ndarray,
    support_size: int,
    inner_step_cap: int,
    inner_steps: list[int],
    active_masks: list[np.ndarray],
    quantization_bits: int | None,
) -> dict[str, Any]:
    off_diagonal = (mixing_matrix > 0.0) & ~np.eye(mixing_matrix.shape[0], dtype=bool)
    out_degrees = np.count_nonzero(off_diagonal, axis=1)
    directed_per_gossip = directed_message_count(mixing_matrix)
    event_messages_per_round = [
        int(np.sum(out_degrees[np.asarray(mask, dtype=bool)]))
        for mask in active_masks
    ]
    outer_event_active_nodes = int(sum(np.count_nonzero(mask) for mask in active_masks))
    outer_event_directed_messages = int(sum(event_messages_per_round))
    first_inner_step_directed_messages = int(
        sum(
            event_messages
            for steps, event_messages in zip(inner_steps, event_messages_per_round)
            if int(steps) > 0
        )
    )
    event_only_directed_messages = int(
        outer_event_directed_messages - first_inner_step_directed_messages
    )
    subsequent_inner_steps = int(sum(max(int(steps) - 1, 0) for steps in inner_steps))
    inner_gossip_directed_messages = int(directed_per_gossip * subsequent_inner_steps)
    directed_messages = int(inner_gossip_directed_messages + outer_event_directed_messages)
    potential_subsequent_inner_steps = int(
        max(int(inner_step_cap) - 1, 0) * len(inner_steps)
    )
    potential_inner_directed_messages = int(
        directed_per_gossip * potential_subsequent_inner_steps
    )
    scalars = int(directed_messages * int(support_size))
    if quantization_bits is None:
        event_bytes_per_message = int(support_size) * BYTES_PER_SCALAR
    else:
        event_bytes_per_message = (
            int(support_size) * int(quantization_bits) + 7
        ) // 8
    inner_bytes_per_message = int(support_size) * BYTES_PER_SCALAR
    communication_bytes = int(
        outer_event_directed_messages * event_bytes_per_message
        + inner_gossip_directed_messages * inner_bytes_per_message
    )
    return {
        "num_directed_messages_per_gossip": int(directed_per_gossip),
        "num_undirected_edges": int(directed_per_gossip // 2),
        "gossip_steps": int(inner_step_cap),
        "inner_step_cap": int(inner_step_cap),
        "actual_inner_steps": int(sum(inner_steps)),
        "subsequent_inner_steps": subsequent_inner_steps,
        "rounds": int(len(inner_steps)),
        "payload_dim": int(support_size),
        "node_activations": int(mixing_matrix.shape[0] * len(inner_steps)),
        "active_broadcasts": outer_event_active_nodes,
        "outer_event_active_nodes": outer_event_active_nodes,
        "outer_event_directed_messages": outer_event_directed_messages,
        "first_inner_step_directed_messages": first_inner_step_directed_messages,
        "event_only_directed_messages": event_only_directed_messages,
        "inner_gossip_directed_messages": inner_gossip_directed_messages,
        "subsequent_inner_gossip_directed_messages": inner_gossip_directed_messages,
        "directed_messages": directed_messages,
        "potential_directed_messages": int(
            potential_inner_directed_messages + outer_event_directed_messages
        ),
        "communication_round_equivalents": (
            float(directed_messages) / float(directed_per_gossip)
            if directed_per_gossip > 0
            else 0.0
        ),
        "communication_scalars": scalars,
        "communication_bytes": communication_bytes,
        "bytes_per_message": int(event_bytes_per_message),
        "outer_event_bytes_per_message": int(event_bytes_per_message),
        "subsequent_inner_bytes_per_message": int(inner_bytes_per_message),
        "packet_precision_semantics": (
            "quantization applies to event-cache packets only; subsequent "
            "inner-gossip states are full precision"
        ),
        "message_accounting_schema": "baheri_eq8_self_local_neighbor_cache_v3",
        "first_inner_step_uses_outer_event_packets": True,
        "first_inner_step_uses_latest_neighbor_cache": True,
        "first_inner_self_contribution": "current_local_s_full_precision",
        "initial_neighbor_cache_priming_directed_messages": 0,
        "initial_neighbor_cache_priming_semantics": (
            "identical_initial_s_reconstructed_locally_at_every_node"
        ),
    }


def run(
    *,
    measures: list[DiscreteMeasure],
    fixed_support: np.ndarray,
    mixing_matrix: np.ndarray,
    rounds: int,
    gossip_steps: int = 1,
    inner_tolerance: float | None = None,
    inner_step_cap: int | None = None,
    epsilon: float = 0.05,
    ridge: float = 1e-12,
    event_threshold: float = 0.0,
    message_clip_min: float = -50.0,
    message_clip_max: float = 50.0,
    quantization_bits: int | None = None,
    evaluation_measures: list[DiscreteMeasure] | None = None,
    evaluation_solver: str = "emd",
    sinkhorn_reg: float = 0.05,
    seed: int = 0,
    convergence_tolerance: float | None = None,
    convergence_metric: str = "successive_update_residual",
    convergence_patience: int = 1,
    min_rounds: int = 1,
    num_workers: int = 1,
    inner_objective_monitoring_round_limit: float | None = None,
    initialization: str = "paper_native",
    **_: Any,
) -> BaselineRunResult:
    """Run a deterministic controlled baseline based on Baheri--Vahid Algorithm 1."""
    start = time.perf_counter()
    del seed
    if not measures:
        raise ValueError("measures must be nonempty")
    if int(rounds) < 0:
        raise ValueError("rounds must be nonnegative")
    if not np.isfinite(epsilon) or float(epsilon) <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    if not np.isfinite(ridge) or float(ridge) <= 0.0:
        raise ValueError("ridge must be finite and positive")
    if not np.isfinite(event_threshold) or float(event_threshold) < 0.0:
        raise ValueError("event_threshold must be finite and nonnegative")
    if inner_objective_monitoring_round_limit is not None and (
        not np.isfinite(inner_objective_monitoring_round_limit)
        or float(inner_objective_monitoring_round_limit) < 0.0
    ):
        raise ValueError(
            "inner_objective_monitoring_round_limit must be finite and nonnegative or None"
        )
    metric = str(convergence_metric).lower().strip()
    supported_metrics = {
        "projective_log_scaling_residual",
        "successive_update_residual",
        "objective_change",
    }
    if metric not in supported_metrics:
        raise ValueError(
            "convergence_metric must be 'projective_log_scaling_residual', "
            "'successive_update_residual', or 'objective_change'"
        )
    if convergence_tolerance is not None and (
        not np.isfinite(convergence_tolerance)
        or float(convergence_tolerance) < 0.0
    ):
        raise ValueError("convergence_tolerance must be finite and nonnegative or None")
    if int(convergence_patience) <= 0:
        raise ValueError("convergence_patience must be positive")
    if int(min_rounds) < 0:
        raise ValueError("min_rounds must be nonnegative")
    initialization_mode = str(initialization).lower().strip()
    if initialization_mode not in {"paper_native", "shared_uniform"}:
        raise ValueError(
            "initialization must be 'paper_native' or 'shared_uniform'"
        )

    cap = int(gossip_steps) if inner_step_cap is None else int(inner_step_cap)
    if cap < 0:
        raise ValueError("inner_step_cap must be nonnegative")
    # Validate the fixed packet range and bit count even if no event happens.
    _fixed_range_quantize(
        np.zeros(1, dtype=np.float64),
        quantization_bits,
        clip_min=float(message_clip_min),
        clip_max=float(message_clip_max),
    )

    support = np.asarray(fixed_support, dtype=np.float64)
    histograms = histograms_on_support(support, measures)
    mixing = _validate_doubly_stochastic(mixing_matrix, len(measures))
    cost = _squared_support_cost(support)
    kernel = np.exp(-cost / float(epsilon))
    objective_measures = measures if evaluation_measures is None else evaluation_measures
    objective_solver = str(evaluation_solver).lower().strip()
    if objective_solver not in {"emd", "sinkhorn"}:
        raise ValueError("evaluation_solver must be emd or sinkhorn")
    support_size = int(support.shape[0])
    num_nodes = int(len(measures))
    histogram_projection_entries = int(sum(measure.size for measure in measures) * support_size)
    kernel_entries_per_multiply = int(num_nodes * support_size * support_size)
    objective_entries_per_evaluation = int(
        sum(measure.size for measure in objective_measures) * support_size
    )
    initialization_compute_entries = int(
        histogram_projection_entries + kernel_entries_per_multiply
    )

    initial_u, initial_s, paper_native_z, s_last = _initialize_state(
        kernel,
        len(measures),
    )
    del initial_u
    if initialization_mode == "paper_native":
        z = np.array(paper_native_z, dtype=np.float64, copy=True)
    else:
        # Fair-comparison adaptation: all nodes start from the same uniform
        # fixed-support histogram. This is a local constant assignment and
        # therefore requires neither a centralized aggregation nor a message.
        z = np.zeros_like(paper_native_z, dtype=np.float64)
    initial_z_minus_s_max_abs_error = float(np.max(np.abs(z - initial_s)))
    # Algorithm initialization is identical at every node because K and u=1
    # are shared. Each node can reconstruct every initial neighbor-cache entry
    # locally, so this priming is full precision and communication-free. Keep
    # this paper-native s/s_last/cache state in shared_uniform mode as well:
    # event triggering and the first cached-neighbor update retain Eq. (8)
    # semantics while only the displayed/iterated z state is adapted.
    cached_packets = np.array(initial_s, dtype=np.float64, copy=True)
    previous_weights = softmax_rows(z)
    round_zero_weight_min = float(np.min(previous_weights))
    round_zero_weight_max = float(np.max(previous_weights))
    initial_offline_mean = _shared_barycenter_from_log_states(z)
    round_numbers: list[int] = [0]
    initial_eval_start = time.perf_counter()
    initial_objective = fixed_support_objective(
        support,
        initial_offline_mean,
        objective_measures,
        solver=objective_solver,
        sinkhorn_reg=sinkhorn_reg,
        num_workers=num_workers,
    )
    initial_objective_eval_seconds = float(
        time.perf_counter() - initial_eval_start
    )
    objective_values: list[float] = [initial_objective]
    consensus_values: list[float] = [consensus_residual(previous_weights)]
    update_values: list[float] = [0.0]
    cumulative_runtime_seconds: list[float] = [elapsed(start)]
    cumulative_compute_cost_entries: list[int] = [
        initialization_compute_entries + objective_entries_per_evaluation
    ]
    cumulative_communication_scalars: list[int] = [0]
    cumulative_directed_messages: list[int] = [0]
    cumulative_inner_gossip_directed_messages: list[int] = [0]
    cumulative_first_inner_step_directed_messages: list[int] = [0]
    cumulative_communication_rounds: list[float] = [0.0]
    cumulative_active_broadcasts: list[int] = [0]
    cumulative_outer_event_directed_messages: list[int] = [0]
    cumulative_node_activations: list[int] = [0]
    communication_checkpoint_rounds: list[float] = [0.0]
    communication_checkpoint_objectives: list[float] = [initial_objective]
    communication_checkpoint_consensus: list[float] = [
        consensus_residual(previous_weights)
    ]
    communication_checkpoint_outer_rounds: list[int] = [0]
    communication_checkpoint_phases: list[str] = ["initial"]
    communication_checkpoint_inner_steps: list[int] = [0]
    communication_checkpoint_terminal: list[bool] = [True]
    communication_checkpoint_directed_messages: list[int] = [0]
    communication_checkpoint_eval_seconds: list[float] = [
        initial_objective_eval_seconds
    ]
    inner_steps: list[int] = []
    inner_residuals: list[float] = []
    inner_cap_hits: list[bool] = []
    inner_stop_reasons: list[str] = []
    active_masks: list[np.ndarray] = []
    previous_z = np.array(z, dtype=np.float64, copy=True)
    projective_update_values: list[float] = [0.0]
    raw_log_scaling_update_values: list[float] = [0.0]
    converged_by_policy = False
    stopping_reason = "max_rounds"
    off_diagonal = (mixing > 0.0) & ~np.eye(mixing.shape[0], dtype=bool)
    out_degrees = np.count_nonzero(off_diagonal, axis=1)
    inner_gossip_directed_messages_so_far = 0
    first_inner_step_directed_messages_so_far = 0
    active_broadcasts_so_far = 0
    outer_event_directed_messages_so_far = 0
    directed_per_gossip = directed_message_count(mixing)
    diagnostic_objective_seconds = 0.0

    def monitor_communication_checkpoint(
        state: np.ndarray,
        *,
        outer_round: int,
        phase: str,
        inner_step: int,
        terminal: bool,
    ) -> tuple[float, float] | None:
        nonlocal diagnostic_objective_seconds
        if inner_objective_monitoring_round_limit is None or directed_per_gossip <= 0:
            return None
        total_messages = (
            inner_gossip_directed_messages_so_far
            + outer_event_directed_messages_so_far
        )
        if total_messages <= communication_checkpoint_directed_messages[-1]:
            return None
        display_round = float(total_messages) / float(directed_per_gossip)
        if display_round > float(inner_objective_monitoring_round_limit) + 1.0e-12:
            return None
        checkpoint_weights = softmax_rows(state)
        checkpoint_mean = simplex_normalize(checkpoint_weights.mean(axis=0))
        eval_start = time.perf_counter()
        checkpoint_objective = fixed_support_objective(
            support,
            checkpoint_mean,
            objective_measures,
            solver=objective_solver,
            sinkhorn_reg=sinkhorn_reg,
            num_workers=num_workers,
        )
        eval_seconds = float(time.perf_counter() - eval_start)
        diagnostic_objective_seconds += eval_seconds
        communication_checkpoint_rounds.append(display_round)
        communication_checkpoint_objectives.append(float(checkpoint_objective))
        communication_checkpoint_consensus.append(consensus_residual(checkpoint_weights))
        communication_checkpoint_outer_rounds.append(int(outer_round))
        communication_checkpoint_phases.append(str(phase))
        communication_checkpoint_inner_steps.append(int(inner_step))
        communication_checkpoint_terminal.append(bool(terminal))
        communication_checkpoint_directed_messages.append(int(total_messages))
        communication_checkpoint_eval_seconds.append(eval_seconds)
        return float(checkpoint_objective), eval_seconds

    for round_idx in range(int(rounds)):
        v = np.exp(np.clip(z, -745.0, 80.0))
        u = histograms / np.maximum(v @ kernel.T + float(ridge), EPS)
        local_s = np.log(np.maximum(u @ kernel, EPS))

        if float(event_threshold) == 0.0:
            # The paper's delta=0 setting is the always-gossip regime,
            # including the exact-equality boundary.
            active = np.ones(num_nodes, dtype=bool)
        else:
            active = (
                np.max(np.abs(local_s - s_last), axis=1)
                > float(event_threshold)
            )
        if np.any(active):
            cached_packets[active] = _fixed_range_quantize(
                local_s[active],
                quantization_bits,
                clip_min=float(message_clip_min),
                clip_max=float(message_clip_max),
            )
            s_last[active] = local_s[active]
        active_masks.append(np.array(active, dtype=bool, copy=True))

        active_count = int(np.count_nonzero(active))
        outer_event_messages = int(
            np.sum(out_degrees[np.asarray(active, dtype=bool)])
        )
        active_broadcasts_so_far += active_count
        outer_event_directed_messages_so_far += outer_event_messages
        terminal_checkpoint: tuple[float, float] | None = None

        def observe_inner_step(
            state: np.ndarray,
            inner_step: int,
            step_residual: float,
        ) -> None:
            nonlocal first_inner_step_directed_messages_so_far
            nonlocal inner_gossip_directed_messages_so_far, terminal_checkpoint
            if inner_step == 1:
                # The event phase has already supplied each active source's
                # z^(0) packet. The first W @ z update consumes those cached
                # packets without retransmitting them.
                first_inner_step_directed_messages_so_far += outer_event_messages
            else:
                inner_gossip_directed_messages_so_far += directed_per_gossip
            tolerance_reached_at_step = (
                inner_tolerance is not None
                and step_residual <= float(inner_tolerance)
            )
            terminal = bool(tolerance_reached_at_step or inner_step >= cap)
            checkpoint = monitor_communication_checkpoint(
                state,
                outer_round=round_idx + 1,
                phase="inner_gossip",
                inner_step=inner_step,
                terminal=terminal,
            )
            if terminal:
                terminal_checkpoint = checkpoint

        z, steps, residual = _inner_gossip(
            cached_packets,
            mixing,
            tolerance=inner_tolerance,
            step_cap=cap,
            self_messages=local_s,
            on_step=observe_inner_step,
        )
        inner_steps.append(int(steps))
        inner_residuals.append(float(residual))
        tolerance_reached = inner_tolerance is not None and residual <= float(inner_tolerance)
        cap_hit = not tolerance_reached and int(steps) >= cap
        inner_cap_hits.append(bool(cap_hit))
        inner_stop_reasons.append("inner_step_cap" if cap_hit else "inner_tolerance")
        total_directed_messages_so_far = int(
            inner_gossip_directed_messages_so_far
            + outer_event_directed_messages_so_far
        )
        next_weights = softmax_rows(z)
        shared_outer_barycenter = _shared_barycenter_from_log_states(z)
        projective_update, raw_log_scaling_update = _log_scaling_update_residuals(
            z,
            previous_z,
        )

        round_numbers.append(round_idx + 1)
        if terminal_checkpoint is None:
            terminal_objective = fixed_support_objective(
                support,
                shared_outer_barycenter,
                objective_measures,
                solver=objective_solver,
                sinkhorn_reg=sinkhorn_reg,
                num_workers=num_workers,
            )
        else:
            terminal_objective, terminal_eval_seconds = terminal_checkpoint
            # The completed inner-loop checkpoint is the ordinary outer
            # objective evaluation, so only nonterminal diagnostic evaluations
            # are excluded from algorithm runtime/resource accounting.
            diagnostic_objective_seconds -= terminal_eval_seconds
        objective_values.append(float(terminal_objective))
        consensus_values.append(consensus_residual(next_weights))
        update_values.append(weight_update_residual(next_weights, previous_weights))
        projective_update_values.append(projective_update)
        raw_log_scaling_update_values.append(raw_log_scaling_update)
        cumulative_runtime_seconds.append(
            max(0.0, elapsed(start) - diagnostic_objective_seconds)
        )
        completed_outer_rounds = round_idx + 1
        cumulative_compute_cost_entries.append(
            int(
                initialization_compute_entries
                + 2 * completed_outer_rounds * kernel_entries_per_multiply
                + (completed_outer_rounds + 1) * objective_entries_per_evaluation
            )
        )
        cumulative_inner_gossip_directed_messages.append(
            int(inner_gossip_directed_messages_so_far)
        )
        cumulative_first_inner_step_directed_messages.append(
            int(first_inner_step_directed_messages_so_far)
        )
        cumulative_directed_messages.append(total_directed_messages_so_far)
        directed_per_gossip = directed_message_count(mixing)
        cumulative_communication_rounds.append(
            float(total_directed_messages_so_far) / float(directed_per_gossip)
            if directed_per_gossip > 0
            else 0.0
        )
        cumulative_communication_scalars.append(
            int(total_directed_messages_so_far * support_size)
        )
        cumulative_active_broadcasts.append(int(active_broadcasts_so_far))
        cumulative_outer_event_directed_messages.append(
            int(outer_event_directed_messages_so_far)
        )
        cumulative_node_activations.append(int(completed_outer_rounds * num_nodes))
        previous_weights = next_weights
        previous_z = np.array(z, dtype=np.float64, copy=True)
        if metric == "objective_change":
            converged = has_converged_by_objective(
                objective_values,
                tolerance=convergence_tolerance,
                patience=int(convergence_patience),
                min_rounds=int(min_rounds),
            )
        elif metric == "projective_log_scaling_residual":
            converged = has_converged_by_update(
                projective_update_values[1:],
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

    per_node_weights = softmax_rows(z)
    weights = _shared_barycenter_from_log_states(z)
    completed_rounds = len(inner_steps)
    active_counts = [int(np.count_nonzero(mask)) for mask in active_masks]
    graph_is_symmetric = bool(
        np.allclose(mixing, mixing.T, rtol=0.0, atol=1.0e-12)
    )
    graph_reachability = np.eye(num_nodes, dtype=bool)
    graph_reachability |= off_diagonal | off_diagonal.T
    for pivot in range(num_nodes):
        graph_reachability |= (
            graph_reachability[:, pivot, None]
            & graph_reachability[pivot, None, :]
        )
    graph_is_connected = bool(np.all(graph_reachability))
    trajectory = trajectory_payload(
        rounds=round_numbers,
        objective_values=objective_values,
        consensus_values=consensus_values,
        update_values=update_values,
        objective_source=f"fixed_support_eval_{objective_solver}",
    )
    trajectory.update(
        {
            "projective_log_scaling_residual": projective_update_values,
            "raw_log_scaling_max_abs_delta": raw_log_scaling_update_values,
            "convergence_metric": metric,
            "convergence_residual_values": (
                projective_update_values
                if metric == "projective_log_scaling_residual"
                else (
                    update_values
                    if metric == "successive_update_residual"
                    else [
                        0.0,
                        *[
                            abs(current - previous)
                            for previous, current in zip(
                                objective_values[:-1],
                                objective_values[1:],
                            )
                        ],
                    ]
                )
            ),
            "cumulative_runtime_seconds": cumulative_runtime_seconds,
            "cumulative_compute_cost_entries": cumulative_compute_cost_entries,
            "cumulative_communication_scalars": cumulative_communication_scalars,
            "cumulative_directed_messages": cumulative_directed_messages,
            "cumulative_inner_gossip_directed_messages": (
                cumulative_inner_gossip_directed_messages
            ),
            "cumulative_first_inner_step_directed_messages": (
                cumulative_first_inner_step_directed_messages
            ),
            "cumulative_communication_rounds": cumulative_communication_rounds,
            "cumulative_active_broadcasts": cumulative_active_broadcasts,
            "cumulative_outer_event_directed_messages": (
                cumulative_outer_event_directed_messages
            ),
            "cumulative_node_activations": cumulative_node_activations,
        }
    )
    monitored_checkpoint_eval_count = len(
        communication_checkpoint_objectives
    )
    reused_formal_outer_eval_count = int(
        sum(communication_checkpoint_terminal)
    )
    additional_diagnostic_eval_count = int(
        monitored_checkpoint_eval_count - reused_formal_outer_eval_count
    )
    if inner_objective_monitoring_round_limit is not None:
        trajectory["communication_checkpoints"] = {
            "schema": "baheri_post_gossip_objective_trace_v2",
            "rounds": communication_checkpoint_rounds,
            "objective_values": communication_checkpoint_objectives,
            "consensus_residual": communication_checkpoint_consensus,
            "native_outer_rounds": communication_checkpoint_outer_rounds,
            "phases": communication_checkpoint_phases,
            "inner_steps": communication_checkpoint_inner_steps,
            "terminal_outer_checkpoint": communication_checkpoint_terminal,
            "cumulative_directed_messages": communication_checkpoint_directed_messages,
            "objective_evaluation_seconds": communication_checkpoint_eval_seconds,
            "objective_source": f"fixed_support_eval_{objective_solver}",
            "readout_type": "offline_network_mean",
            "centralized_at_evaluation": True,
            "fed_back_into_algorithm": False,
            "checkpoint_policy": "initial_and_every_post_gossip_state",
            "event_only_objectives_recorded": False,
            "first_inner_step_uses_outer_event_packets": True,
            "first_inner_step_uses_latest_neighbor_cache": True,
            "first_inner_self_contribution": "current_local_s_full_precision",
            "monitoring_round_limit": float(inner_objective_monitoring_round_limit),
            "additional_diagnostic_evaluation_overhead_excluded_from_algorithm_runtime": True,
            "initialization": initialization_mode,
            "round_zero_is_actual_algorithm_state": True,
        }
    computation = computation_payload(
        measures=measures,
        support_size=support_size,
        rounds=completed_rounds,
        objective_eval_count=len(objective_values),
    )
    computation.update(
        {
            "training_cost_entries": int(
                initialization_compute_entries
                + 2 * completed_rounds * kernel_entries_per_multiply
            ),
            "objective_cost_entries": int(
                len(objective_values) * objective_entries_per_evaluation
            ),
            "histogram_projection_cost_entries": histogram_projection_entries,
            "kernel_initialization_cost_entries": kernel_entries_per_multiply,
            "kernel_iteration_cost_entries": int(
                2 * completed_rounds * kernel_entries_per_multiply
            ),
            "objective_cost_entries_per_evaluation": objective_entries_per_evaluation,
        }
    )
    if inner_objective_monitoring_round_limit is not None:
        computation.update(
            {
                "monitored_checkpoint_eval_count": int(
                    monitored_checkpoint_eval_count
                ),
                "reused_formal_outer_eval_count": int(
                    reused_formal_outer_eval_count
                ),
                "additional_diagnostic_eval_count": int(
                    additional_diagnostic_eval_count
                ),
                "additional_diagnostic_objective_cost_entries": int(
                    additional_diagnostic_eval_count
                    * objective_entries_per_evaluation
                ),
                "additional_diagnostic_objective_cost_excluded_from_algorithm_resources": True,
            }
        )
    return BaselineRunResult(
        method_id=METHOD_ID,
        paper=PAPER,
        support=np.array(support, dtype=np.float64, copy=True),
        weights=weights,
        trajectory=trajectory,
        communication=_communication_payload(
            mixing_matrix=mixing,
            support_size=int(support.shape[0]),
            inner_step_cap=cap,
            inner_steps=inner_steps,
            active_masks=active_masks,
            quantization_bits=quantization_bits,
        ),
        computation=computation,
        runtime={
            "total_seconds": max(0.0, elapsed(start) - diagnostic_objective_seconds),
            **(
                {
                    "monitored_checkpoint_objective_evaluation_seconds": float(
                        sum(communication_checkpoint_eval_seconds)
                    ),
                    "additional_diagnostic_objective_evaluation_seconds": float(
                        diagnostic_objective_seconds
                    ),
                    "additional_diagnostic_objective_overhead_excluded": True,
                }
                if inner_objective_monitoring_round_limit is not None
                else {}
            ),
        },
        extra={
            "claim_tier": "controlled-baseline",
            "paper_exact_promotion_status": "blocked_no_official_code_or_complete_settings",
            "paper_id": "2509.14521",
            "paper_version": "v4",
            "blocking_inputs": [
                "official_implementation",
                "complete_experiment_generating_settings_and_seeds",
            ],
            "proxy_inputs": [
                "project_fixed_support_histogram_projection",
                "synchronous_doubly_stochastic_mixing",
            ],
            "paper_constraint_alignment": {
                "common_fixed_support": True,
                "uniform_agent_weight": True,
                "entropic_epsilon": float(epsilon),
                "ridge": float(ridge),
                "graph_doubly_stochastic_validated": True,
                "graph_undirected_symmetric": graph_is_symmetric,
                "graph_connected": graph_is_connected,
                "always_gossip_delta_zero": bool(float(event_threshold) == 0.0),
                "full_precision_packets": quantization_bits is None,
                "shared_comparison_inputs": (
                    "runner_provided_data_support_graph_and_evaluation"
                ),
                "paper_native_initialization": bool(
                    initialization_mode == "paper_native"
                ),
                "shared_uniform_comparison_initialization": bool(
                    initialization_mode == "shared_uniform"
                ),
                "same_free_support_feasible_set_as_ours": False,
                "feasible_set_difference": (
                    "Baheri controlled baseline uses a common fixed support; "
                    "ours optimizes free support"
                ),
            },
            "metric_name": (
                "exact_emd_wb_objective"
                if objective_solver == "emd"
                else "sinkhorn_wb_objective"
            ),
            "display_round_semantics": "normalized_full_network_communication_round",
            "native_checkpoint_semantics": "outer_sinkhorn_iteration",
            "communication_checkpoint_semantics": (
                "initial_and_every_post_gossip_state_event_packets_reused_for_first_step"
                if inner_objective_monitoring_round_limit is not None
                else "not_recorded"
            ),
            "readout_type": "offline_network_mean",
            "centralized_at_evaluation": True,
            "documented_deviations": [
                "project measures are projected to histograms on a common fixed support",
                "inner gossip is synchronous with one fixed doubly-stochastic mixing matrix",
                "packet clipping uses one user-configured fixed global range",
                (
                    "the reported network mean is aggregated offline only for "
                    f"{'exact-EMD' if objective_solver == 'emd' else 'Sinkhorn'} evaluation"
                ),
            ],
            "algorithm_family": "geometry_aware_log_domain_sinkhorn_gossip",
            "algorithm_variant": "synchronous_fixed_range_controlled_baseline",
            "epsilon": float(epsilon),
            "ridge": float(ridge),
            "event_threshold": float(event_threshold),
            "inner_tolerance": None if inner_tolerance is None else float(inner_tolerance),
            "inner_step_cap": int(cap),
            "actual_inner_steps_per_round": inner_steps,
            "inner_consensus_residual_per_round": inner_residuals,
            "inner_step_cap_hit_per_round": inner_cap_hits,
            "cap_hit_per_round": inner_cap_hits,
            "inner_stop_reason_per_round": inner_stop_reasons,
            "inner_step_cap_hit_rate": float(np.mean(inner_cap_hits)) if inner_cap_hits else 0.0,
            "cap_hit_rate": float(np.mean(inner_cap_hits)) if inner_cap_hits else 0.0,
            "active_broadcasts_per_round": active_counts,
            "active_broadcasts_total": int(sum(active_counts)),
            "communication_counting_semantics": {
                "inner_gossip": (
                    "the first update uses current full-precision local_s for "
                    "the self term and latest cached packets for neighbor terms; "
                    "full positive off-diagonal mixing edges are transmitted "
                    "only for subsequent steps"
                ),
                "initial_neighbor_cache_priming": (
                    "initial_s is identical and locally reconstructible at every "
                    "node, so neighbor caches are primed at full precision with "
                    "zero directed messages"
                ),
                "outer_event_active_nodes": (
                    "nodes_refreshing_their_cached_packet_at_an_outer_iteration"
                ),
                "outer_event_directed_messages": (
                    "positive_off_diagonal_out_edges_of_outer_event_active_nodes"
                ),
                "communication_scalars": (
                    "the disjoint union of outer-event packets and subsequent-inner-gossip "
                    "directed messages times support_size"
                ),
                "display_round": (
                    "total_directed_messages_divided_by_full_graph_directed_edges"
                ),
            },
            "message_clip_min": float(message_clip_min),
            "message_clip_max": float(message_clip_max),
            "quantization_bits": None if quantization_bits is None else int(quantization_bits),
            "initialization": initialization_mode,
            "initialization_audit": {
                "schema": "baheri_initialization_audit_v1",
                "requested_mode": initialization_mode,
                "algorithm_round_zero_log_scaling": (
                    "paper_native_log_K_transpose_ones"
                    if initialization_mode == "paper_native"
                    else "all_zero_local_constant"
                ),
                "algorithm_round_zero_weights": (
                    "softmax_log_K_transpose_ones"
                    if initialization_mode == "paper_native"
                    else "uniform_one_over_support_size"
                ),
                "round_zero_is_shared_uniform": bool(
                    initialization_mode == "shared_uniform"
                ),
                "round_zero_weight_min": round_zero_weight_min,
                "round_zero_weight_max": round_zero_weight_max,
                "round_zero_requires_central_aggregation": False,
                "round_zero_directed_messages": 0,
                "paper_native_initial_s_preserved": True,
                "paper_native_s_last_preserved": True,
                "paper_native_neighbor_cache_preserved": True,
                "initial_neighbor_cache_source": (
                    "locally_reconstructed_log_K_transpose_ones"
                ),
                "initial_neighbor_cache_directed_messages": 0,
                "paper_algorithm_one_initialization_exact": bool(
                    initialization_mode == "paper_native"
                ),
                "controlled_initialization_adaptation": (
                    None
                    if initialization_mode == "paper_native"
                    else "replace_only_initial_z_with_shared_uniform_log_scaling"
                ),
                "round_zero_objective_uses_actual_algorithm_state": True,
            },
            "initialization_equations": {
                "u": "ones",
                "s": "log(K.T @ u)",
                "z": (
                    "s"
                    if initialization_mode == "paper_native"
                    else "zeros (controlled shared-uniform comparison adaptation)"
                ),
                "s_last": "s",
            },
            "initial_state_equalities_max_abs_error": {
                "z_minus_s": initial_z_minus_s_max_abs_error,
                "s_last_minus_s": 0.0,
            },
            "first_inner_update_semantics": {
                "self": "current_local_s_full_precision",
                "neighbors": "latest_cached_event_packets",
                "equation": (
                    "z_i_next=W_ii*local_s_i+sum_{j!=i}W_ij*cached_packet_j"
                ),
            },
            "per_node_log_scalings": np.asarray(z, dtype=np.float64).tolist(),
            "per_node_weights": per_node_weights.tolist(),
            "offline_consensus_mean_weights": weights.tolist(),
            "result_weights_source": "exp_normalized_arithmetic_mean_of_log_states_at_completed_outer_checkpoint",
            "offline_consensus_aggregation": "paper_shared_candidate_exp_normalize_mean_log_state_after_inner_consensus",
            "requested_rounds": int(rounds),
            "completed_rounds": int(completed_rounds),
            "converged": bool(converged_by_policy),
            "stopping_reason": stopping_reason,
            "convergence_metric": metric,
            "convergence_tolerance": None if convergence_tolerance is None else float(convergence_tolerance),
            "convergence_patience": int(convergence_patience),
            "min_rounds": int(min_rounds),
            "projective_log_scaling_residual_per_round": projective_update_values[1:],
            "raw_log_scaling_max_abs_delta_per_round": raw_log_scaling_update_values[1:],
            "convergence_residual_values_per_round": (
                trajectory["convergence_residual_values"][1:]
            ),
            "convergence_stop_semantics": (
                "after each completed outer iteration, stop immediately once the "
                "selected residual satisfies tolerance for convergence_patience "
                "eligible iterations at or after min_rounds; no later event, "
                "communication, or checkpoint is executed"
            ),
            "outer_stopping_semantics": {
                "paper_eq14_raw_residual": "max_abs(z_new-z_old)",
                "paper_eq14_gauge_issue": (
                    "changes under per-node additive log-scaling gauge shifts"
                ),
                "controlled_adaptation": "hilbert_projective_log_scaling_residual",
                "controlled_residual": (
                    "max_nodes(max(delta_z)-min(delta_z))"
                ),
                "stop_timing": "immediately_after_completed_outer_iteration",
                "post_stop_updates": False,
            },
            "projective_residual_semantics": (
                "max over nodes of max(delta_z)-min(delta_z), invariant to "
                "per-node additive log-scaling gauge shifts"
            ),
        },
    )
