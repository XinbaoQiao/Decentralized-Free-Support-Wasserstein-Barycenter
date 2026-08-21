import numpy as np
import pytest

from decentralized_wb.baselines import baheri2025
from decentralized_wb.distributions import DiscreteMeasure


def _problem() -> tuple[list[DiscreteMeasure], np.ndarray, np.ndarray]:
    support = np.array([[0.0], [1.0], [2.0]], dtype=np.float64)
    measures = [
        DiscreteMeasure(support=support, weights=np.array([0.7, 0.2, 0.1])),
        DiscreteMeasure(support=support, weights=np.array([0.1, 0.3, 0.6])),
    ]
    mixing = np.array([[0.75, 0.25], [0.25, 0.75]], dtype=np.float64)
    return measures, support, mixing


def _first_outer_states(
    measures: list[DiscreteMeasure],
    support: np.ndarray,
    *,
    epsilon: float,
    ridge: float = 1.0e-12,
) -> tuple[np.ndarray, np.ndarray]:
    cost = baheri2025._squared_support_cost(support)
    kernel = np.exp(-cost / epsilon)
    _, initial_s, initial_z, _ = baheri2025._initialize_state(
        kernel,
        len(measures),
    )
    histograms = baheri2025.histograms_on_support(support, measures)
    v = np.exp(np.clip(initial_z, -745.0, 80.0))
    u = histograms / np.maximum(v @ kernel.T + ridge, baheri2025.EPS)
    local_s = np.log(np.maximum(u @ kernel, baheri2025.EPS))
    return initial_s, local_s


def _expected_first_inner_update(
    mixing: np.ndarray,
    local_s: np.ndarray,
    cached_packets: np.ndarray,
) -> np.ndarray:
    diagonal = np.diag(mixing)[:, None]
    off_diagonal = mixing - np.diag(np.diag(mixing))
    return diagonal * local_s + off_diagonal @ cached_packets


def test_algorithm_one_initialization_equations():
    kernel = np.array([[1.0, 0.5], [0.25, 1.0]], dtype=np.float64)

    u, s, z, s_last = baheri2025._initialize_state(kernel, num_nodes=3)

    assert np.array_equal(u, np.ones((3, 2)))
    assert np.allclose(s, np.log(np.stack([kernel.T @ np.ones(2)] * 3)))
    assert np.array_equal(z, s)
    assert np.array_equal(s_last, s)


def test_initialization_mode_rejects_unknown_value():
    measures, support, mixing = _problem()

    with pytest.raises(ValueError, match="paper_native.*shared_uniform"):
        baheri2025.run(
            measures=measures,
            fixed_support=support,
            mixing_matrix=mixing,
            rounds=0,
            initialization="centralized_guess",
        )


def test_completed_outer_readout_averages_log_states_before_normalization():
    log_states = np.asarray(
        [
            [3.0, 0.0, -1.0],
            [0.0, 2.0, -2.0],
        ],
        dtype=np.float64,
    )

    shared = baheri2025._shared_barycenter_from_log_states(log_states)
    mean_log = np.mean(log_states, axis=0)
    expected = np.exp(mean_log - np.max(mean_log))
    expected /= np.sum(expected)
    per_node = np.exp(log_states - np.max(log_states, axis=1, keepdims=True))
    per_node /= np.sum(per_node, axis=1, keepdims=True)

    np.testing.assert_allclose(shared, expected, rtol=0.0, atol=1.0e-15)
    assert not np.allclose(shared, np.mean(per_node, axis=0), rtol=0.0, atol=1.0e-6)
    assert np.isclose(np.sum(shared), 1.0, rtol=0.0, atol=1.0e-15)


def test_explicit_paper_native_initialization_matches_default_exactly():
    measures, support, mixing = _problem()
    kwargs = {
        "measures": measures,
        "fixed_support": support,
        "mixing_matrix": mixing,
        "rounds": 2,
        "inner_step_cap": 3,
        "inner_tolerance": None,
        "epsilon": 0.5,
        "event_threshold": 0.0,
        "quantization_bits": None,
        "inner_objective_monitoring_round_limit": 6,
    }

    default = baheri2025.run(**kwargs)
    explicit = baheri2025.run(**kwargs, initialization="paper_native")

    assert np.array_equal(default.weights, explicit.weights)
    for key in (
        "rounds",
        "objective_values",
        "consensus_residual",
        "weight_update_residual",
        "cumulative_directed_messages",
        "cumulative_communication_rounds",
    ):
        assert default.trajectory[key] == explicit.trajectory[key]
    assert (
        default.trajectory["communication_checkpoints"]["objective_values"]
        == explicit.trajectory["communication_checkpoints"]["objective_values"]
    )
    assert default.communication == explicit.communication
    assert default.extra["initialization"] == "paper_native"
    assert default.extra["initialization_audit"] == (
        explicit.extra["initialization_audit"]
    )
    audit = default.extra["initialization_audit"]
    assert audit["paper_algorithm_one_initialization_exact"] is True
    assert audit["controlled_initialization_adaptation"] is None
    assert audit["round_zero_directed_messages"] == 0


def test_shared_uniform_is_real_local_round_zero_and_preserves_paper_cache():
    measures, support, mixing = _problem()
    observed_weights: list[np.ndarray] = []

    def fake_objective(
        fixed_support,
        weights,
        objective_measures,
        *,
        solver,
        sinkhorn_reg,
        num_workers,
    ):
        del fixed_support, objective_measures, solver, sinkhorn_reg, num_workers
        observed_weights.append(np.asarray(weights, dtype=np.float64).copy())
        return float(np.dot(weights, np.arange(1, len(weights) + 1)))

    original_objective = baheri2025.fixed_support_objective
    baheri2025.fixed_support_objective = fake_objective
    try:
        result = baheri2025.run(
            measures=measures,
            fixed_support=support,
            mixing_matrix=mixing,
            rounds=1,
            inner_step_cap=2,
            inner_tolerance=None,
            epsilon=0.5,
            event_threshold=1.0e9,
            quantization_bits=2,
            message_clip_min=-0.1,
            message_clip_max=0.1,
            initialization="shared_uniform",
            inner_objective_monitoring_round_limit=10,
        )
    finally:
        baheri2025.fixed_support_objective = original_objective

    uniform = np.full(support.shape[0], 1.0 / support.shape[0])
    assert np.array_equal(observed_weights[0], uniform)
    assert result.trajectory["objective_values"][0] == 2.0
    assert result.trajectory["communication_checkpoints"]["objective_values"][0] == 2.0
    assert result.trajectory["communication_checkpoints"]["initialization"] == (
        "shared_uniform"
    )
    assert (
        result.trajectory["communication_checkpoints"][
            "round_zero_is_actual_algorithm_state"
        ]
        is True
    )
    audit = result.extra["initialization_audit"]
    assert result.extra["initialization"] == "shared_uniform"
    assert audit["algorithm_round_zero_log_scaling"] == "all_zero_local_constant"
    assert audit["algorithm_round_zero_weights"] == "uniform_one_over_support_size"
    assert audit["round_zero_is_shared_uniform"] is True
    assert audit["round_zero_requires_central_aggregation"] is False
    assert audit["round_zero_directed_messages"] == 0
    assert audit["paper_native_initial_s_preserved"] is True
    assert audit["paper_native_s_last_preserved"] is True
    assert audit["paper_native_neighbor_cache_preserved"] is True
    assert audit["initial_neighbor_cache_directed_messages"] == 0
    assert audit["paper_algorithm_one_initialization_exact"] is False
    assert audit["round_zero_weight_min"] == pytest.approx(1.0 / 3.0)
    assert audit["round_zero_weight_max"] == pytest.approx(1.0 / 3.0)
    assert result.extra["initial_state_equalities_max_abs_error"]["z_minus_s"] > 0.0
    assert result.extra["active_broadcasts_per_round"] == [0]
    assert result.communication["initial_neighbor_cache_priming_directed_messages"] == 0
    cost = baheri2025._squared_support_cost(support)
    kernel = np.exp(-cost / 0.5)
    _, initial_s, _, _ = baheri2025._initialize_state(kernel, len(measures))
    histograms = baheri2025.histograms_on_support(support, measures)
    shared_uniform_v = np.ones_like(initial_s)
    u = histograms / np.maximum(
        shared_uniform_v @ kernel.T + 1.0e-12,
        baheri2025.EPS,
    )
    local_s = np.log(np.maximum(u @ kernel, baheri2025.EPS))
    expected_first = _expected_first_inner_update(mixing, local_s, initial_s)
    assert np.allclose(
        result.extra["per_node_log_scalings"],
        mixing @ expected_first,
    )

    zero_round = baheri2025.run(
        measures=measures,
        fixed_support=support,
        mixing_matrix=mixing,
        rounds=0,
        epsilon=0.5,
        initialization="shared_uniform",
    )
    assert np.array_equal(
        zero_round.extra["per_node_log_scalings"],
        np.zeros((len(measures), support.shape[0])),
    )
    assert np.allclose(
        zero_round.extra["per_node_weights"],
        np.full((len(measures), support.shape[0]), 1.0 / support.shape[0]),
    )
    assert zero_round.communication["directed_messages"] == 0


def test_shared_uniform_delta_zero_monitors_every_communicated_inner_step():
    measures, support, mixing = _problem()

    result = baheri2025.run(
        measures=measures,
        fixed_support=support,
        mixing_matrix=mixing,
        rounds=20,
        inner_step_cap=3,
        inner_tolerance=None,
        epsilon=0.5,
        event_threshold=0.0,
        quantization_bits=None,
        initialization="shared_uniform",
        inner_objective_monitoring_round_limit=100,
        convergence_metric="projective_log_scaling_residual",
        convergence_tolerance=1.0e9,
        convergence_patience=1,
        min_rounds=1,
    )

    checkpoints = result.trajectory["communication_checkpoints"]
    assert checkpoints["rounds"] == [0.0, 1.0, 2.0, 3.0]
    assert checkpoints["inner_steps"] == [0, 1, 2, 3]
    assert checkpoints["cumulative_directed_messages"] == [0, 2, 4, 6]
    assert checkpoints["native_outer_rounds"] == [0, 1, 1, 1]
    assert result.extra["completed_rounds"] == 1
    assert result.communication["communication_round_equivalents"] == 3.0
    assert max(checkpoints["native_outer_rounds"]) == 1


def test_fixed_cap_gossip_runs_exact_number_of_steps():
    _, _, mixing = _problem()
    messages = np.array([[0.0, 2.0], [2.0, 0.0]], dtype=np.float64)

    z, steps, residual = baheri2025._inner_gossip(
        messages,
        mixing,
        tolerance=None,
        step_cap=3,
    )

    assert steps == 3
    assert np.allclose(z, np.linalg.matrix_power(mixing, 3) @ messages)
    assert residual == baheri2025._edge_consensus_residual(z, mixing)

    aligned_z, aligned_steps, _ = baheri2025._inner_gossip(
        messages,
        mixing,
        tolerance=None,
        step_cap=3,
        self_messages=messages,
    )
    assert aligned_steps == 3
    assert np.allclose(aligned_z, z)


def test_inner_tolerance_stops_gossip_early():
    _, _, mixing = _problem()
    messages = np.array([[0.0, 2.0], [2.0, 0.0]], dtype=np.float64)

    _, steps, residual = baheri2025._inner_gossip(
        messages,
        mixing,
        tolerance=0.6,
        step_cap=10,
    )

    assert steps == 2
    assert residual <= 0.6


def test_inner_tolerance_stops_after_current_self_first_update():
    _, _, mixing = _problem()
    messages = np.array([[0.0, 2.0], [2.0, 0.0]], dtype=np.float64)

    z, steps, residual = baheri2025._inner_gossip(
        messages,
        mixing,
        tolerance=0.6,
        step_cap=10,
        self_messages=messages,
    )

    assert steps == 2
    assert residual <= 0.6
    assert np.allclose(z, np.linalg.matrix_power(mixing, steps) @ messages)


def test_first_inner_update_uses_current_self_and_cached_neighbors():
    _, _, mixing = _problem()
    cached_neighbors = np.array(
        [[-4.0, -3.0], [6.0, 7.0]],
        dtype=np.float64,
    )
    current_self = np.array(
        [[10.0, 20.0], [30.0, 40.0]],
        dtype=np.float64,
    )

    z, steps, _ = baheri2025._inner_gossip(
        cached_neighbors,
        mixing,
        tolerance=None,
        step_cap=1,
        self_messages=current_self,
    )

    assert steps == 1
    assert np.allclose(
        z,
        _expected_first_inner_update(mixing, current_self, cached_neighbors),
    )


def test_quantized_event_packets_do_not_quantize_self_contribution():
    measures, support, mixing = _problem()
    _, local_s = _first_outer_states(measures, support, epsilon=0.5)
    cached_packets = baheri2025._fixed_range_quantize(
        local_s,
        2,
        clip_min=-0.1,
        clip_max=0.1,
    )
    expected = _expected_first_inner_update(mixing, local_s, cached_packets)

    result = baheri2025.run(
        measures=measures,
        fixed_support=support,
        mixing_matrix=mixing,
        rounds=1,
        inner_step_cap=1,
        inner_tolerance=None,
        epsilon=0.5,
        event_threshold=0.0,
        quantization_bits=2,
        message_clip_min=-0.1,
        message_clip_max=0.1,
    )

    observed = np.asarray(result.extra["per_node_log_scalings"])
    assert result.extra["active_broadcasts_per_round"] == [2]
    assert np.allclose(observed, expected)
    assert not np.allclose(observed, mixing @ cached_packets)
    assert result.communication["outer_event_bytes_per_message"] == 1
    assert result.communication["subsequent_inner_bytes_per_message"] == 24


def test_high_threshold_uses_full_precision_local_self_and_initial_neighbor_cache():
    measures, support, mixing = _problem()
    initial_s, local_s = _first_outer_states(measures, support, epsilon=0.5)
    expected = _expected_first_inner_update(mixing, local_s, initial_s)

    result = baheri2025.run(
        measures=measures,
        fixed_support=support,
        mixing_matrix=mixing,
        rounds=1,
        inner_step_cap=1,
        inner_tolerance=None,
        epsilon=0.5,
        event_threshold=1.0e9,
        quantization_bits=2,
        message_clip_min=-0.1,
        message_clip_max=0.1,
    )

    assert result.extra["active_broadcasts_per_round"] == [0]
    assert np.allclose(result.extra["per_node_log_scalings"], expected)
    assert (
        result.communication["initial_neighbor_cache_priming_directed_messages"]
        == 0
    )
    assert result.communication["initial_neighbor_cache_priming_semantics"] == (
        "identical_initial_s_reconstructed_locally_at_every_node"
    )


def test_always_gossip_full_precision_still_counts_59_rounds_per_outer():
    measures, support, mixing = _problem()

    result = baheri2025.run(
        measures=measures,
        fixed_support=support,
        mixing_matrix=mixing,
        rounds=2,
        inner_step_cap=59,
        inner_tolerance=None,
        epsilon=0.5,
        event_threshold=0.0,
        quantization_bits=None,
    )

    assert result.extra["actual_inner_steps_per_round"] == [59, 59]
    assert result.extra["active_broadcasts_per_round"] == [2, 2]
    assert result.communication["communication_round_equivalents"] == 118.0
    assert result.trajectory["cumulative_communication_rounds"] == [
        0.0,
        59.0,
        118.0,
    ]


def test_projective_log_scaling_residual_is_gauge_invariant_but_raw_is_not():
    previous = np.array(
        [[0.0, 1.0, -2.0], [4.0, -1.0, 2.0]],
        dtype=np.float64,
    )
    updated = np.array(
        [[2.0, 4.0, -1.0], [3.0, 2.0, 5.0]],
        dtype=np.float64,
    )
    shifted = updated + np.array([[20.0], [-30.0]], dtype=np.float64)

    projective, raw = baheri2025._log_scaling_update_residuals(updated, previous)
    shifted_projective, shifted_raw = baheri2025._log_scaling_update_residuals(
        shifted,
        previous,
    )

    assert shifted_projective == projective
    assert shifted_raw != raw


def test_unknown_convergence_metric_is_rejected():
    measures, support, mixing = _problem()

    with pytest.raises(ValueError, match="projective_log_scaling_residual"):
        baheri2025.run(
            measures=measures,
            fixed_support=support,
            mixing_matrix=mixing,
            rounds=1,
            convergence_metric="not_a_metric",
        )


def test_projective_outer_stop_freezes_completed_rounds_and_communication():
    measures, support, mixing = _problem()

    result = baheri2025.run(
        measures=measures,
        fixed_support=support,
        mixing_matrix=mixing,
        rounds=20,
        inner_step_cap=2,
        inner_tolerance=None,
        epsilon=0.5,
        event_threshold=0.0,
        convergence_metric="projective_log_scaling_residual",
        convergence_tolerance=1.0e9,
        convergence_patience=2,
        min_rounds=1,
        inner_objective_monitoring_round_limit=100,
    )

    assert result.extra["converged"] is True
    assert result.extra["completed_rounds"] == 2
    assert result.extra["stopping_reason"] == (
        "projective_log_scaling_residual_tolerance"
    )
    assert result.communication["rounds"] == 2
    assert result.computation["rounds"] == 2
    assert result.trajectory["rounds"] == [0, 1, 2]
    assert len(result.trajectory["projective_log_scaling_residual"]) == 3
    assert len(result.trajectory["raw_log_scaling_max_abs_delta"]) == 3
    assert result.trajectory["convergence_residual_values"] == (
        result.trajectory["projective_log_scaling_residual"]
    )
    assert result.trajectory["cumulative_directed_messages"][-1] == (
        result.communication["directed_messages"]
    )
    assert result.trajectory["communication_checkpoints"]["native_outer_rounds"][-1] == 2
    assert max(
        result.trajectory["communication_checkpoints"]["native_outer_rounds"]
    ) == 2
    assert len(result.extra["active_broadcasts_per_round"]) == 2
    assert len(result.extra["projective_log_scaling_residual_per_round"]) == 2
    assert len(result.extra["raw_log_scaling_max_abs_delta_per_round"]) == 2
    assert result.extra["paper_constraint_alignment"] == {
        "common_fixed_support": True,
        "uniform_agent_weight": True,
        "entropic_epsilon": 0.5,
        "ridge": 1.0e-12,
        "graph_doubly_stochastic_validated": True,
        "graph_undirected_symmetric": True,
        "graph_connected": True,
        "always_gossip_delta_zero": True,
        "full_precision_packets": True,
        "shared_comparison_inputs": (
            "runner_provided_data_support_graph_and_evaluation"
        ),
        "paper_native_initialization": True,
        "shared_uniform_comparison_initialization": False,
        "same_free_support_feasible_set_as_ours": False,
        "feasible_set_difference": (
            "Baheri controlled baseline uses a common fixed support; "
            "ours optimizes free support"
        ),
    }
    assert result.extra["outer_stopping_semantics"]["post_stop_updates"] is False


def test_quantizer_uses_shared_fixed_range():
    values = np.array([-3.0, -0.4, 0.4, 3.0])

    quantized = baheri2025._fixed_range_quantize(
        values,
        2,
        clip_min=-1.0,
        clip_max=1.0,
    )
    full_precision = baheri2025._fixed_range_quantize(
        values,
        None,
        clip_min=-1.0,
        clip_max=1.0,
    )

    assert np.allclose(quantized, [-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0])
    assert np.allclose(full_precision, [-1.0, -0.4, 0.4, 1.0])


def test_delta_zero_full_precision_cap_three_is_deterministic_and_accounted():
    measures, support, mixing = _problem()
    kwargs = {
        "measures": measures,
        "fixed_support": support,
        "mixing_matrix": mixing,
        "rounds": 2,
        "gossip_steps": 99,
        "inner_step_cap": 3,
        "inner_tolerance": None,
        "epsilon": 0.5,
        "event_threshold": 0.0,
        "quantization_bits": None,
    }

    first = baheri2025.run(**kwargs)
    second = baheri2025.run(**kwargs)

    assert first.extra["claim_tier"] == "controlled-baseline"
    assert first.extra["paper_exact_promotion_status"] == "blocked_no_official_code_or_complete_settings"
    assert first.extra["metric_name"] == "exact_emd_wb_objective"
    assert first.extra["display_round_semantics"] == "normalized_full_network_communication_round"
    assert first.extra["native_checkpoint_semantics"] == "outer_sinkhorn_iteration"
    assert first.extra["paper_id"] == "2509.14521"
    assert first.extra["paper_version"] == "v4"
    assert first.extra["readout_type"] == "offline_network_mean"
    assert first.extra["centralized_at_evaluation"] is True
    assert first.extra["documented_deviations"]
    assert first.extra["offline_consensus_aggregation"] == (
        "paper_shared_candidate_exp_normalize_mean_log_state_after_inner_consensus"
    )
    assert first.extra["actual_inner_steps_per_round"] == [3, 3]
    assert first.extra["inner_step_cap_hit_per_round"] == [True, True]
    assert first.extra["cap_hit_per_round"] == [True, True]
    assert first.extra["inner_stop_reason_per_round"] == ["inner_step_cap", "inner_step_cap"]
    assert first.extra["inner_step_cap_hit_rate"] == 1.0
    assert first.extra["cap_hit_rate"] == 1.0
    assert first.extra["active_broadcasts_per_round"] == [2, 2]
    assert first.communication["active_broadcasts"] == 4
    assert first.communication["outer_event_active_nodes"] == 4
    assert first.communication["outer_event_directed_messages"] == 4
    assert first.communication["first_inner_step_directed_messages"] == 4
    assert first.communication["event_only_directed_messages"] == 0
    assert first.communication["node_activations"] == 4
    assert first.communication["inner_gossip_directed_messages"] == 8
    assert first.communication["subsequent_inner_gossip_directed_messages"] == 8
    assert first.communication["directed_messages"] == 12
    assert first.communication["communication_scalars"] == 36
    assert first.communication["communication_bytes"] == 36 * 8
    assert first.communication["communication_round_equivalents"] == 6.0
    assert first.communication["message_accounting_schema"] == (
        "baheri_eq8_self_local_neighbor_cache_v3"
    )
    assert first.communication["first_inner_step_uses_outer_event_packets"] is True
    assert first.communication["first_inner_step_uses_latest_neighbor_cache"] is True
    assert first.communication["first_inner_self_contribution"] == (
        "current_local_s_full_precision"
    )
    per_node = np.asarray(first.extra["per_node_weights"])
    log_states = np.asarray(first.extra["per_node_log_scalings"])
    offline_mean = np.asarray(first.extra["offline_consensus_mean_weights"])
    assert per_node.shape == (2, 3)
    assert offline_mean.shape == (3,)
    np.testing.assert_allclose(
        offline_mean,
        baheri2025._shared_barycenter_from_log_states(log_states),
        rtol=0.0,
        atol=1.0e-15,
    )
    assert not np.allclose(offline_mean, per_node.mean(axis=0), rtol=0.0, atol=1.0e-6)
    assert np.all(np.isfinite(per_node))
    assert np.all(np.isfinite(first.weights))
    assert first.trajectory["rounds"] == [0, 1, 2]
    assert first.trajectory["weight_update_residual"][0] == 0.0
    assert len(first.trajectory["objective_values"]) == 3
    assert len(first.trajectory["consensus_residual"]) == 3
    assert len(first.trajectory["cumulative_runtime_seconds"]) == 3
    assert np.all(np.diff(first.trajectory["cumulative_runtime_seconds"]) >= 0.0)
    assert first.trajectory["cumulative_node_activations"] == [0, 2, 4]
    assert first.trajectory["cumulative_inner_gossip_directed_messages"] == [0, 4, 8]
    assert first.trajectory["cumulative_first_inner_step_directed_messages"] == [0, 2, 4]
    assert first.trajectory["cumulative_directed_messages"] == [0, 6, 12]
    assert first.trajectory["cumulative_communication_scalars"] == [0, 18, 36]
    assert first.trajectory["cumulative_communication_rounds"] == [0.0, 3.0, 6.0]
    assert first.trajectory["cumulative_active_broadcasts"] == [0, 2, 4]
    assert first.trajectory["cumulative_outer_event_directed_messages"] == [0, 2, 4]
    assert len(first.trajectory["cumulative_compute_cost_entries"]) == 3
    assert np.all(np.diff(first.trajectory["cumulative_compute_cost_entries"]) > 0)
    assert (
        first.trajectory["cumulative_compute_cost_entries"][-1]
        == first.computation["training_cost_entries"]
        + first.computation["objective_cost_entries"]
    )
    assert first.communication["rounds"] == 2
    assert first.computation["rounds"] == 2
    assert first.computation["objective_eval_count"] == 3
    assert np.allclose(first.weights, second.weights, rtol=0.0, atol=0.0)
    for key in ("rounds", "objective_values", "consensus_residual", "weight_update_residual"):
        assert first.trajectory[key] == second.trajectory[key]


def test_partial_inactive_event_packets_supply_first_inner_step_once():
    mixing = np.full((3, 3), 0.25, dtype=np.float64)
    np.fill_diagonal(mixing, 0.5)
    payload = baheri2025._communication_payload(
        mixing_matrix=mixing,
        support_size=4,
        inner_step_cap=2,
        inner_steps=[2, 1],
        active_masks=[
            np.array([True, False, True]),
            np.array([False, False, False]),
        ],
        quantization_bits=None,
    )

    assert payload["num_directed_messages_per_gossip"] == 6
    assert payload["actual_inner_steps"] == 3
    assert payload["subsequent_inner_steps"] == 1
    assert payload["first_inner_step_directed_messages"] == 4
    assert payload["event_only_directed_messages"] == 0
    assert payload["inner_gossip_directed_messages"] == 6
    assert payload["subsequent_inner_gossip_directed_messages"] == 6
    assert payload["directed_messages"] == 10
    assert payload["potential_directed_messages"] == 16
    assert payload["communication_scalars"] == 40
    assert payload["communication_round_equivalents"] == 10.0 / 6.0
    assert payload["node_activations"] == 6
    assert payload["active_broadcasts"] == 2
    assert payload["outer_event_active_nodes"] == 2
    assert payload["outer_event_directed_messages"] == 4


def test_partial_active_event_produces_fractional_first_step_checkpoint():
    measures, support, mixing = _problem()

    result = baheri2025.run(
        measures=measures,
        fixed_support=support,
        mixing_matrix=mixing,
        rounds=1,
        inner_step_cap=2,
        inner_tolerance=None,
        epsilon=0.5,
        event_threshold=2.45,
        inner_objective_monitoring_round_limit=10,
    )

    assert result.extra["active_broadcasts_per_round"] == [1]
    assert result.communication["outer_event_directed_messages"] == 1
    assert result.communication["first_inner_step_directed_messages"] == 1
    assert result.communication["inner_gossip_directed_messages"] == 2
    assert result.communication["directed_messages"] == 3
    checkpoints = result.trajectory["communication_checkpoints"]
    assert checkpoints["rounds"] == [0.0, 0.5, 1.5]
    assert checkpoints["phases"] == ["initial", "inner_gossip", "inner_gossip"]
    assert checkpoints["inner_steps"] == [0, 1, 2]
    assert checkpoints["cumulative_directed_messages"] == [0, 1, 3]


def test_fully_inactive_outer_events_do_not_suppress_dense_inner_gossip():
    measures, support, mixing = _problem()

    result = baheri2025.run(
        measures=measures,
        fixed_support=support,
        mixing_matrix=mixing,
        rounds=2,
        inner_step_cap=2,
        inner_tolerance=None,
        epsilon=0.5,
        event_threshold=1.0e9,
        inner_objective_monitoring_round_limit=10,
    )

    assert result.extra["active_broadcasts_per_round"] == [0, 0]
    assert result.communication["active_broadcasts"] == 0
    assert result.communication["outer_event_directed_messages"] == 0
    assert result.communication["first_inner_step_directed_messages"] == 0
    assert result.communication["actual_inner_steps"] == 4
    assert result.communication["directed_messages"] == 4
    assert result.communication["communication_scalars"] == 12
    assert result.trajectory["cumulative_inner_gossip_directed_messages"] == [0, 2, 4]
    assert result.trajectory["cumulative_first_inner_step_directed_messages"] == [0, 0, 0]
    assert result.trajectory["cumulative_directed_messages"] == [0, 2, 4]
    assert result.trajectory["cumulative_communication_scalars"] == [0, 6, 12]
    assert result.trajectory["cumulative_communication_rounds"] == [0.0, 1.0, 2.0]
    assert result.trajectory["cumulative_active_broadcasts"] == [0, 0, 0]
    assert result.trajectory["cumulative_outer_event_directed_messages"] == [0, 0, 0]
    assert result.extra["communication_counting_semantics"]["inner_gossip"] == (
        "the first update uses current full-precision local_s for the self term "
        "and latest cached packets for neighbor terms; full positive "
        "off-diagonal mixing edges are transmitted only for subsequent steps"
    )
    checkpoints = result.trajectory["communication_checkpoints"]
    assert checkpoints["rounds"] == [0.0, 1.0, 2.0]
    assert checkpoints["phases"] == ["initial", "inner_gossip", "inner_gossip"]
    assert checkpoints["inner_steps"] == [0, 2, 2]
    assert checkpoints["terminal_outer_checkpoint"] == [True, True, True]


def test_evaluation_solver_is_dispatched_at_every_objective_checkpoint(monkeypatch):
    measures, support, mixing = _problem()
    observed_solvers: list[str] = []

    def fake_objective(
        fixed_support,
        weights,
        objective_measures,
        *,
        solver,
        sinkhorn_reg,
        num_workers,
    ):
        del fixed_support, weights, objective_measures, sinkhorn_reg, num_workers
        observed_solvers.append(solver)
        return 7.0

    monkeypatch.setattr(baheri2025, "fixed_support_objective", fake_objective)

    result = baheri2025.run(
        measures=measures,
        fixed_support=support,
        mixing_matrix=mixing,
        rounds=2,
        inner_step_cap=1,
        inner_tolerance=None,
        epsilon=0.5,
        evaluation_solver=" SINKHORN ",
    )

    assert observed_solvers == ["sinkhorn", "sinkhorn", "sinkhorn"]
    assert result.trajectory["objective_values"] == [7.0, 7.0, 7.0]
    assert result.trajectory["objective_source"] == "fixed_support_eval_sinkhorn"
    assert result.extra["metric_name"] == "sinkhorn_wb_objective"


def test_inner_objective_monitor_records_every_real_communication_state(monkeypatch):
    measures, support, mixing = _problem()
    observed_weights: list[np.ndarray] = []

    def fake_objective(
        fixed_support,
        weights,
        objective_measures,
        *,
        solver,
        sinkhorn_reg,
        num_workers,
    ):
        del fixed_support, objective_measures, solver, sinkhorn_reg, num_workers
        observed_weights.append(np.asarray(weights, dtype=np.float64).copy())
        return float(len(observed_weights)) + float(weights[0])

    monkeypatch.setattr(baheri2025, "fixed_support_objective", fake_objective)

    result = baheri2025.run(
        measures=measures,
        fixed_support=support,
        mixing_matrix=mixing,
        rounds=2,
        inner_step_cap=3,
        inner_tolerance=None,
        epsilon=0.5,
        event_threshold=0.0,
        inner_objective_monitoring_round_limit=5,
    )

    checkpoints = result.trajectory["communication_checkpoints"]
    assert checkpoints["schema"] == "baheri_post_gossip_objective_trace_v2"
    assert checkpoints["rounds"] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert checkpoints["phases"] == [
        "initial",
        "inner_gossip",
        "inner_gossip",
        "inner_gossip",
        "inner_gossip",
        "inner_gossip",
    ]
    assert checkpoints["inner_steps"] == [0, 1, 2, 3, 1, 2]
    assert checkpoints["native_outer_rounds"] == [0, 1, 1, 1, 2, 2]
    assert checkpoints["terminal_outer_checkpoint"] == [
        True,
        False,
        False,
        True,
        False,
        False,
    ]
    assert checkpoints["cumulative_directed_messages"] == [0, 2, 4, 6, 8, 10]
    assert len(observed_weights) == 7
    assert result.trajectory["objective_values"] == [
        checkpoints["objective_values"][0],
        checkpoints["objective_values"][3],
        float(7) + float(observed_weights[6][0]),
    ]
    assert result.computation["objective_eval_count"] == 3
    assert result.computation["monitored_checkpoint_eval_count"] == 6
    assert result.computation["reused_formal_outer_eval_count"] == 2
    assert result.computation["additional_diagnostic_eval_count"] == 4
    assert (
        result.computation[
            "additional_diagnostic_objective_cost_excluded_from_algorithm_resources"
        ]
        is True
    )
    assert (
        result.runtime["monitored_checkpoint_objective_evaluation_seconds"]
        >= result.runtime["additional_diagnostic_objective_evaluation_seconds"]
    )
    assert (
        result.runtime["additional_diagnostic_objective_overhead_excluded"]
        is True
    )
    assert result.extra["communication_checkpoint_semantics"] == (
        "initial_and_every_post_gossip_state_event_packets_reused_for_first_step"
    )
    assert checkpoints["checkpoint_policy"] == "initial_and_every_post_gossip_state"
    assert checkpoints["event_only_objectives_recorded"] is False
    assert checkpoints["first_inner_step_uses_outer_event_packets"] is True


def test_zero_inner_steps_count_event_packets_but_record_no_event_objective(monkeypatch):
    measures, support, mixing = _problem()
    objective_calls = 0

    def fake_objective(
        fixed_support,
        weights,
        objective_measures,
        *,
        solver,
        sinkhorn_reg,
        num_workers,
    ):
        nonlocal objective_calls
        del fixed_support, weights, objective_measures, solver, sinkhorn_reg, num_workers
        objective_calls += 1
        return float(objective_calls)

    monkeypatch.setattr(baheri2025, "fixed_support_objective", fake_objective)

    result = baheri2025.run(
        measures=measures,
        fixed_support=support,
        mixing_matrix=mixing,
        rounds=2,
        inner_step_cap=0,
        inner_tolerance=None,
        epsilon=0.5,
        event_threshold=0.0,
        inner_objective_monitoring_round_limit=10,
    )

    assert result.communication["actual_inner_steps"] == 0
    assert result.communication["outer_event_directed_messages"] == 4
    assert result.communication["first_inner_step_directed_messages"] == 0
    assert result.communication["event_only_directed_messages"] == 4
    assert result.communication["inner_gossip_directed_messages"] == 0
    assert result.communication["directed_messages"] == 4
    assert result.trajectory["cumulative_directed_messages"] == [0, 2, 4]
    assert result.trajectory["cumulative_first_inner_step_directed_messages"] == [0, 0, 0]
    checkpoints = result.trajectory["communication_checkpoints"]
    assert checkpoints["schema"] == "baheri_post_gossip_objective_trace_v2"
    assert checkpoints["phases"] == ["initial"]
    assert checkpoints["event_only_objectives_recorded"] is False
    assert result.trajectory["objective_values"] == [1.0, 2.0, 3.0]
    assert result.computation["monitored_checkpoint_eval_count"] == 1
    assert result.computation["reused_formal_outer_eval_count"] == 1
    assert result.computation["additional_diagnostic_eval_count"] == 0
