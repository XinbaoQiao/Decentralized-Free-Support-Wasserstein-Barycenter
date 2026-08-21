import numpy as np
import pytest

from decentralized_wb.baselines import zhang2023
from decentralized_wb.distributions import DiscreteMeasure


def _problem():
    fixed_support = np.array([[0.0], [1.0], [2.0]], dtype=np.float64)
    measures = [
        DiscreteMeasure(np.array([[0.0], [0.5]]), np.array([0.8, 0.2])),
        DiscreteMeasure(np.array([[0.75], [1.25]]), np.array([0.4, 0.6])),
        DiscreteMeasure(np.array([[1.5], [2.0]]), np.array([0.3, 0.7])),
    ]
    adjacency = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    return measures, fixed_support, adjacency


def _run(**overrides):
    measures, fixed_support, adjacency = _problem()
    arguments = {
        "measures": measures,
        "fixed_support": fixed_support,
        "adjacency_matrix": adjacency,
        "rounds": 3,
        "regularization": 0.2,
        "step_size": 0.03,
        "batch_size": 4,
        "seed": 17,
    }
    arguments.update(overrides)
    return zhang2023.run(**arguments)


def test_a2dwb_is_seed_deterministic_and_auditable():
    first = _run()
    second = _run()

    assert np.array_equal(first.support, second.support)
    assert np.array_equal(first.weights, second.weights)
    first_algorithmic_trajectory = dict(first.trajectory)
    second_algorithmic_trajectory = dict(second.trajectory)
    first_algorithmic_trajectory.pop("cumulative_runtime_seconds")
    second_algorithmic_trajectory.pop("cumulative_runtime_seconds")
    assert first_algorithmic_trajectory == second_algorithmic_trajectory
    assert first.communication == second.communication
    assert first.computation == second.computation
    assert first.extra == second.extra
    assert first.extra["claim_tier"] == "controlled-baseline"
    assert first.extra["paper_exact_promotion_status"] == "blocked_no_official_code_or_complete_settings"
    assert first.extra["metric_name"] == "exact_emd_wb_objective"
    assert first.extra["display_round_semantics"] == "random_permutation_sweep_of_all_nodes"
    assert first.extra["readout_type"] == "offline_network_mean"
    assert first.extra["centralized_at_evaluation"] is True
    assert first.extra["paper_id"] == "2304.11653"
    assert first.extra["paper_version"] == "v1"
    assert first.extra["regularization_beta"] == 0.2
    assert first.extra["step_size_gamma"] == 0.03
    assert first.extra["theta_initialization"] == "inverse_num_nodes"
    assert "complete local row" in first.extra["laplacian_gradient_resolution"]
    assert "offline exact EMD" in first.extra["evaluation_protocol"]
    assert first.extra["activation_orders"] == []
    assert first.extra["activation_trace"] == []
    assert first.extra["activation_trace_total"] == 9
    assert len(first.extra["activation_order_summaries"]) == 3
    state_audit = first.extra["state_audit"]
    assert state_audit["strict_simplex_normalization"] is True
    assert state_audit["raw_state_nonfinite_count"] == 0
    assert state_audit["simplex_fallback_count"] == 0
    assert len(state_audit["checkpoints"]) == 4
    assert state_audit["max_simplex_sum_error"] <= 1e-12
    assert state_audit["min_primal_weight"] >= 0.0


def test_extended_precision_audit_protocol_fields_and_limits_are_complete():
    result = _run()
    state_audit = result.extra["state_audit"]
    checkpoint_fields = {
        "max_centered_normwise_condition_proxy",
        "max_expression_relative_error",
        "max_softmax_input_reconstruction_error",
        "max_primal_weight_l1_reconstruction_error",
        "max_cancellation_ratio",
    }

    assert result.extra["numerical_audit_protocol"] == zhang2023.NUMERICAL_AUDIT_PROTOCOL
    assert state_audit["protocol"] == zhang2023.NUMERICAL_AUDIT_PROTOCOL
    assert state_audit["reference_precision"]["dtype"] == "longdouble"
    assert state_audit["reference_precision"]["bits"] > np.finfo(np.float64).nmant + 1
    assert state_audit["reference_precision"]["eps"] == float(np.finfo(np.longdouble).eps)
    assert state_audit["float64_unit_roundoff"] == zhang2023.FLOAT64_UNIT_ROUNDOFF
    assert state_audit["dual_reconstruction_gamma3"] == zhang2023.DUAL_RECONSTRUCTION_GAMMA3
    assert state_audit["limits"] == {
        "max_expression_relative_error": zhang2023.MAX_EXPRESSION_RELATIVE_ERROR,
        "max_softmax_input_reconstruction_error": (
            zhang2023.MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
        ),
        "max_primal_weight_l1_reconstruction_error": (
            zhang2023.MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
        ),
    }
    assert all(checkpoint_fields <= checkpoint.keys() for checkpoint in state_audit["checkpoints"])
    for field in checkpoint_fields:
        assert state_audit[field] == max(
            checkpoint[field] for checkpoint in state_audit["checkpoints"]
        )
    assert state_audit["passes_numerical_audit"] is True
    assert state_audit["activation_summary"]["activation_count"] == 9
    assert (
        state_audit["activation_summary"][
            "max_primal_weight_l1_reconstruction_error"
        ]
        <= zhang2023.MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
    )
    assert state_audit["state_decomposition_condition_proxy"]["binding"] is False
    assert (
        state_audit["state_decomposition_condition_proxy"]["metric"]
        == "max_cancellation_ratio"
    )


def test_activation_primal_audit_detects_mismatch_when_dual_audit_passes(monkeypatch):
    original_stochastic_gradient = zhang2023._stochastic_gradient

    def mismatched_stochastic_gradient(*args, **kwargs):
        gradient, sampled_points = original_stochastic_gradient(*args, **kwargs)
        mismatched_gradient = np.array(gradient, dtype=np.float64, copy=True)
        mismatched_gradient[0] += 1.0e-4
        mismatched_gradient[1] -= 1.0e-4
        return mismatched_gradient, sampled_points

    monkeypatch.setattr(
        zhang2023,
        "_stochastic_gradient",
        mismatched_stochastic_gradient,
    )
    state_audit = _run(rounds=1).extra["state_audit"]
    activation_summary = state_audit["activation_summary"]

    assert (
        activation_summary["max_expression_relative_error"]
        <= zhang2023.MAX_EXPRESSION_RELATIVE_ERROR
    )
    assert (
        activation_summary["max_softmax_input_reconstruction_error"]
        <= zhang2023.MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
    )
    assert (
        activation_summary["max_primal_weight_l1_reconstruction_error"]
        > zhang2023.MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
    )
    assert (
        state_audit["max_primal_weight_l1_reconstruction_error"]
        == activation_summary["max_primal_weight_l1_reconstruction_error"]
    )
    assert state_audit["passes_numerical_audit"] is False


def test_legacy_elementwise_ratio_is_nonbinding_when_direct_error_passes():
    u = np.array([1.0], dtype=np.float64)
    v = np.array([-1.0 + 2.0**-40], dtype=np.float64)

    audit, reference = zhang2023._extended_precision_dual_audit(
        u,
        v,
        1.0,
        0.2,
    )

    assert audit["max_cancellation_ratio"] > 1.0e8
    assert audit["max_expression_relative_error"] <= (
        zhang2023.MAX_EXPRESSION_RELATIVE_ERROR
    )
    assert np.array_equal(reference, np.asarray(u, dtype=np.longdouble) + v)


def test_softmax_input_reconstruction_error_is_gauge_centered():
    u = np.array([[1.0, -2.0, 4.0], [-3.0, 5.0, 2.0]], dtype=np.float64)
    v = np.array([[0.5, 1.5, -1.0], [2.0, -4.0, 1.0]], dtype=np.float64)
    theta = 0.25
    observed = u + theta**2 * v
    base, _ = zhang2023._extended_precision_dual_audit(
        u,
        v,
        theta,
        0.2,
        observed=observed,
    )
    gauge_shift = np.array([[8.0], [-16.0]], dtype=np.float64)
    shifted, _ = zhang2023._extended_precision_dual_audit(
        u + gauge_shift,
        v,
        theta,
        0.2,
        observed=observed + gauge_shift,
    )

    assert shifted["max_softmax_input_reconstruction_error"] == pytest.approx(
        base["max_softmax_input_reconstruction_error"],
        abs=1.0e-18,
    )


def test_numerical_audit_does_not_change_frozen_algorithm_output():
    result = _run()

    assert np.array_equal(
        result.weights,
        np.array(
            [0.317314142420662, 0.37290844312689514, 0.3097774144524429],
            dtype=np.float64,
        ),
    )
    assert result.trajectory["objective_values"] == [
        0.9003601923148649,
        0.8998437392664776,
        0.9043354100311808,
        0.9184096307275872,
    ]


def test_500_round_audit_has_round_zero_through_500_checkpoint_schema():
    result = _run(rounds=500, batch_size=1)
    state_audit = result.extra["state_audit"]
    checkpoints = state_audit["checkpoints"]
    extrema_fields = (
        "max_centered_normwise_condition_proxy",
        "max_expression_relative_error",
        "max_softmax_input_reconstruction_error",
        "max_primal_weight_l1_reconstruction_error",
        "max_cancellation_ratio",
    )

    assert len(checkpoints) == 501
    assert [checkpoint["round"] for checkpoint in checkpoints] == list(range(501))
    assert all(checkpoint.keys() == checkpoints[0].keys() for checkpoint in checkpoints)
    for field in extrema_fields:
        assert state_audit[field] == max(checkpoint[field] for checkpoint in checkpoints)


def test_each_round_is_one_permutation_sweep_with_exact_counts():
    result = _run(rounds=2, batch_size=5)

    assert result.trajectory["rounds"] == [0, 1, 2]
    assert result.trajectory["cumulative_node_activations"] == [0, 3, 6]
    assert result.trajectory["cumulative_broadcasts"] == [3, 6, 9]
    assert result.trajectory["cumulative_directed_messages"] == [4, 8, 12]
    assert result.trajectory["cumulative_stochastic_samples"] == [0, 15, 30]
    assert result.trajectory["cumulative_communication_scalars"] == [4 * 3, 8 * 3, 12 * 3]
    assert len(result.trajectory["cumulative_compute_cost_entries"]) == 3
    assert np.all(np.diff(result.trajectory["cumulative_compute_cost_entries"]) > 0)
    assert (
        result.trajectory["cumulative_compute_cost_entries"][-1]
        == result.computation["training_cost_entries"]
        + result.computation["objective_cost_entries"]
    )
    assert result.trajectory["weight_update_residual"][0] == 0.0
    assert len(result.trajectory["cumulative_runtime_seconds"]) == 3
    assert np.all(np.diff(result.trajectory["cumulative_runtime_seconds"]) >= 0.0)
    assert result.communication["node_activations"] == 6
    assert result.communication["initialization_broadcasts"] == 3
    assert result.communication["initialization_directed_messages"] == 4
    assert result.communication["initialization_communication_scalars"] == 4 * 3
    assert result.communication["initialization_communication_bytes"] == 4 * 3 * 8
    assert result.communication["broadcasts"] == 9
    assert result.communication["directed_messages"] == 12
    assert result.communication["communication_scalars"] == 12 * 3
    assert result.communication["communication_bytes"] == 12 * 3 * 8
    assert result.computation["stochastic_sample_count"] == 30
    assert result.extra["initial_cache_broadcasts_charged"] is True
    assert result.extra["initial_cache_messages_charged"] is True
    assert result.extra["initial_cache_active_broadcasts"] == 3
    assert result.extra["initial_cache_directed_messages"] == 4
    assert result.extra["initial_cache_communication_scalars"] == 4 * 3
    assert "positive off-diagonal adjacency entry" in result.extra["initial_cache_broadcast_model"]
    assert result.extra["activation_orders"] == []
    assert len(result.extra["activation_order_summaries"]) == 2
    assert all(len(summary["sha256"]) == 64 for summary in result.extra["activation_order_summaries"])


def test_fixed_support_and_all_primal_outputs_are_finite_simplex_values():
    measures, fixed_support, adjacency = _problem()
    original_support = fixed_support.copy()
    result = zhang2023.run(
        measures=measures,
        fixed_support=fixed_support,
        adjacency_matrix=adjacency,
        rounds=4,
        regularization=0.15,
        step_size=0.02,
        batch_size=3,
        seed=5,
    )

    assert np.array_equal(fixed_support, original_support)
    assert np.array_equal(result.support, original_support)
    assert np.all(np.isfinite(result.weights))
    assert np.all(result.weights >= 0.0)
    assert np.isclose(result.weights.sum(), 1.0)
    assert all(np.isfinite(result.trajectory["objective_values"]))
    assert all(np.isfinite(result.trajectory["consensus_residual"]))
    assert all(np.isfinite(result.trajectory["weight_update_residual"]))
    assert result.extra["support_fixed_error"] == 0.0


def test_native_round_zero_is_dual_zero_primal_not_prepended_uniform():
    result = _run(rounds=0)

    assert result.trajectory["rounds"] == [0]
    assert len(result.trajectory["objective_values"]) == 1
    assert len(result.trajectory["consensus_residual"]) == 1
    assert result.trajectory["weight_update_residual"] == [0.0]
    assert result.trajectory["cumulative_node_activations"] == [0]
    assert result.trajectory["cumulative_broadcasts"] == [3]
    assert result.trajectory["cumulative_directed_messages"] == [4]
    assert result.trajectory["cumulative_communication_scalars"] == [4 * 3]
    assert result.trajectory["cumulative_stochastic_samples"] == [0]
    assert result.extra["completed_rounds"] == 0
    assert result.communication["node_activations"] == 0
    assert result.communication["broadcasts"] == 3
    assert result.communication["directed_messages"] == 4
    assert result.communication["communication_scalars"] == 4 * 3
    assert not np.allclose(result.weights, np.full(3, 1.0 / 3.0))


@pytest.mark.parametrize(
    "adjacency, message",
    [
        (np.zeros((2, 2)), "shape"),
        (
            np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
            "symmetric",
        ),
        (
            np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
            "diagonal",
        ),
        (
            np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            "connected",
        ),
    ],
)
def test_graph_validation_rejects_invalid_adjacency(adjacency, message):
    with pytest.raises(ValueError, match=message):
        _run(adjacency_matrix=adjacency)


def test_stale_cache_versions_follow_sequential_broadcast_semantics():
    result = _run(rounds=2, batch_size=1, activation_trace_limit=6, retain_activation_orders=True)
    versions = [0, 0, 0]

    assert all(sorted(order) == [0, 1, 2] for order in result.extra["activation_orders"])
    for event in result.extra["activation_trace"]:
        node = event["node"]
        measures, _, adjacency = _problem()
        expected_neighbor_versions = {
            str(neighbor): versions[neighbor] for neighbor in np.flatnonzero(adjacency[node] > 0.0)
        }
        assert event["neighbor_cache_versions_used"] == expected_neighbor_versions
        assert event["self_gradient_version_before"] == versions[node]
        versions[node] += 1
        assert event["self_gradient_version_after"] == versions[node]

    assert versions == [2, 2, 2]
    assert result.extra["gradient_cache_shape"] == [3, 3]
    assert "most-recent broadcast gradient per source node" in result.extra["gradient_cache_semantics"]
    assert result.extra["staleness_summary"]["observation_count"] == 8
    assert result.extra["staleness_summary"]["max"] >= 0


def test_complete_local_laplacian_directions_match_dense_product_and_nullspace():
    adjacency = np.array(
        [
            [0.0, 2.0, 0.5],
            [2.0, 0.0, 1.0],
            [0.5, 1.0, 0.0],
        ]
    )
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    gradients = np.array([[0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
    neighbors = [np.flatnonzero(adjacency[node] > 0.0) for node in range(3)]

    local = np.stack(
        [
            zhang2023._local_laplacian_direction(
                laplacian,
                node,
                gradients[node],
                gradients,
                neighbors[node],
            )
            for node in range(3)
        ]
    )
    assert np.allclose(local, laplacian @ gradients)

    constant = np.full((3, 2), 0.5)
    nullspace_local = np.stack(
        [
            zhang2023._local_laplacian_direction(
                laplacian,
                node,
                constant[node],
                constant,
                neighbors[node],
            )
            for node in range(3)
        ]
    )
    assert np.allclose(nullspace_local, 0.0, atol=1e-15)


def test_activation_trace_is_bounded_and_reports_dropped_events():
    result = _run(rounds=3, activation_trace_limit=2)

    assert len(result.extra["activation_trace"]) == 2
    assert result.extra["activation_trace_limit"] == 2
    assert result.extra["activation_trace_total"] == 9
    assert result.extra["activation_trace_retained"] == 2
    assert result.extra["activation_trace_dropped"] == 7


def test_unsupported_schedule_and_non_emd_evaluation_are_rejected():
    with pytest.raises(ValueError, match="activation_schedule"):
        _run(activation_schedule="iid_with_replacement")
    with pytest.raises(ValueError, match="evaluation_solver"):
        _run(evaluation_solver="sinkhorn")
    with pytest.raises(ValueError, match="activation_trace_limit"):
        _run(activation_trace_limit=-1)


def test_nonfinite_internal_logits_fail_before_simplex_fallback_can_hide_them():
    with pytest.raises(FloatingPointError, match="logits contain non-finite"):
        zhang2023._softmax_columns(np.array([[0.0, np.nan], [1.0, 2.0]]))


def test_paper_notation_beta_gamma_aliases_are_explicit_and_effective():
    aliased = _run(beta=0.3, gamma=0.01)
    canonical = _run(regularization=0.3, step_size=0.01)

    assert np.array_equal(aliased.weights, canonical.weights)
    assert aliased.extra["beta"] == 0.3
    assert aliased.extra["gamma"] == 0.01


def test_existing_convergence_arguments_stop_after_a_complete_sweep():
    result = _run(
        rounds=10,
        convergence_tolerance=1e9,
        convergence_metric="successive_update_residual",
        convergence_patience=1,
        min_rounds=1,
    )

    assert result.extra["completed_rounds"] == 1
    assert result.extra["converged"] is True
    assert result.communication["node_activations"] == 3
    assert result.communication["broadcasts"] == 6
