from __future__ import annotations

import numpy as np


from decentralized_wb.least_squares_dro import (
    LeastSquaresDROConfig,
    generate_seed_data,
    ieee_augmented_ring_mixing,
    shared_wdro_initial_state,
    solve_cooperative_dro,
    validation_loss,
)


def quick_config() -> LeastSquaresDROConfig:
    return LeastSquaresDROConfig(
        agent_count=4,
        samples_per_agent=6,
        validation_samples=80,
        cooperative_max_iterations=3,
        wdro_max_iterations=5,
        min_iterations=2,
    )


def test_seed_data_shapes_and_determinism() -> None:
    config = quick_config()
    first = generate_seed_data(config, 13)
    second = generate_seed_data(config, 13)
    assert first.agent_features.shape == (4, 6, 4)
    assert first.agent_targets.shape == (4, 6)
    assert first.validation_features.shape == (80, 4)
    assert np.array_equal(first.agent_features, second.agent_features)
    assert np.array_equal(first.validation_targets, second.validation_targets)
    assert np.all(np.isfinite(first.agent_targets))


def test_augmented_ring_is_self_loop_row_normalized_not_forced_double() -> None:
    mixing = ieee_augmented_ring_mixing(10)
    assert np.all(np.diag(mixing) > 0.0)
    assert np.allclose(mixing.sum(axis=1), 1.0)
    assert not np.allclose(mixing.sum(axis=0), 1.0)
    assert mixing[0, 3] > 0.0 and mixing[3, 0] > 0.0


def test_cooperative_node_losses_come_from_terminal_node_states() -> None:
    config = quick_config()
    data = generate_seed_data(config, 5)
    result = solve_cooperative_dro(data, config, 5)
    direct = np.asarray(
        [
            validation_loss(
                decision, data.validation_features, data.validation_targets
            )
            for decision in result.x_values
        ]
    )
    mean_oracle_repeated = np.full(
        config.agent_count,
        validation_loss(
            result.mean_decision,
            data.validation_features,
            data.validation_targets,
        ),
    )
    assert np.allclose(result.node_losses, direct)
    assert not np.allclose(result.node_losses, mean_oracle_repeated)
    assert result.x_values.shape == (4, 5)
    assert result.lambda_values.shape == (4,)
    assert np.isfinite(result.consensus_error)


def test_cooperative_uses_per_seed_shared_initial_state() -> None:
    config = LeastSquaresDROConfig(
        agent_count=4,
        samples_per_agent=3,
        validation_samples=10,
        cooperative_max_iterations=0,
        min_iterations=0,
    )
    data = generate_seed_data(config, 23)
    expected_x, expected_lambda = shared_wdro_initial_state(config, 23)
    result = solve_cooperative_dro(data, config, 23)
    assert np.array_equal(
        result.x_values, np.repeat(expected_x[None, :], 4, axis=0)
    )
    assert np.array_equal(
        result.lambda_values, np.full(4, expected_lambda)
    )
    assert np.array_equal(result.mean_decision, expected_x)
    assert result.mean_lambda == expected_lambda
