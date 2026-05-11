import numpy as np
import pytest

from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.runner import InterpolateThenGossipRunner


def _toy_measures(K=4):
    measures = []
    for i in range(K):
        center = np.array([float(i), -0.5 * float(i)])
        support = np.vstack(
            [
                center + np.array([0.0, 0.0]),
                center + np.array([0.5, 0.0]),
                center + np.array([0.0, 0.5]),
                center + np.array([0.5, 0.5]),
            ]
        )
        measures.append(DiscreteMeasure(support=support, weights=np.full(4, 0.25)))
    return measures


def test_runner_smoke_produces_finite_diagnostics_and_local_communication_payloads():
    runner = InterpolateThenGossipRunner.from_config(
        measures=_toy_measures(),
        num_support=3,
        dimension=2,
        seed=3407,
        topology="ring",
        gossip_steps=2,
        rounds=3,
        eta=0.5,
    )

    result = runner.run()

    assert len(result.history) == 3
    for round_result in result.history:
        assert round_result.interpolated_supports.shape == (4, 3, 2)
        assert round_result.next_supports.shape == (4, 3, 2)
        assert round_result.communication_payload_shape == (3, 2)
        for value in round_result.metrics.values():
            assert np.isfinite(value)


def test_fully_connected_uniform_l1_has_zero_consensus_after_gossip():
    runner = InterpolateThenGossipRunner.from_config(
        measures=_toy_measures(),
        num_support=3,
        dimension=2,
        seed=3407,
        topology="fully_connected",
        gossip_steps=1,
        rounds=1,
        eta=0.5,
    )

    result = runner.run()
    consensus = result.history[-1].metrics["consensus_residual"]

    assert consensus < 1e-20


def test_runner_rejects_invalid_mixing_matrix():
    measures = _toy_measures(K=2)
    initial_support = np.zeros((2, 2), dtype=np.float64)

    bad_row = np.array([[0.8, 0.1], [0.5, 0.5]], dtype=np.float64)
    with pytest.raises(ValueError, match="row-stochastic"):
        InterpolateThenGossipRunner(
            measures=measures,
            initial_support=initial_support,
            mixing_matrix=bad_row,
            gossip_steps=1,
            rounds=1,
        )

    bad_column = np.array([[0.2, 0.8], [0.2, 0.8]], dtype=np.float64)
    with pytest.raises(ValueError, match="column-stochastic"):
        InterpolateThenGossipRunner(
            measures=measures,
            initial_support=initial_support,
            mixing_matrix=bad_column,
            gossip_steps=1,
            rounds=1,
        )

    negative = np.array([[1.1, -0.1], [-0.1, 1.1]], dtype=np.float64)
    with pytest.raises(ValueError, match="nonnegative"):
        InterpolateThenGossipRunner(
            measures=measures,
            initial_support=initial_support,
            mixing_matrix=negative,
            gossip_steps=1,
            rounds=1,
        )

    asymmetric_but_doubly_stochastic = np.array(
        [
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    runner = InterpolateThenGossipRunner(
        measures=_toy_measures(K=3),
        initial_support=np.zeros((2, 2), dtype=np.float64),
        mixing_matrix=asymmetric_but_doubly_stochastic,
        gossip_steps=1,
        rounds=1,
    )
    result = runner.run()
    assert len(result.history) == 1
