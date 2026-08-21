import numpy as np
import pytest

from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.fixed_support import (
    DvurechenskiiAPDSGDFixedSupportRunner,
    FixedSupportDecentralizedWBRunner,
    exponentiated_gradient_step,
)


def _toy_grid_measures():
    support = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    return [
        DiscreteMeasure(support=support, weights=np.array([0.70, 0.10, 0.10, 0.10])),
        DiscreteMeasure(support=support, weights=np.array([0.10, 0.70, 0.10, 0.10])),
        DiscreteMeasure(support=support, weights=np.array([0.10, 0.10, 0.70, 0.10])),
    ]


def test_exponentiated_gradient_step_preserves_simplex_and_moves_against_dual():
    weights = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    dual = np.array([2.0, 0.0, 0.0, -2.0], dtype=np.float64)

    updated = exponentiated_gradient_step(weights, dual, step_size=0.5)

    assert updated.shape == weights.shape
    assert np.all(updated >= 0.0)
    assert np.isclose(float(updated.sum()), 1.0)
    assert updated[0] < weights[0]
    assert updated[-1] > weights[-1]


def test_fixed_support_runner_uses_emd_dual_and_never_moves_support():
    fixed_support = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    fixed_support_before = fixed_support.copy()
    mixing = np.full((3, 3), 1.0 / 3.0, dtype=np.float64)
    runner = FixedSupportDecentralizedWBRunner(
        measures=_toy_grid_measures(),
        fixed_support=fixed_support,
        mixing_matrix=mixing,
        gossip_steps=1,
        rounds=2,
        step_size=0.2,
        require_emd_dual=True,
    )

    result = runner.run()

    assert np.allclose(fixed_support, fixed_support_before)
    assert np.allclose(result.fixed_support, fixed_support_before)
    assert result.final_state.weights.shape == (3, 4)
    assert np.all(result.final_state.weights >= 0.0)
    assert np.allclose(result.final_state.weights.sum(axis=1), np.ones(3))
    assert np.allclose(result.consensus_weights.sum(), 1.0)
    assert {source for item in result.history for source in item.gradient_sources} == {"emd_dual"}
    assert all(item.metrics["support_fixed_error"] == 0.0 for item in result.history)
    assert result.history[-1].communication_payload_shape == (4,)
    assert result.history[-1].metrics["emd_call_count"] == 3
    assert result.history[-1].metrics["ot_cost_matrix_entries"] == 3 * 4 * 4


def test_fixed_support_runner_fails_without_dual_in_paper_mode(monkeypatch):
    import decentralized_wb.ot_solver as ot_solver

    def fake_emd(a, b, *_args, **kwargs):
        plan = np.outer(a, b)
        if kwargs.get("log"):
            return plan, {"cost": 0.0}
        return plan

    monkeypatch.setattr(ot_solver.ot, "emd", fake_emd)
    runner = FixedSupportDecentralizedWBRunner(
        measures=_toy_grid_measures()[:1],
        fixed_support=_toy_grid_measures()[0].support,
        mixing_matrix=np.ones((1, 1), dtype=np.float64),
        gossip_steps=0,
        rounds=1,
        require_emd_dual=True,
    )

    with pytest.raises(RuntimeError, match="EMD dual"):
        runner.run()


def test_fixed_support_runner_debug_fallback_records_surrogate(monkeypatch):
    import decentralized_wb.ot_solver as ot_solver

    def fake_emd(a, b, *_args, **kwargs):
        plan = np.outer(a, b)
        if kwargs.get("log"):
            return plan, {"cost": 0.0}
        return plan

    monkeypatch.setattr(ot_solver.ot, "emd", fake_emd)
    runner = FixedSupportDecentralizedWBRunner(
        measures=_toy_grid_measures()[:1],
        fixed_support=_toy_grid_measures()[0].support,
        mixing_matrix=np.ones((1, 1), dtype=np.float64),
        gossip_steps=0,
        rounds=1,
        require_emd_dual=False,
        allow_debug_fallback=True,
    )

    result = runner.run()

    assert result.history[0].gradient_sources == ("row_cost_surrogate",)
    assert np.allclose(result.final_state.weights.sum(axis=1), np.ones(1))


def test_dvurechenskii_apdsgd_runner_preserves_fixed_support_and_uses_laplacian_exchange():
    fixed_support = _toy_grid_measures()[0].support.copy()
    adjacency = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    runner = DvurechenskiiAPDSGDFixedSupportRunner(
        measures=_toy_grid_measures(),
        fixed_support=fixed_support,
        adjacency_matrix=adjacency,
        rounds=3,
        gamma=0.2,
        batch_size=2,
        seed=11,
    )

    result = runner.run()

    assert np.allclose(result.fixed_support, fixed_support)
    assert result.final_state.weights.shape == (3, 4)
    assert np.all(result.final_state.weights >= 0.0)
    assert np.allclose(result.final_state.weights.sum(axis=1), np.ones(3))
    assert np.allclose(result.consensus_weights.sum(), 1.0)
    assert len(result.history) == 3
    assert result.history[-1].communication_payload_shape == (4,)
    assert result.history[-1].gradient_sources == ("entropic_stochastic_dual",) * 3
    assert result.history[-1].metrics["support_fixed_error"] == 0.0
    assert result.history[-1].metrics["num_directed_messages"] == 4
    assert result.history[-1].metrics["communication_scalars"] == 16
    assert result.history[-1].metrics["sample_count"] == 6
    assert result.history[-1].metrics["softmax_cost_entries"] == 24


def test_dvurechenskii_apdsgd_runner_softmax_oracle_favors_nearby_support():
    fixed_support = np.array([[0.0], [1.0], [2.0]], dtype=np.float64)
    measure = DiscreteMeasure(support=np.array([[0.0]], dtype=np.float64), weights=np.array([1.0]))
    runner = DvurechenskiiAPDSGDFixedSupportRunner(
        measures=[measure],
        fixed_support=fixed_support,
        adjacency_matrix=np.zeros((1, 1), dtype=np.float64),
        rounds=1,
        gamma=0.05,
        batch_size=1,
        seed=0,
    )

    result = runner.run()
    weights = result.final_state.weights[0]

    assert weights[0] > 0.99
    assert weights[1] < 0.01
    assert weights[2] < 1e-6
