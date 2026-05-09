import numpy as np
import pytest

import decentralized_wb.ot_solver as ot_solver
from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.initialization import initialize_support
from decentralized_wb.interpolate import barycentric_projection, interpolate_support
from decentralized_wb.ot_solver import compute_ot_plan
from decentralized_wb.runner import InterpolateThenGossipRunner


def test_shared_random_initialization_is_deterministic_and_not_data_driven():
    z0 = initialize_support(seed=42, m=3, d=2)
    z1 = initialize_support(seed=42, m=3, d=2)
    z2 = initialize_support(seed=43, m=3, d=2)

    assert z0.shape == (3, 2)
    assert np.allclose(z0, z1)
    assert not np.allclose(z0, z2)


def test_single_support_projection_equals_weighted_local_mean():
    measure = DiscreteMeasure(
        support=np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]]),
        weights=np.array([0.25, 0.25, 0.50]),
    )
    support = np.array([[10.0, -2.0]])
    weights = np.array([1.0])

    plan = compute_ot_plan(support, weights, measure, solver="emd")
    projected = barycentric_projection(plan, measure.support, weights)

    assert np.allclose(plan.sum(axis=0), measure.weights, atol=1e-10)
    assert np.allclose(plan.sum(axis=1), weights, atol=1e-10)
    assert np.allclose(projected, np.array([[1.5, 1.0]]), atol=1e-10)


def test_interpolation_respects_eta_endpoints():
    measure = DiscreteMeasure(
        support=np.array([[0.0, 0.0], [2.0, 0.0]]),
        weights=np.array([0.5, 0.5]),
    )
    support = np.array([[1.0, 1.0]])
    weights = np.array([1.0])

    unchanged = interpolate_support(support, measure, weights, eta=0.0)
    projected = interpolate_support(support, measure, weights, eta=1.0)

    assert np.allclose(unchanged.interpolated_support, support)
    assert np.allclose(projected.interpolated_support, np.array([[1.0, 0.0]]))


def test_runner_initializes_all_nodes_from_same_support():
    measures = [
        DiscreteMeasure(np.array([[float(i), 0.0], [float(i), 1.0]]), np.array([0.5, 0.5]))
        for i in range(3)
    ]
    runner = InterpolateThenGossipRunner.from_config(
        measures=measures,
        num_support=2,
        dimension=2,
        seed=99,
        topology="fully_connected",
        gossip_steps=1,
        rounds=1,
        eta=0.5,
    )

    assert runner.state.supports.shape == (3, 2, 2)
    assert np.allclose(runner.state.supports[0], runner.state.supports[1])
    assert np.allclose(runner.state.supports[0], runner.state.supports[2])


def test_invalid_eta_fails_clearly():
    measure = DiscreteMeasure(np.array([[0.0]]), np.array([1.0]))
    with pytest.raises(ValueError, match="eta"):
        interpolate_support(np.array([[0.0]]), measure, np.array([1.0]), eta=1.5)


def test_sinkhorn_plan_with_bad_marginals_falls_back_to_emd(monkeypatch):
    measure = DiscreteMeasure(
        support=np.array([[0.0], [2.0]]),
        weights=np.array([0.5, 0.5]),
    )
    support = np.array([[0.0], [2.0]])
    weights = np.array([0.5, 0.5])

    def fake_sinkhorn(*_args, **_kwargs):
        return np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)

    monkeypatch.setattr(ot_solver.ot, "sinkhorn", fake_sinkhorn)
    plan = compute_ot_plan(support, weights, measure, solver="sinkhorn", marginal_tol=1e-8)

    assert np.allclose(plan.sum(axis=0), measure.weights, atol=1e-10)
    assert np.allclose(plan.sum(axis=1), weights, atol=1e-10)
