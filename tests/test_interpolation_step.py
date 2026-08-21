import numpy as np
import pytest

import decentralized_wb.ot_solver as ot_solver
from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.initialization import initialize_support
from decentralized_wb.interpolate import barycentric_projection, interpolate_support
from decentralized_wb.ot_solver import compute_ot_plan, get_ot_solver_audit, reset_ot_solver_audit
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
        return (
            np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64),
            {"err": [1.0], "niter": 999},
        )

    monkeypatch.setattr(ot_solver.ot, "sinkhorn", fake_sinkhorn)
    reset_ot_solver_audit()
    plan = compute_ot_plan(support, weights, measure, solver="sinkhorn", marginal_tol=1e-8)
    audit = get_ot_solver_audit()

    assert np.allclose(plan.sum(axis=0), measure.weights, atol=1e-10)
    assert np.allclose(plan.sum(axis=1), weights, atol=1e-10)
    assert audit["solver_requested"] == {"emd": 0, "sinkhorn": 1}
    assert audit["effective_solver"] == {"emd": 1, "sinkhorn": 0}
    assert audit["effective_solver_status"] == "emd"
    assert audit["sinkhorn_not_converged"] == 1
    assert audit["emd_fallbacks"] == 1
    assert audit["iterations"]["total"] == 1000


def test_strict_sinkhorn_invalid_marginals_fail_before_emd_fallback(monkeypatch):
    measure = DiscreteMeasure(
        support=np.array([[0.0], [2.0]]),
        weights=np.array([0.5, 0.5]),
    )

    def fake_sinkhorn(*_args, **_kwargs):
        return np.array([[1.0, 0.0], [0.0, 0.0]]), {"err": [1.0], "niter": 4}

    def forbidden_emd(*_args, **_kwargs):
        raise AssertionError("strict Sinkhorn must not invoke EMD")

    monkeypatch.setattr(ot_solver.ot, "sinkhorn", fake_sinkhorn)
    monkeypatch.setattr(ot_solver.ot, "emd", forbidden_emd)
    reset_ot_solver_audit()

    with pytest.raises(FloatingPointError, match="fallback is disabled"):
        compute_ot_plan(
            measure.support,
            measure.weights,
            measure,
            solver="sinkhorn",
            audit_scope="update_local_ot",
            allow_emd_fallback=False,
        )

    scope = get_ot_solver_audit()["scopes"]["update_local_ot"]
    assert scope["solver_requested"] == {"emd": 0, "sinkhorn": 1}
    assert scope["effective_solver"] == {"emd": 0, "sinkhorn": 0}
    assert scope["fallback_count"] == 0


def test_valid_sinkhorn_plan_records_frozen_numeric_contract_without_fallback():
    measure = DiscreteMeasure(
        support=np.array([[0.0], [2.0]]),
        weights=np.array([0.5, 0.5]),
    )
    support = np.array([[0.0], [2.0]])
    weights = np.array([0.5, 0.5])

    reset_ot_solver_audit()
    plan = compute_ot_plan(support, weights, measure, solver="sinkhorn", sinkhorn_reg=0.1)
    audit = get_ot_solver_audit()

    assert plan.dtype == np.float64
    assert np.allclose(plan.sum(axis=0), measure.weights, atol=1e-10)
    assert audit["solver_requested"] == {"emd": 0, "sinkhorn": 1}
    assert audit["effective_solver"] == {"emd": 0, "sinkhorn": 1}
    assert audit["effective_solver_status"] == "sinkhorn"
    assert audit["sinkhorn_calls"] == 1
    assert audit["sinkhorn_converged"] == 1
    assert audit["sinkhorn_not_converged"] == 0
    assert audit["sinkhorn_iterations"]["count"] == 1
    assert audit["max_sinkhorn_final_error"] <= audit["numeric_contract"]["stopThr"]
    assert audit["emd_fallbacks"] == 0
    assert audit["numeric_contract"] == {
        "library": "POT",
        "method": "sinkhorn",
        "numItermax": 1000,
        "stopThr": 1e-9,
        "warn": True,
        "warmstart": None,
        "dtype": "float64",
        "cost_metric": "sqeuclidean",
        "cost_scaling": "none",
        "marginal_tol": 1e-6,
        "fallback_policy": "caller_controlled_allow_emd_fallback_default_true",
        "convergence_policy": "final_error_lt_stopThr_and_niter_lt_numItermax_minus_one",
        "iterations_semantics": "executed_iterations_equals_niter_plus_one",
    }


@pytest.mark.parametrize(
    ("final_error", "niter"),
    [
        (ot_solver.SINKHORN_STOP_THR, 0),
        (0.0, ot_solver.SINKHORN_NUM_ITER_MAX - 1),
    ],
)
def test_valid_marginals_without_strict_sinkhorn_convergence_raise_immediately(
    monkeypatch,
    final_error,
    niter,
):
    measure = DiscreteMeasure(
        support=np.array([[0.0], [2.0]]),
        weights=np.array([0.5, 0.5]),
    )
    valid_plan = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.float64)

    def fake_sinkhorn(*_args, **_kwargs):
        return valid_plan, {"err": [final_error], "niter": niter}

    monkeypatch.setattr(ot_solver.ot, "sinkhorn", fake_sinkhorn)
    reset_ot_solver_audit()

    with pytest.raises(FloatingPointError, match="frozen convergence contract"):
        compute_ot_plan(
            measure.support,
            measure.weights,
            measure,
            solver="sinkhorn",
            audit_scope="update_local_ot",
        )

    update_audit = get_ot_solver_audit()["scopes"]["update_local_ot"]
    assert update_audit["solver_requested"] == {"emd": 0, "sinkhorn": 1}
    assert update_audit["effective_solver"] == {"emd": 0, "sinkhorn": 0}
    assert update_audit["nonconverged_count"] == 1
    assert update_audit["iterations"]["total"] == niter + 1
