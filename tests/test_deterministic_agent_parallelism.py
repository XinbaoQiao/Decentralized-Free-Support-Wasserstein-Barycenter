from __future__ import annotations

import threading

import numpy as np
import pytest

from decentralized_wb.agent_parallel import ordered_agent_map
from decentralized_wb.baselines.common import fixed_support_objective, mix_rows, prepare_mixing_operator
from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.fixed_support import (
    DvurechenskiiAPDSGDFixedSupportRunner,
    FixedSupportDecentralizedWBRunner,
    _prepare_laplacian_operator,
)
from decentralized_wb.metrics import GOSSIP_EQUIVALENCE_NOT_COMPUTED
from decentralized_wb.runner import InterpolateThenGossipRunner


EQUIVALENCE_ATOL = 1e-12
EQUIVALENCE_RTOL = 1e-12


def _toy_measures() -> list[DiscreteMeasure]:
    common_support = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    return [
        DiscreteMeasure(common_support, np.array([0.70, 0.10, 0.10, 0.10])),
        DiscreteMeasure(common_support, np.array([0.10, 0.70, 0.10, 0.10])),
        DiscreteMeasure(common_support, np.array([0.10, 0.10, 0.70, 0.10])),
        DiscreteMeasure(common_support, np.array([0.10, 0.10, 0.10, 0.70])),
    ]


def _assert_close(actual: np.ndarray | float, expected: np.ndarray | float) -> None:
    np.testing.assert_allclose(
        actual,
        expected,
        atol=EQUIVALENCE_ATOL,
        rtol=EQUIVALENCE_RTOL,
    )


def test_interpolate_runner_two_worker_two_rounds_matches_default_serial() -> None:
    measures = _toy_measures()
    initial_support = np.array([[0.20, 0.25], [0.75, 0.20], [0.35, 0.80]], dtype=np.float64)
    mixing = np.full((4, 4), 0.25, dtype=np.float64)
    common = {
        "measures": measures,
        "initial_support": initial_support,
        "mixing_matrix": mixing,
        "gossip_steps": 1,
        "rounds": 2,
        "eta": 0.6,
        "solver": "emd",
    }

    serial = InterpolateThenGossipRunner(**common).run()
    threaded = InterpolateThenGossipRunner(**common, num_workers=2).run()

    assert threaded.final_state.round_idx == serial.final_state.round_idx == 2
    _assert_close(threaded.final_state.supports, serial.final_state.supports)
    _assert_close(threaded.final_state.weights, serial.final_state.weights)
    for threaded_round, serial_round in zip(threaded.history, serial.history, strict=True):
        _assert_close(threaded_round.interpolated_supports, serial_round.interpolated_supports)
        _assert_close(threaded_round.next_supports, serial_round.next_supports)
        assert threaded_round.metrics.keys() == serial_round.metrics.keys()
        for metric_name in serial_round.metrics:
            _assert_close(threaded_round.metrics[metric_name], serial_round.metrics[metric_name])


def test_fixed_support_runner_two_worker_two_rounds_matches_default_serial() -> None:
    measures = _toy_measures()
    fixed_support = measures[0].support
    mixing = np.full((4, 4), 0.25, dtype=np.float64)
    common = {
        "measures": measures,
        "fixed_support": fixed_support,
        "mixing_matrix": mixing,
        "gossip_steps": 1,
        "rounds": 2,
        "step_size": 0.2,
        "require_emd_dual": True,
    }

    serial = FixedSupportDecentralizedWBRunner(**common).run()
    threaded = FixedSupportDecentralizedWBRunner(**common, num_workers=2).run()

    assert threaded.final_state.round_idx == serial.final_state.round_idx == 2
    _assert_close(threaded.final_state.weights, serial.final_state.weights)
    _assert_close(threaded.consensus_weights, serial.consensus_weights)
    for threaded_round, serial_round in zip(threaded.history, serial.history, strict=True):
        _assert_close(threaded_round.local_weights, serial_round.local_weights)
        _assert_close(threaded_round.next_weights, serial_round.next_weights)
        assert threaded_round.gradient_sources == serial_round.gradient_sources
        for metric_name in serial_round.metrics:
            if metric_name.endswith("_seconds"):
                continue
            _assert_close(threaded_round.metrics[metric_name], serial_round.metrics[metric_name])


def test_fixed_support_objective_two_workers_matches_serial_and_pins_pot_threads(monkeypatch) -> None:
    import decentralized_wb.metrics as metrics_module

    calls: list[int | str] = []
    calls_lock = threading.Lock()

    def fake_plan(support, weights, measure, **kwargs):
        with calls_lock:
            calls.append(kwargs["num_threads"])
        return np.outer(weights, measure.weights)

    monkeypatch.setattr(metrics_module, "compute_ot_plan", fake_plan)
    measures = _toy_measures()
    support = measures[0].support
    weights = np.full(support.shape[0], 1.0 / support.shape[0], dtype=np.float64)

    serial = fixed_support_objective(support, weights, measures)
    threaded = fixed_support_objective(support, weights, measures, num_workers=2)

    _assert_close(threaded, serial)
    assert calls == [1] * (2 * len(measures))


def test_ordered_agent_map_preserves_index_order_and_propagates_exceptions() -> None:
    release_first = threading.Event()

    def out_of_order(item: int) -> int:
        if item == 0:
            assert release_first.wait(timeout=2.0)
        else:
            release_first.set()
        return item

    assert ordered_agent_map(out_of_order, [0, 1], num_workers=2) == [0, 1]

    def fail_on_second(item: int) -> int:
        if item == 1:
            raise RuntimeError("agent 1 failed")
        return item

    with pytest.raises(RuntimeError, match="agent 1 failed"):
        ordered_agent_map(fail_on_second, range(3), num_workers=2)


def test_parallel_fixed_support_rejects_nested_pot_threads() -> None:
    measures = _toy_measures()
    with pytest.raises(ValueError, match="emd_num_threads=1"):
        FixedSupportDecentralizedWBRunner(
            measures=measures,
            fixed_support=measures[0].support,
            mixing_matrix=np.full((4, 4), 0.25, dtype=np.float64),
            gossip_steps=1,
            rounds=1,
            emd_num_threads=2,
            num_workers=2,
        )


def test_runner_propagates_parallel_local_interpolation_failure_without_advancing_state(monkeypatch) -> None:
    import decentralized_wb.runner as runner_module

    original = runner_module.interpolate_support
    measures = _toy_measures()

    def fail_for_one_measure(support, measure, weights, eta, **kwargs):
        if measure is measures[1]:
            raise RuntimeError("local interpolation failed")
        return original(support, measure, weights, eta, **kwargs)

    monkeypatch.setattr(runner_module, "interpolate_support", fail_for_one_measure)
    initial_support = np.array([[0.25, 0.25], [0.75, 0.75]], dtype=np.float64)
    runner = InterpolateThenGossipRunner(
        measures=measures,
        initial_support=initial_support,
        mixing_matrix=np.full((4, 4), 0.25, dtype=np.float64),
        gossip_steps=1,
        rounds=1,
        num_workers=2,
    )

    with pytest.raises(RuntimeError, match="local interpolation failed"):
        runner.step()

    assert runner.state.round_idx == 0
    _assert_close(runner.state.supports, np.repeat(initial_support[None, :, :], 4, axis=0))


def test_interpolate_runner_without_history_has_identical_final_state() -> None:
    measures = _toy_measures()
    initial_support = np.array([[0.20, 0.25], [0.75, 0.20], [0.35, 0.80]], dtype=np.float64)
    common = {
        "measures": measures,
        "initial_support": initial_support,
        "mixing_matrix": np.full((4, 4), 0.25, dtype=np.float64),
        "gossip_steps": 1,
        "rounds": 2,
        "eta": 0.6,
        "num_workers": 2,
    }

    retained = InterpolateThenGossipRunner(**common).run()
    compact = InterpolateThenGossipRunner(**common).run(retain_history=False)

    assert len(retained.history) == 2
    assert compact.history == []
    assert compact.final_state.round_idx == retained.final_state.round_idx
    _assert_close(compact.final_state.supports, retained.final_state.supports)
    _assert_close(compact.final_state.weights, retained.final_state.weights)


def test_fixed_support_runner_without_history_has_identical_final_state() -> None:
    measures = _toy_measures()
    common = {
        "measures": measures,
        "fixed_support": measures[0].support,
        "mixing_matrix": np.full((4, 4), 0.25, dtype=np.float64),
        "gossip_steps": 1,
        "rounds": 2,
        "step_size": 0.2,
        "num_workers": 2,
    }

    retained = FixedSupportDecentralizedWBRunner(**common).run()
    compact = FixedSupportDecentralizedWBRunner(**common).run(retain_history=False)

    assert len(retained.history) == 2
    assert compact.history == []
    assert compact.final_state.round_idx == retained.final_state.round_idx
    _assert_close(compact.final_state.weights, retained.final_state.weights)
    _assert_close(compact.consensus_weights, retained.consensus_weights)


def test_runner_can_skip_dense_gossip_equivalence_without_changing_state(monkeypatch) -> None:
    import decentralized_wb.metrics as metrics_module

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("dense gossip equivalence must be skipped")

    monkeypatch.setattr(metrics_module, "gossip_equivalence_error", fail_if_called)
    measures = _toy_measures()
    runner = InterpolateThenGossipRunner(
        measures=measures,
        initial_support=np.array([[0.25, 0.25], [0.75, 0.75]], dtype=np.float64),
        mixing_matrix=np.full((4, 4), 0.25, dtype=np.float64),
        gossip_steps=1,
        rounds=1,
        num_workers=2,
        compute_gossip_equivalence=False,
    )

    result = runner.run()

    assert result.final_state.round_idx == 1
    assert result.history[0].metrics["gossip_equivalence_error"] == GOSSIP_EQUIVALENCE_NOT_COMPUTED
    assert result.history[0].metrics["gossip_equivalence_computed"] == 0.0
    assert np.all(np.isfinite(result.final_state.supports))


def test_large_baseline_sparse_mixing_matches_dense_reduction_to_twelve_digits() -> None:
    from scipy import sparse

    num_nodes = 128
    mixing = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    indices = np.arange(num_nodes)
    mixing[indices, indices] = 0.5
    mixing[indices, (indices - 1) % num_nodes] = 0.25
    mixing[indices, (indices + 1) % num_nodes] = 0.25
    values = np.random.default_rng(3407).normal(size=(num_nodes, 5))

    dense = np.array(values, dtype=np.float64, copy=True)
    for _ in range(3):
        dense = mixing @ dense
    operator = prepare_mixing_operator(mixing)
    threaded_scale = mix_rows(values, operator, 3)

    assert sparse.isspmatrix_csr(operator)
    _assert_close(threaded_scale, dense)
    assert np.array_equal(threaded_scale, mix_rows(values, operator, 3))


def test_large_dvurechenskii_laplacian_operator_matches_dense_without_touching_rng() -> None:
    import copy

    from scipy import sparse

    num_nodes = 128
    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    indices = np.arange(num_nodes)
    adjacency[indices, (indices - 1) % num_nodes] = 1.0
    adjacency[indices, (indices + 1) % num_nodes] = 1.0
    base_measure = _toy_measures()[0]
    runner = DvurechenskiiAPDSGDFixedSupportRunner(
        measures=[base_measure] * num_nodes,
        fixed_support=base_measure.support,
        adjacency_matrix=adjacency,
        rounds=1,
        gamma=0.2,
        batch_size=1,
        seed=3407,
    )
    gradients = np.random.default_rng(3408).normal(size=(num_nodes, base_measure.size))

    assert sparse.isspmatrix_csr(runner._laplacian_operator)
    _assert_close(runner._laplacian_operator @ gradients, runner.laplacian @ gradients)
    dense_runner = copy.deepcopy(runner)
    dense_runner._laplacian_operator = dense_runner.laplacian

    sparse_round = runner.step()
    dense_round = dense_runner.step()

    _assert_close(sparse_round.local_weights, dense_round.local_weights)
    _assert_close(sparse_round.next_weights, dense_round.next_weights)
    assert np.array_equal(runner.rng.random(8), dense_runner.rng.random(8))


def test_dvurechenskii_1024_laplacian_operator_matches_serial_dense_to_twelve_digits() -> None:
    from scipy import sparse

    num_nodes = 1024
    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    indices = np.arange(num_nodes)
    adjacency[indices, (indices - 1) % num_nodes] = 1.0
    adjacency[indices, (indices + 1) % num_nodes] = 1.0
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    gradients = np.random.default_rng(3407).normal(size=(num_nodes, 8))

    operator = _prepare_laplacian_operator(laplacian)
    sparse_result = np.asarray(operator @ gradients, dtype=np.float64)
    dense_result = laplacian @ gradients

    assert sparse.isspmatrix_csr(operator)
    _assert_close(sparse_result, dense_result)
    assert np.array_equal(sparse_result, np.asarray(operator @ gradients, dtype=np.float64))
