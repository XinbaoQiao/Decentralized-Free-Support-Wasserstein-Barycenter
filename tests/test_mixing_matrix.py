import numpy as np
import pytest

import decentralized_wb.mixing as mixing_module
from decentralized_wb.graph import build_graph_topology
from decentralized_wb.mixing import build_mixing_matrix, check_mixing_matrix


def test_metropolis_ring_is_doubly_stochastic_and_diagnostic_is_finite():
    adjacency = build_graph_topology(6, "ring")
    A = build_mixing_matrix(adjacency, method="metropolis")
    diagnostics = check_mixing_matrix(A, adjacency=adjacency)

    assert np.allclose(A.sum(axis=1), np.ones(6), atol=1e-10)
    assert np.allclose(A.sum(axis=0), np.ones(6), atol=1e-10)
    assert np.all(A >= 0.0)
    assert diagnostics["is_row_stochastic"]
    assert diagnostics["is_column_stochastic"]
    assert diagnostics["is_symmetric"]
    assert 0.0 <= diagnostics["spectral_gap"] <= 1.0
    assert 0.0 <= diagnostics["slem"] <= 1.0


def test_fully_connected_mixing_is_uniform_matrix():
    adjacency = build_graph_topology(5, "fully_connected")
    A = build_mixing_matrix(adjacency, method="metropolis")

    assert np.allclose(A, np.full((5, 5), 1.0 / 5.0), atol=1e-12)


def test_grid_requires_valid_shape_or_perfect_square():
    square = build_graph_topology(4, "grid")
    explicit = build_graph_topology(6, "grid", grid_shape=(2, 3))

    assert square.shape == (4, 4)
    assert explicit.shape == (6, 6)
    with pytest.raises(ValueError, match="perfect square|rows \\* cols"):
        build_graph_topology(6, "grid")
    with pytest.raises(ValueError, match="rows \\* cols"):
        build_graph_topology(5, "grid", grid_shape=(2, 3))


def test_random_connected_graph_is_symmetric_and_connected():
    adjacency = build_graph_topology(8, "random_connected", edge_prob=0.25, seed=7)
    A = build_mixing_matrix(adjacency)
    diagnostics = check_mixing_matrix(A, adjacency=adjacency)

    assert np.allclose(adjacency, adjacency.T)
    assert diagnostics["is_connected"]


def test_small_symmetric_diagnostics_keep_dense_solver(monkeypatch: pytest.MonkeyPatch):
    adjacency = build_graph_topology(6, "ring")
    mixing = build_mixing_matrix(adjacency)

    def fail_sparse_solver(*_args, **_kwargs):
        raise AssertionError("small symmetric diagnostics must retain the dense solver")

    monkeypatch.setattr(mixing_module, "eigsh", fail_sparse_solver)
    diagnostics = check_mixing_matrix(mixing, adjacency=adjacency)

    assert diagnostics["is_symmetric"]
    assert 0.0 <= diagnostics["slem"] <= 1.0


@pytest.mark.parametrize(
    ("topology", "edge_prob", "seed"),
    [
        ("ring", None, 0),
        ("random_connected", 0.05, 19),
    ],
)
def test_large_symmetric_spectral_diagnostics_match_dense_without_dense_solver(
    monkeypatch: pytest.MonkeyPatch,
    topology: str,
    edge_prob: float | None,
    seed: int,
):
    adjacency = build_graph_topology(128, topology, edge_prob=edge_prob, seed=seed)
    mixing = build_mixing_matrix(adjacency)
    dense_eigvals = np.linalg.eigvalsh(mixing)
    expected_slem = float(np.sort(np.abs(dense_eigvals))[::-1][1])

    def fail_dense_solver(*_args, **_kwargs):
        raise AssertionError("large symmetric diagnostics must not call np.linalg.eigvalsh")

    monkeypatch.setattr(np.linalg, "eigvalsh", fail_dense_solver)
    first = check_mixing_matrix(mixing, adjacency=adjacency)
    second = check_mixing_matrix(mixing, adjacency=adjacency)

    assert first["slem"] == pytest.approx(expected_slem, abs=1e-12, rel=1e-12)
    assert first["spectral_gap"] == pytest.approx(1.0 - expected_slem, abs=1e-12, rel=1e-12)
    assert second["slem"] == first["slem"]
