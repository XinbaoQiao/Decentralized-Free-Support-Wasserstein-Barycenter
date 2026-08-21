import numpy as np

from decentralized_wb.gossip import dense_A_power_gossip, gossip_message_passing
from decentralized_wb.graph import build_graph_topology
from decentralized_wb.mixing import build_mixing_matrix


def test_message_passing_matches_dense_power_for_sparse_graph():
    rng = np.random.default_rng(123)
    Y = rng.normal(size=(5, 3, 2))
    A = build_mixing_matrix(build_graph_topology(5, "ring"))

    message = gossip_message_passing(Y, A, L=3)
    dense = dense_A_power_gossip(Y, A, L=3)

    assert np.allclose(message, dense, atol=1e-10)


def test_message_passing_uses_only_neighbor_weights_each_round():
    Y = np.zeros((4, 1, 1), dtype=np.float64)
    Y[2, 0, 0] = 10.0
    A = build_mixing_matrix(build_graph_topology(4, "ring"))

    one_round_result = gossip_message_passing(Y, A, L=1)
    assert isinstance(one_round_result, np.ndarray)
    one_round = one_round_result

    assert one_round[0, 0, 0] == 0.0
    assert one_round[1, 0, 0] > 0.0
    assert one_round[2, 0, 0] > 0.0
    assert one_round[3, 0, 0] > 0.0


def test_fully_connected_uniform_one_round_reaches_consensus():
    rng = np.random.default_rng(11)
    Y = rng.normal(size=(4, 2, 3))
    A = build_mixing_matrix(build_graph_topology(4, "fully_connected"))

    result = gossip_message_passing(Y, A, L=1)
    expected = np.broadcast_to(Y.mean(axis=0, keepdims=True), Y.shape)

    assert np.allclose(result, expected, atol=1e-12)


def test_large_sparse_backend_matches_ordered_message_passing_to_twelve_digits():
    num_nodes = 128
    rng = np.random.default_rng(17)
    values = rng.normal(size=(num_nodes, 5, 2))
    mixing = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    for node in range(num_nodes):
        mixing[node, node] = 0.5
        mixing[node, (node - 1) % num_nodes] = 0.25
        mixing[node, (node + 1) % num_nodes] = 0.25

    expected = np.zeros_like(values)
    for node in range(num_nodes):
        for neighbor in np.flatnonzero(mixing[node] > 0.0):
            expected[node] += float(mixing[node, neighbor]) * values[int(neighbor)]

    actual = gossip_message_passing(values, mixing, 1)
    assert np.allclose(actual, expected, atol=1e-12, rtol=1e-12)
