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

    one_round = gossip_message_passing(Y, A, L=1)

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
