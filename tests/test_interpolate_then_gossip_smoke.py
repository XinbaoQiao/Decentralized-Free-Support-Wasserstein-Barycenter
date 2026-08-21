import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.runner import InterpolateThenGossipRunner


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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


def test_runner_variant_selects_gossip_then_interpolate_order():
    measures = [
        DiscreteMeasure(support=np.array([[0.0]]), weights=np.array([1.0])),
        DiscreteMeasure(support=np.array([[10.0]]), weights=np.array([1.0])),
    ]
    initial_support = np.array([[3.0]], dtype=np.float64)
    uniform_mixing = np.full((2, 2), 0.5, dtype=np.float64)

    interpolate_then_gossip = InterpolateThenGossipRunner(
        measures=measures,
        initial_support=initial_support,
        mixing_matrix=uniform_mixing,
        gossip_steps=1,
        rounds=1,
        eta=1.0,
        algorithm_variant="interpolate_then_gossip",
    ).run()
    gossip_then_interpolate = InterpolateThenGossipRunner(
        measures=measures,
        initial_support=initial_support,
        mixing_matrix=uniform_mixing,
        gossip_steps=1,
        rounds=1,
        eta=1.0,
        algorithm_variant="gossip_then_interpolate",
    ).run()

    assert interpolate_then_gossip.history[0].algorithm_variant == "interpolate_then_gossip"
    assert gossip_then_interpolate.history[0].algorithm_variant == "gossip_then_interpolate"
    assert gossip_then_interpolate.history[0].communication_payload_shape == (1, 1)
    assert np.allclose(interpolate_then_gossip.history[0].next_supports[:, 0, 0], np.array([5.0, 5.0]))
    assert np.allclose(gossip_then_interpolate.history[0].next_supports[:, 0, 0], np.array([0.0, 10.0]))


def test_runner_rejects_unknown_algorithm_variant():
    with pytest.raises(ValueError, match="algorithm_variant"):
        InterpolateThenGossipRunner(
            measures=_toy_measures(K=2),
            initial_support=np.zeros((2, 2), dtype=np.float64),
            mixing_matrix=np.full((2, 2), 0.5, dtype=np.float64),
            gossip_steps=1,
            rounds=1,
            algorithm_variant="unknown_variant",
        )


def test_run_script_accepts_algorithm_variant_from_config(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
seed: 3407
num_nodes: 2
dimension: 1
num_support: 1
local_measure_size: 4
rounds: 1

algorithm:
  variant: gossip_then_interpolate

eta:
  schedule: constant
  value: 1.0

support_init:
  method: random

graph:
  topology: fully_connected
  grid_shape: null
  edge_prob: null

mixing:
  method: metropolis
  gossip_steps: 1

ot:
  solver: emd
  sinkhorn_reg: 0.01
""",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, "scripts/run_interpolate_then_gossip.py", "--config", str(config_path)],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["config"]["algorithm_variant"] == "gossip_then_interpolate"
    assert payload["graph_diagnostics"]["num_edges"] == 1
    assert payload["graph_diagnostics"]["mean_degree"] == 1.0
    assert payload["round_metrics"][0]["algorithm_variant"] == "gossip_then_interpolate"


def test_run_script_accepts_continuous_measure_family_from_config(tmp_path):
    config_path = tmp_path / "continuous_config.yaml"
    config_path.write_text(
        """
seed: 3407
num_nodes: 3
dimension: 1
num_support: 2
local_measure_size: 4
rounds: 1

measure:
  family: exponential_1d

algorithm:
  variant: interpolate_then_gossip

eta:
  schedule: constant
  value: 0.5

support_init:
  method: random

graph:
  topology: fully_connected
  grid_shape: null
  edge_prob: null

mixing:
  method: metropolis
  gossip_steps: 1

ot:
  solver: emd
  sinkhorn_reg: 0.01
""",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, "scripts/run_interpolate_then_gossip.py", "--config", str(config_path)],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["config"]["measure_family"] == "exponential_1d"
    assert np.isfinite(payload["round_metrics"][0]["estimated_global_barycenter_objective"])


def test_large_graph_config_runs_and_reports_graph_scale():
    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_interpolate_then_gossip.py",
            "--config",
            "configs/large_graph_mnist_style.yaml",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["config"]["num_nodes"] == 64
    assert payload["config"]["ot_solver"] == "emd"
    assert payload["mixing_diagnostics"]["is_connected"] is True
    assert payload["graph_diagnostics"]["num_edges"] >= 63
    assert payload["graph_diagnostics"]["max_degree"] < 63
    assert len(payload["round_metrics"]) == 20
