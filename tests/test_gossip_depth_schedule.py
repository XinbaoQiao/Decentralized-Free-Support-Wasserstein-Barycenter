from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from decentralized_wb.distributions import DiscreteMeasure
from decentralized_wb.runner import InterpolateThenGossipRunner, build_gossip_steps_schedule


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _toy_measures() -> list[DiscreteMeasure]:
    return [
        DiscreteMeasure(support=np.array([[0.0], [1.0]]), weights=np.array([0.5, 0.5])),
        DiscreteMeasure(support=np.array([[2.0], [3.0]]), weights=np.array([0.5, 0.5])),
    ]


def test_log_squared_schedule_uses_zero_based_round_and_natural_log():
    schedule = build_gossip_steps_schedule("log_squared", fixed_steps=3)
    assert [schedule(index) for index in range(6)] == [1, 2, 2, 3, 4, 4]


def test_runner_records_actual_depth_from_schedule():
    runner = InterpolateThenGossipRunner.from_config(
        measures=_toy_measures(),
        num_support=2,
        dimension=1,
        seed=3407,
        topology="ring",
        gossip_steps=3,
        gossip_steps_schedule=build_gossip_steps_schedule("log_squared", fixed_steps=3),
        rounds=4,
        eta=0.5,
        num_workers=1,
    )
    result = runner.run()
    assert [item.gossip_steps for item in result.history] == [1, 2, 2, 3]
    assert all(np.isfinite(item.metrics["consensus_residual"]) for item in result.history)


def test_theory_cli_writes_per_round_structured_outputs(tmp_path):
    base_config = tmp_path / "base.yaml"
    base_config.write_text(
        """
seed: 3407
output_dir: outputs/unused
measure_setting:
  mode: kroshnin_2019_truncated_gaussians
  source: test
  reference: test
  paper_url: test
  num_measures: 2
  dimension: 2
  domain: {low: [0.0, 0.0], high: [1.0, 1.0]}
  local_support_size_train: 3
  local_support_size_eval: 3
  data_seed: 3407
  train_sample_seed: 3408
  eval_sample_seed: 3409
fixed_support:
  grid_shape: [2, 2]
graph:
  topology: ring
  grid_shape: null
  edge_prob: null
  geometric_radius: null
  seed: 3427
  mixing_method: metropolis
budget:
  rounds: 2
  gossip_steps: 3
  convergence: {enabled: false}
baselines:
  ours_decentralized_free_support_itg:
    enabled: true
    num_atoms: 4
    eta: 0.5
    solver: emd
    algorithm_variant: interpolate_then_gossip
    initialization: {method: fixed_support_grid, jitter: 0.0}
evaluation: {objective_solver: emd, sinkhorn_reg: 0.05}
execution:
  num_workers: 1
  ot_num_threads: 1
  method_schedule: sequential
  ordered_agent_reduction: true
  compute_gossip_equivalence: false
""",
        encoding="utf-8",
    )
    theory_config = tmp_path / "theory.yaml"
    theory_config.write_text(
        f"""
base_config: {base_config}
output_dir: {tmp_path / 'result'}
seeds: [3407]
variants:
  - name: fixed
    schedule: constant
    gossip_steps: 3
  - name: increasing
    schedule: log_squared
    gossip_steps: 3
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_increasing_gossip_depth_experiment.py",
            "--config",
            str(theory_config),
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    manifest = PROJECT_ROOT / payload["manifest"]
    assert json.loads(manifest.read_text(encoding="utf-8"))["status"] == "completed"
    output_dir = tmp_path / "result"
    for variant, expected_depths in (("fixed", [3, 3]), ("increasing", [1, 2])):
        csv_path = output_dir / "runs" / variant / "seed_3407" / "per_round.csv"
        jsonl_path = output_dir / "runs" / variant / "seed_3407" / "per_round.jsonl"
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert [int(row["gossip_depth"]) for row in rows] == expected_depths
        assert int(rows[-1]["cumulative_communication_bytes"]) > 0
        assert len(jsonl_path.read_text(encoding="utf-8").splitlines()) == 2


def test_theory_cli_can_select_a_fully_connected_variant(tmp_path):
    base_config = tmp_path / "base.yaml"
    base_config.write_text(
        """
seed: 3407
measure_setting:
  mode: kroshnin_2019_truncated_gaussians
  source: test
  reference: test
  paper_url: test
  num_measures: 2
  dimension: 2
  domain: {low: [0.0, 0.0], high: [1.0, 1.0]}
  local_support_size_train: 3
  local_support_size_eval: 3
  data_seed: 3407
  train_sample_seed: 3408
  eval_sample_seed: 3409
fixed_support: {grid_shape: [2, 2]}
graph:
  topology: ring
  grid_shape: null
  edge_prob: null
  geometric_radius: null
  seed: 3427
  mixing_method: metropolis
budget: {rounds: 1, gossip_steps: 3}
baselines:
  ours_decentralized_free_support_itg:
    enabled: true
    num_atoms: 4
    eta: 0.5
    solver: emd
    algorithm_variant: interpolate_then_gossip
    initialization: {method: fixed_support_grid, jitter: 0.0}
evaluation: {objective_solver: emd, sinkhorn_reg: 0.05}
execution: {num_workers: 1, ot_num_threads: 1, method_schedule: sequential, ordered_agent_reduction: true, compute_gossip_equivalence: false}
""",
        encoding="utf-8",
    )
    theory_config = tmp_path / "theory.yaml"
    theory_config.write_text(
        f"""
base_config: {base_config}
output_dir: {tmp_path / 'result'}
seeds: [3407]
variants:
  - name: fully_connected_s3
    topology: fully_connected
    schedule: constant
    gossip_steps: 3
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_increasing_gossip_depth_experiment.py",
            "--config",
            str(theory_config),
            "--variant",
            "fully_connected_s3",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(
        (tmp_path / "result" / "runs" / "fully_connected_s3" / "seed_3407" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["variant"]["topology"] == "fully_connected"
    assert summary["graph"]["topology"] == "fully_connected"
