import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))


vehicle_script = importlib.import_module("generate_vehicle_world_barycenter")


def test_vehicle_dataset_returns_partial_3d_measures():
    dataset = vehicle_script.make_vehicle_world_dataset(num_nodes=4, local_measure_size=64, seed=42)

    assert len(dataset.measures) == 4
    assert all(measure.support.shape == (64, 3) for measure in dataset.measures)
    assert all(measure.weights.shape == (64,) for measure in dataset.measures)
    assert all(np.isfinite(measure.support).all() for measure in dataset.measures)
    assert not np.allclose(dataset.measures[0].support, dataset.measures[1].support)
    assert "partial vehicle" in dataset.description.lower()


def test_vehicle_world_default_topology_is_exponential():
    assert vehicle_script.DEFAULT_TOPOLOGY == "exponential"


def test_vehicle_simulation_caches_true_3d_supports():
    dataset = vehicle_script.make_vehicle_world_dataset(num_nodes=4, local_measure_size=48, seed=42)

    cache, objective_values = vehicle_script.run_vehicle_world_simulation(
        dataset,
        num_support=16,
        rounds=2,
        gossip_steps=1,
        seed=42,
        solver="emd",
    )

    assert cache.initial_supports.shape == (4, 16, 3)
    assert len(cache.rounds) == 2
    assert objective_values.shape == (2,)
    assert np.isfinite(objective_values).all()
    for item in cache.rounds:
        assert item.before_local.shape == (4, 16, 3)
        assert item.after_local.shape == (4, 16, 3)
        assert item.after_gossip.shape == (4, 16, 3)
        assert item.consensus_support.shape == (16, 3)
        assert np.isfinite(item.consensus_support).all()


def test_centralized_reference_metrics_are_finite():
    dataset = vehicle_script.make_vehicle_world_dataset(num_nodes=4, local_measure_size=48, seed=42)
    cache, _ = vehicle_script.run_vehicle_world_simulation(
        dataset,
        num_support=16,
        rounds=2,
        gossip_steps=1,
        seed=42,
        solver="emd",
    )

    reference = vehicle_script.compute_centralized_vehicle_reference(
        dataset.measures,
        initial_support=cache.initial_supports[0],
        weights=cache.weights,
        rounds=2,
    )
    metrics = vehicle_script.compute_vehicle_world_metrics(cache, dataset.measures, reference, solver="emd")

    assert reference.support.shape == (16, 3)
    assert len(reference.history) == 3
    for key in [
        "final_decentralized_objective",
        "centralized_reference_objective",
        "normalized_objective_gap",
        "final_consensus_reference_distance",
    ]:
        assert key in metrics
        assert np.isfinite(metrics[key])
        assert metrics[key] >= 0.0


def test_vehicle_world_cli_smoke_writes_metrics_and_png(tmp_path):
    output_dir = tmp_path / "vehicle_world"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_vehicle_world_barycenter.py",
            "--output-dir",
            str(output_dir),
            "--num-nodes",
            "4",
            "--num-support",
            "16",
            "--local-measure-size",
            "64",
            "--rounds",
            "2",
            "--gossip-steps",
            "1",
            "--centralized-rounds",
            "2",
            "--solver",
            "emd",
            "--skip-animation",
            "--dpi",
            "50",
            "--seed",
            "42",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert (output_dir / "vehicle_world_final.png").is_file()
    assert (output_dir / "local_vehicle_observations.png").is_file()
    assert (output_dir / "metrics.json").is_file()
    assert not (output_dir / "vehicle_world_barycenter.gif").exists()

    with Image.open(output_dir / "vehicle_world_final.png") as image:
        assert image.size[0] > image.size[1]
    with Image.open(output_dir / "local_vehicle_observations.png") as image:
        assert image.size[0] > 0
        assert image.size[1] > 0

    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["concept"] == "vehicle_world_barycenter"
    assert metrics["dimension"] == 3
    assert metrics["num_nodes"] == 4
    assert metrics["num_support"] == 16
    assert metrics["outputs"]["final_png"].endswith("vehicle_world_final.png")
    assert metrics["outputs"]["local_observations_png"].endswith("local_vehicle_observations.png")
    assert metrics["outputs"]["animation_gif"] is None


def test_vehicle_world_cli_writes_small_animation(tmp_path):
    output_dir = tmp_path / "vehicle_world_animation"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_vehicle_world_barycenter.py",
            "--output-dir",
            str(output_dir),
            "--num-nodes",
            "4",
            "--num-support",
            "12",
            "--local-measure-size",
            "32",
            "--rounds",
            "1",
            "--gossip-steps",
            "1",
            "--centralized-rounds",
            "1",
            "--solver",
            "emd",
            "--dpi",
            "42",
            "--fps",
            "2",
            "--seed",
            "42",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    gif_path = output_dir / "vehicle_world_barycenter.gif"
    assert gif_path.is_file()
    with Image.open(gif_path) as image:
        assert image.n_frames >= 3
        assert image.size[0] > image.size[1]

    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["outputs"]["animation_gif"].endswith("vehicle_world_barycenter.gif")
