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


shape_script = importlib.import_module("generate_shape_space_barycenter")


def test_shape_space_dataset_returns_partial_chair_measures():
    dataset = shape_script.make_shape_space_dataset(num_nodes=4, local_measure_size=64, seed=42)

    assert dataset.object_name == "chair"
    assert len(dataset.measures) == 4
    assert all(measure.support.shape == (64, 3) for measure in dataset.measures)
    assert all(np.isfinite(measure.support).all() for measure in dataset.measures)
    assert not np.allclose(dataset.measures[0].support, dataset.measures[1].support)
    assert "partial chair" in dataset.description.lower()


def test_shape_space_simulation_caches_3d_supports():
    dataset = shape_script.make_shape_space_dataset(num_nodes=4, local_measure_size=48, seed=42)
    cache = shape_script.run_shape_space_simulation(
        dataset,
        num_support=16,
        rounds=2,
        gossip_steps=1,
        seed=42,
        solver="emd",
    )

    assert cache.initial_supports.shape == (4, 16, 3)
    assert len(cache.rounds) == 2
    assert cache.rounds[-1].consensus_support.shape == (16, 3)
    assert np.isfinite(cache.estimated_consensus_objectives).all()


def test_shape_space_cli_smoke_writes_pngs_and_metrics(tmp_path):
    output_dir = tmp_path / "shape_space"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_shape_space_barycenter.py",
            "--output-dir",
            str(output_dir),
            "--num-nodes",
            "4",
            "--num-support",
            "16",
            "--local-measure-size",
            "48",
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
            "45",
            "--seed",
            "42",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert (output_dir / "barycenter_filmstrip.png").is_file()
    assert (output_dir / "critical_supports.png").is_file()
    assert (output_dir / "metrics.json").is_file()
    assert not (output_dir / "decentralized_shape_barycenter.gif").exists()
    with Image.open(output_dir / "barycenter_filmstrip.png") as image:
        assert image.size[0] > image.size[1]
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["concept"] == "shape_space_pointcloud_barycenter"
    assert metrics["object"] == "chair"
    assert metrics["dimension"] == 3
    assert metrics["outputs"]["animation_gif"] is None


def test_shape_space_cli_writes_small_animation(tmp_path):
    output_dir = tmp_path / "shape_space_animation"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_shape_space_barycenter.py",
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
            "35",
            "--fps",
            "3",
            "--final-orbit-frames",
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
    gif_path = output_dir / "decentralized_shape_barycenter.gif"
    assert gif_path.is_file()
    with Image.open(gif_path) as image:
        assert image.n_frames >= 4
        assert image.size[0] > image.size[1]
