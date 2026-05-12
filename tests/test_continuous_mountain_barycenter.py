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


mountain_script = importlib.import_module("generate_continuous_mountain_barycenter")


def test_mountain_dataset_returns_continuous_density_grids():
    dataset = mountain_script.make_mountain_dataset(num_nodes=4, local_measure_size=64, grid_size=24, seed=42)

    assert dataset.scene == "single-peak"
    assert dataset.local_peak_parameters.shape == (4, 1, 5)
    assert len(dataset.local_densities) == 4
    assert dataset.grid_x.shape == (24, 24)
    assert dataset.grid_y.shape == (24, 24)
    for density in dataset.local_densities:
        assert density.shape == (24, 24)
        assert np.isfinite(density).all()
        assert 0.0 <= float(density.min()) <= float(density.max()) <= 1.0
    assert "single-gaussian" in dataset.description.lower()


def test_density_from_peaks_is_normalized_analytic_surface():
    dataset = mountain_script.make_mountain_dataset(num_nodes=3, local_measure_size=32, grid_size=20, seed=42)
    peaks = mountain_script.make_initial_mountain_peaks(seed=42)
    density = mountain_script.density_from_peaks(peaks, dataset.grid_x, dataset.grid_y)

    assert density.shape == (20, 20)
    assert np.isfinite(density).all()
    assert np.isclose(float(density.max()), 1.0)


def test_mountain_simulation_caches_ordered_peak_parameters():
    dataset = mountain_script.make_mountain_dataset(num_nodes=4, local_measure_size=48, grid_size=20, seed=42)
    cache = mountain_script.run_continuous_mountain_simulation(
        dataset,
        rounds=2,
        gossip_steps=1,
        seed=42,
    )

    assert cache.initial_peaks.shape == (4, 1, 5)
    assert len(cache.rounds) == 2
    assert cache.rounds[-1].consensus_peaks.shape == (1, 5)
    assert np.isfinite(cache.objective_history).all()


def test_single_peak_reference_center_is_average_local_center():
    dataset = mountain_script.make_mountain_dataset(num_nodes=5, grid_size=20, seed=42)
    reference = mountain_script.centralized_peak_reference(dataset.local_peak_parameters)

    assert reference.shape == (1, 5)
    assert np.allclose(reference[0, :2], dataset.local_peak_parameters[:, 0, :2].mean(axis=0))
    assert np.allclose(reference[0, :2], [0.0, 0.0])


def test_mountain_cli_smoke_writes_pngs_and_metrics(tmp_path):
    output_dir = tmp_path / "mountains"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_continuous_mountain_barycenter.py",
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
            "--grid-size",
            "24",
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
    assert (output_dir / "local_mountain_distributions.png").is_file()
    assert (output_dir / "mountain_barycenter_final.png").is_file()
    assert (output_dir / "metrics.json").is_file()
    assert not (output_dir / "continuous_mountain_barycenter.gif").exists()
    with Image.open(output_dir / "mountain_barycenter_final.png") as image:
        assert image.size[0] > image.size[1]
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["concept"] == "continuous_mountain_barycenter"
    assert metrics["scene"] == "single-peak"
    assert metrics["rendered_as"] == "analytic_continuous_3d_density_surface"
    assert metrics["objective_name"] == "ordered_diagonal_gaussian_w2_objective"
    assert metrics["discrete_particle_rendering"] is False
    assert metrics["dimension"] == 2
    assert metrics["outputs"]["animation_gif"] is None
    assert metrics["config"]["unused_compatibility_options"]["num_support"] == 16


def test_mountain_cli_writes_small_animation(tmp_path):
    output_dir = tmp_path / "mountains_animation"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_continuous_mountain_barycenter.py",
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
            "--grid-size",
            "18",
            "--solver",
            "emd",
            "--dpi",
            "34",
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
    gif_path = output_dir / "continuous_mountain_barycenter.gif"
    assert gif_path.is_file()
    with Image.open(gif_path) as image:
        assert image.n_frames >= 4
        assert image.size[0] > image.size[1]
