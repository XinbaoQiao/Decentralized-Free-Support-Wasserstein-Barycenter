import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))


mountain_script = importlib.import_module("generate_continuous_mountain_barycenter")


def test_mountain_dataset_returns_continuous_density_grids():
    dataset = mountain_script.make_mountain_dataset(num_nodes=4, local_measure_size=64, grid_size=24, seed=42)

    assert dataset.scene == "single-peak"
    assert dataset.local_peak_parameters.shape == (4, 1, 5)
    assert len(dataset.local_measures) == 4
    assert len(dataset.local_densities) == 4
    assert dataset.grid_x.shape == (24, 24)
    assert dataset.grid_y.shape == (24, 24)
    for measure in dataset.local_measures:
        assert measure.support.shape == (64, 2)
        assert np.allclose(measure.weights, np.full(64, 1.0 / 64))
    for density in dataset.local_densities:
        assert density.shape == (24, 24)
        assert np.isfinite(density).all()
        assert 0.0 <= float(density.min()) <= float(density.max()) <= 1.0
    assert dataset.continuous_axis_measures is not None
    assert dataset.algorithm_measure_type == "exact_product_gaussian_1d_continuous_measures"
    assert "exact product gaussian1d" in dataset.description.lower()


def test_mountain_topology_curve_uses_raw_wb_objective_values():
    fig, ax = plt.subplots(figsize=(3, 2), dpi=50)
    simulation = SimpleNamespace(
        node_average_objective_history=np.asarray([0.70, 0.36, 0.24], dtype=np.float64),
        centralized_objective_history=np.asarray([0.70, 0.31, 0.22], dtype=np.float64),
        initial_true_measure_error=4.0,
        node_average_true_measure_error_history=np.asarray([4.0, 3.2, 2.7], dtype=np.float64),
        centralized_true_measure_error_history=np.asarray([4.0, 2.4, 2.0], dtype=np.float64),
        objective_history=np.asarray([0.36, 0.24], dtype=np.float64),
    )

    mountain_script._draw_topology_objective_curve(
        ax,
        simulation=simulation,
        completed_rounds=2,
    )

    assert ax.get_title(loc="left") == "C  WB Objective"
    assert ax.get_ylabel() == "WB Objective"
    decentralized_line = next(line for line in ax.get_lines() if line.get_label() == "Decentralized WB")
    centralized_line = next(line for line in ax.get_lines() if line.get_label() == "Centralized WB")
    assert np.allclose(decentralized_line.get_ydata(), simulation.node_average_objective_history)
    assert np.allclose(centralized_line.get_ydata(), simulation.centralized_objective_history)
    assert ax.get_legend().get_texts()[0].get_fontsize() >= 12
    plt.close(fig)


def test_continuous_default_uses_six_gossip_steps():
    assert mountain_script.DEFAULT_GOSSIP_STEPS == 6


def test_continuous_default_uses_six_clients():
    assert mountain_script.DEFAULT_NUM_NODES == 6


def test_single_peak_simulation_uses_exact_continuous_measures(monkeypatch):
    import decentralized_wb.interpolate as interpolate_module
    import decentralized_wb.metrics as metrics_module

    def fail_discrete_ot(*_args, **_kwargs):
        raise AssertionError("single-peak continuous GMM should not call discrete OT")

    monkeypatch.setattr(interpolate_module, "compute_ot_plan", fail_discrete_ot)
    monkeypatch.setattr(metrics_module, "compute_ot_plan", fail_discrete_ot)
    dataset = mountain_script.make_mountain_dataset(num_nodes=4, local_measure_size=32, grid_size=18, seed=42)
    simulation = mountain_script.run_continuous_mountain_simulation(
        dataset,
        num_support=14,
        rounds=2,
        gossip_steps=2,
        seed=42,
        centralized_rounds=2,
    )

    assert simulation.uses_core_runner is True
    assert simulation.initial_supports.shape == (4, 14, 2)
    assert np.allclose(simulation.initial_supports, simulation.initial_supports[0][None, :, :])
    assert len(simulation.rounds) == 2
    assert np.isfinite(simulation.true_measure_error_history).all()


def test_single_peak_centralized_reference_uses_pot_free_support(monkeypatch):
    calls: list[int] = []
    original = mountain_script.ot.lp.free_support_barycenter

    def wrapped_free_support(*args, **kwargs):
        calls.append(int(kwargs.get("numItermax", -1)))
        return original(*args, **kwargs)

    monkeypatch.setattr(mountain_script.ot.lp, "free_support_barycenter", wrapped_free_support)
    dataset = mountain_script.make_mountain_dataset(
        num_nodes=3,
        local_measure_size=24,
        grid_size=18,
        seed=42,
        scene="single-peak",
    )

    simulation = mountain_script.run_continuous_mountain_simulation(
        dataset,
        num_support=10,
        rounds=2,
        gossip_steps=1,
        seed=42,
        centralized_rounds=3,
        solver="sinkhorn",
        sinkhorn_reg=0.08,
    )

    assert calls == [1, 1, 1]
    assert simulation.reference_support.shape == (10, 2)
    assert simulation.centralized_support_history.shape == (3, 10, 2)


def test_single_peak_initialization_is_shared_corner_peak():
    dataset = mountain_script.make_mountain_dataset(num_nodes=4, local_measure_size=32, grid_size=18, seed=42)
    simulation = mountain_script.run_continuous_mountain_simulation(
        dataset,
        num_support=36,
        rounds=1,
        gossip_steps=1,
        seed=42,
        centralized_rounds=1,
    )

    initial = np.asarray(simulation.initial_supports, dtype=np.float64)
    assert np.allclose(initial, initial[0][None, :, :])
    centroid = initial[0].mean(axis=0)
    spread = initial[0].std(axis=0)
    assert np.all(centroid < np.asarray([-1.15, -1.15]))
    assert np.all(spread < np.asarray([0.12, 0.12]))


def test_density_from_peaks_is_normalized_analytic_surface():
    dataset = mountain_script.make_mountain_dataset(num_nodes=3, local_measure_size=32, grid_size=20, seed=42)
    peaks = mountain_script.make_initial_mountain_peaks(seed=42)
    density = mountain_script.density_from_peaks(peaks, dataset.grid_x, dataset.grid_y)

    assert density.shape == (20, 20)
    assert np.isfinite(density).all()
    assert np.isclose(float(density.max()), 1.0)


def test_density_from_supports_renders_continuous_surface():
    dataset = mountain_script.make_mountain_dataset(num_nodes=3, local_measure_size=32, grid_size=20, seed=42)
    support = dataset.local_measures[0].support[:12]
    density = mountain_script.density_from_supports(support, dataset.grid_x, dataset.grid_y, bandwidth=0.22)

    assert density.shape == (20, 20)
    assert np.isfinite(density).all()
    assert np.isclose(float(density.max()), 1.0)


def test_mountain_simulation_uses_core_runner_and_caches_ordered_supports():
    dataset = mountain_script.make_mountain_dataset(num_nodes=4, local_measure_size=48, grid_size=20, seed=42)
    cache = mountain_script.run_continuous_mountain_simulation(
        dataset,
        num_support=12,
        rounds=2,
        gossip_steps=1,
        seed=42,
        solver="emd",
        centralized_rounds=2,
    )

    assert cache.uses_core_runner is True
    assert cache.initial_supports.shape == (4, 12, 2)
    assert len(cache.rounds) == 2
    assert cache.rounds[-1].consensus_support.shape == (12, 2)
    assert cache.reference_support.shape == (12, 2)
    assert np.isfinite(cache.objective_history).all()
    assert cache.true_measure_error_history.shape == (3,)
    assert cache.centralized_true_measure_error_history.shape == (3,)
    assert cache.true_measure_error_history[0] == cache.initial_true_measure_error
    assert cache.centralized_true_measure_error_history[0] == cache.initial_true_measure_error
    assert np.isfinite(cache.true_measure_error_history).all()
    assert cache.initial_true_measure_error > 0.0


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
            "--skip-topology-animations",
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
    assert metrics["rendered_as"] == "continuous_3d_kde_surface_from_algorithm_supports"
    assert metrics["objective_name"] == "wb_objective"
    assert metrics["curve_metric"] == "wb_objective"
    assert metrics["curve_y_axis"] == "WB Objective"
    assert metrics["uses_core_runner"] is True
    assert metrics["algorithm_measure_type"] == "exact_product_gaussian_1d_continuous_measures"
    assert metrics["centralized_reference_method"].startswith("POT ot.lp.free_support_barycenter")
    assert metrics["discrete_particle_rendering"] is False
    assert metrics["dimension"] == 2
    assert metrics["true_measure_density_error_history"]
    assert metrics["normalized_true_measure_density_gap"]
    assert "rho_true" in metrics["true_measure_definition"]
    assert metrics["outputs"]["animation_gif"] is None
    assert metrics["outputs"]["topology_gallery"] is None
    assert metrics["outputs"]["topology_animations"] == {}
    assert metrics["config"]["num_support"] == 16
    assert metrics["config"]["local_measure_size"] == 48
    assert metrics["shared_initialization_max_deviation"] == 0.0


def test_mountain_cli_writes_topology_animations(tmp_path):
    output_dir = tmp_path / "mountains_topology"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_continuous_mountain_barycenter.py",
            "--output-dir",
            str(output_dir),
            "--num-nodes",
            "5",
            "--rounds",
            "1",
            "--gossip-steps",
            "1",
            "--num-support",
            "10",
            "--local-measure-size",
            "24",
            "--centralized-rounds",
            "1",
            "--grid-size",
            "18",
            "--solver",
            "emd",
            "--skip-animation",
            "--dpi",
            "28",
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
    topology_dir = output_dir / "topology_animations"
    assert (topology_dir / "topology_gallery.png").is_file()
    assert (topology_dir / "ring.gif").is_file()
    assert (topology_dir / "grid.gif").is_file()
    with Image.open(topology_dir / "ring.gif") as image:
        assert image.n_frames >= 3
        assert image.size[0] > image.size[1]
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["outputs"]["topology_gallery"].endswith("topology_animations/topology_gallery.png")
    assert len(metrics["outputs"]["topology_animations"]) == 6
    assert metrics["config"]["topology_animation_num_nodes"] == mountain_script.DEFAULT_TOPOLOGY_NUM_NODES
    assert metrics["config"]["topology_animation_grid_size"] == mountain_script.DEFAULT_TOPOLOGY_GRID_SIZE
    assert metrics["topology_animation_metric"] == "wb_objective"
    assert metrics["topology_animation_y_axis"] == "WB Objective"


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
            "--skip-topology-animations",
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
