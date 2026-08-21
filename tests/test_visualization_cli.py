import subprocess
import sys
from pathlib import Path
import json

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

import animate_shape_barycenter as shape_viz_script


def test_animation_script_help_exposes_demo_options():
    result = subprocess.run(
        [sys.executable, "scripts/animate_shape_barycenter.py", "--help"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "point-cloud" in result.stdout
    assert "ring-parts" in result.stdout
    assert "target-parts" in result.stdout
    assert "flower-parts" in result.stdout
    assert "fully-connected" in result.stdout
    assert "directed-ring" in result.stdout
    assert "exponential" in result.stdout
    assert "random-geometric" in result.stdout
    assert "--include-pixel-average" in result.stdout
    assert "--show-local-data" in result.stdout
    assert "--hide-local-data" in result.stdout
    assert "--dpi" in result.stdout
    assert "network consensus barycenter estimate" in result.stdout
    assert "Defaults to 16 for part-based shapes" in result.stdout


def test_shape_topology_curve_uses_raw_wb_objective_labels():
    fig, ax = plt.subplots(figsize=(3, 2), dpi=50)
    objectives = np.asarray([0.42, 0.31, 0.27], dtype=np.float64)
    centralized = np.asarray([0.42, 0.29, 0.24], dtype=np.float64)

    shape_viz_script._draw_objective_curve(
        ax,
        objectives,
        title="C  WB Objective",
        completed_rounds=2,
        centralized_objectives=centralized,
    )

    assert ax.get_title(loc="left") == "C  WB Objective"
    assert ax.get_ylabel() == "WB Objective"
    decentralized_line = next(line for line in ax.get_lines() if line.get_label() == "Decentralized WB")
    centralized_line = next(line for line in ax.get_lines() if line.get_label() == "Centralized WB")
    assert np.allclose(decentralized_line.get_ydata(), objectives)
    assert np.allclose(centralized_line.get_ydata(), centralized)
    assert ax.get_legend().get_texts()[0].get_fontsize() >= 12
    plt.close(fig)


def test_shape_topology_curve_can_show_best_so_far_objective():
    fig, ax = plt.subplots(figsize=(3, 2), dpi=50)
    objectives = np.asarray([0.42, 0.31, 0.34, 0.27], dtype=np.float64)

    shape_viz_script._draw_objective_curve(
        ax,
        objectives,
        title="C  WB Objective",
        completed_rounds=3,
        centralized_objectives=np.asarray([], dtype=np.float64),
        show_best_so_far=True,
    )

    decentralized_line = next(line for line in ax.get_lines() if line.get_label() == "Decentralized WB")
    assert np.allclose(decentralized_line.get_ydata(), np.minimum.accumulate(objectives))
    plt.close(fig)


def test_topology_comparison_reuses_primary_ordered_initialization():
    dataset = shape_viz_script.make_shape_dataset(
        shape="ring-parts",
        num_nodes=4,
        local_measure_size=12,
        seed=42,
        image_size=24,
        bandwidth=0.12,
    )
    primary_initial = np.linspace(-0.7, 0.7, 16, dtype=np.float64).reshape(8, 2)
    primary_adjacency = shape_viz_script._comparison_adjacency(
        "ring",
        4,
        seed=42,
        grid_shape=(2, 2),
        shortcut_count=None,
        geometric_radius=None,
    )
    primary_cache = shape_viz_script.run_cached_interpolate_then_gossip(
        measures=dataset.measures,
        adjacency=primary_adjacency,
        num_support=8,
        seed=42,
        rounds=1,
        gossip_steps=1,
        eta=0.5,
        solver="sinkhorn",
        sinkhorn_reg=0.2,
        initial_support=primary_initial,
        topology="ring",
    )

    caches = shape_viz_script._build_topology_simulation_caches(
        dataset_measures=dataset.measures,
        primary_topology="ring",
        primary_cache=primary_cache,
        num_nodes=4,
        num_support=8,
        seed=42,
        grid_shape=(2, 2),
        shortcut_count=None,
        geometric_radius=None,
        rounds=1,
        gossip_steps=1,
        eta=0.5,
        solver="sinkhorn",
        sinkhorn_reg=0.2,
    )

    reference = primary_cache.initial_supports
    assert set(caches) == set(shape_viz_script.TOPOLOGY_ORDER)
    for cache in caches.values():
        assert np.allclose(cache.initial_supports, reference)


def test_animation_script_writes_local_data_reference(tmp_path):
    output_dir = tmp_path / "demo"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/animate_shape_barycenter.py",
            "--shape",
            "ring-parts",
            "--num-nodes",
            "6",
            "--num-support",
            "8",
            "--local-measure-size",
            "12",
            "--rounds",
            "1",
            "--gossip-steps",
            "1",
            "--image-size",
            "24",
            "--dpi",
            "40",
            "--skip-mp4",
            "--skip-main-animation",
            "--output-dir",
            str(output_dir),
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert not (output_dir / "decentralized_barycenter_ring-parts.gif").exists()
    local_data_dir = output_dir / "local_data"
    assert local_data_dir.is_dir()
    assert (local_data_dir / "local_data_montage.png").is_file()
    assert (local_data_dir / "client_00.png").is_file()
    assert not (output_dir / "topologies").exists()
    assert (output_dir / "topology_animations" / "topology_gallery.png").is_file()
    assert (output_dir / "topology_animations" / "fully-connected.gif").is_file()
    assert (output_dir / "topology_animations" / "random-geometric.gif").is_file()
    assert not (output_dir / "topology_animations" / "directed-ring.gif").exists()
    assert not (output_dir / "fancy_wasserstein" / "barycentric_grid.gif").exists()
    assert not (output_dir / "fancy_wasserstein" / "displacement_morph.gif").exists()
    assert (output_dir / "fancy_wasserstein" / "free_support_particles.gif").is_file()
    assert not (output_dir / "timeline").exists()
    assert not (output_dir / "trajectory").exists()
    with Image.open(output_dir / "topology_animations" / "ring.gif") as image:
        assert image.n_frames >= 5
        assert image.info["duration"] >= 2000
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["outputs"]["topology_gallery"].endswith("topology_animations/topology_gallery.png")
    assert len(metrics["outputs"]["topology_animations"]) == 6
    assert metrics["topology_animation_metric"] == "wb_objective"
    assert metrics["topology_animation_metric_solver"] == "emd"
    assert metrics["topology_animation_y_axis"] == "WB Objective"
    assert metrics["centralized_reference_ot_objectives"]
    assert "directed-ring" not in metrics["outputs"]["topology_animations"]
    assert "barycentric_grid" not in metrics["outputs"]["fancy_wasserstein"]
    assert "displacement_morph" not in metrics["outputs"]["fancy_wasserstein"]
    assert metrics["outputs"]["fancy_wasserstein"]["free_support_particles"].endswith("free_support_particles.gif")
    assert "consensus_timeline" not in metrics["outputs"]
    assert "support_trajectories" not in metrics["outputs"]
    assert len(metrics["estimated_consensus_barycenter_objectives"]) == 2
