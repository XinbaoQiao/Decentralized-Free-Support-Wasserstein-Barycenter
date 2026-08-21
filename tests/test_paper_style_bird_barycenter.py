import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))


bird_script = importlib.import_module("generate_paper_style_bird_barycenter")


def test_bird_dataset_fallback_returns_colored_measures():
    dataset = bird_script.make_bird_dataset(num_clients=2, seed=42)

    assert len(dataset.measures) == 2
    assert dataset.source == "procedural_bird_fallback"
    assert dataset.dimension == 2
    assert dataset.measures[0].support.shape[1] == 2
    assert dataset.posed_supports[0].shape[1] == 2
    assert dataset.colors[0].shape[0] == dataset.measures[0].support.shape[0]
    assert len(dataset.view_angles) == 2
    assert "viewpoint" in dataset.observation_model.lower()
    assert np.isfinite(dataset.pivot_color).all()
    assert 0.0 <= float(dataset.pivot_color.min()) <= float(dataset.pivot_color.max()) <= 1.0


def test_bird_default_barycenter_uses_preview_support_count():
    assert bird_script.DEFAULT_NUM_SUPPORT == 1000


def test_bird_default_solver_is_emd():
    assert bird_script.DEFAULT_SOLVER == "emd"


def test_bird_centralized_reference_uses_pot_free_support(monkeypatch):
    calls: list[int] = []
    original = bird_script.ot.lp.free_support_barycenter

    def wrapped_free_support(*args, **kwargs):
        calls.append(int(kwargs.get("numItermax", -1)))
        return original(*args, **kwargs)

    monkeypatch.setattr(bird_script.ot.lp, "free_support_barycenter", wrapped_free_support)
    dataset = bird_script.make_bird_dataset(num_clients=2, seed=42, stride=30, dimension=2)
    initial_support = bird_script.make_initial_support(seed=42, num_support=24, dimension=2)

    history = bird_script.centralized_wb_history(
        dataset.measures,
        initial_support=initial_support,
        iterations=2,
        solver="sinkhorn",
        sinkhorn_reg=0.08,
    )

    assert calls == [1, 1]
    assert len(history.supports) == 3
    assert history.supports[-1].shape == initial_support.shape


def test_bird_curve_uses_raw_wb_objective_values():
    fig, ax = plt.subplots(figsize=(3, 2), dpi=50)
    objectives = np.asarray([0.130, 0.092, 0.081], dtype=np.float64)
    centralized = np.asarray([0.130, 0.086, 0.079], dtype=np.float64)

    bird_script._draw_bird_curve(
        ax,
        objectives=objectives,
        centralized_objectives=centralized,
        completed_rounds=2,
    )

    assert ax.get_title(loc="left") == "C  WB Objective"
    assert ax.get_ylabel() == "WB Objective"
    decentralized_line = next(line for line in ax.get_lines() if line.get_label() == "Decentralized WB")
    centralized_line = next(line for line in ax.get_lines() if line.get_label() == "Centralized WB")
    assert np.allclose(decentralized_line.get_ydata(), objectives)
    assert np.allclose(centralized_line.get_ydata(), centralized)
    legend = ax.get_legend()
    assert legend is not None
    assert legend.get_texts()[0].get_fontsize() >= 12
    plt.close(fig)


def test_bird_dataset_can_sample_paper_style_image(tmp_path):
    image_path = tmp_path / "bird.png"
    image = Image.new("RGBA", (90, 90), "white")
    pixels = image.load()
    for x in range(14, 72):
        for y in range(28, 58):
            body = ((x - 42) / 24) ** 2 + ((y - 43) / 14) ** 2 <= 1.0
            tail = x < 28 and abs(y - 43) < 0.48 * (28 - x)
            head = ((x - 65) / 10) ** 2 + ((y - 33) / 8) ** 2 <= 1.0
            beak = x > 72 and abs(y - 33) < 0.35 * (82 - x)
            if body or tail or head or beak:
                pixels[x, y] = (0, 0, 0, 255)
    image.save(image_path)

    dataset = bird_script.make_bird_dataset(
        bird_image=image_path,
        bird_source_label="paper_bird_image:test",
        num_clients=2,
        seed=42,
        stride=3,
    )

    assert dataset.source == "paper_bird_image:test"
    assert dataset.pivot_support.shape[0] > 20
    assert "paper repository bird.png" in dataset.observation_model


def test_paper_style_bird_dataset_uses_partial_viewpoints(tmp_path):
    image_path = tmp_path / "bird.png"
    image = Image.new("RGBA", (120, 120), "white")
    pixels = image.load()
    for x in range(8, 112):
        for y in range(20, 88):
            body = ((x - 64) / 34) ** 2 + ((y - 55) / 22) ** 2 <= 1.0
            tail = x < 40 and abs(y - 56) < 0.38 * (40 - x)
            head = ((x - 92) / 14) ** 2 + ((y - 40) / 11) ** 2 <= 1.0
            beak = x > 104 and abs(y - 41) < 0.32 * (118 - x)
            leg = 58 < x < 76 and 76 < y < 104
            if body or tail or head or beak or leg:
                pixels[x, y] = (0, 0, 0, 255)
    image.save(image_path)

    partial = bird_script.make_bird_dataset(
        bird_image=image_path,
        bird_source_label="paper_bird_image:test",
        num_clients=4,
        seed=42,
        stride=2,
        partial_views=True,
    )
    complete = bird_script.make_bird_dataset(
        bird_image=image_path,
        bird_source_label="paper_bird_image:test",
        num_clients=4,
        seed=42,
        stride=2,
        partial_views=False,
    )

    partial_sizes = [measure.support.shape[0] for measure in partial.measures]
    complete_sizes = [measure.support.shape[0] for measure in complete.measures]
    assert min(partial_sizes) < min(complete_sizes)
    assert len(set(partial_sizes)) > 1
    assert "partial viewpoints" in partial.observation_model


def test_paper_style_third_client_matches_reference_second_pose(tmp_path):
    image_path = tmp_path / "bird.png"
    image = Image.new("RGBA", (120, 120), "white")
    pixels = image.load()
    for x in range(8, 112):
        for y in range(20, 104):
            body = ((x - 64) / 34) ** 2 + ((y - 55) / 22) ** 2 <= 1.0
            tail = x < 40 and abs(y - 56) < 0.38 * (40 - x)
            head = ((x - 92) / 14) ** 2 + ((y - 40) / 11) ** 2 <= 1.0
            beak = x > 104 and abs(y - 41) < 0.32 * (118 - x)
            leg = 58 < x < 76 and 76 < y < 104
            if body or tail or head or beak or leg:
                pixels[x, y] = (0, 0, 0, 255)
    image.save(image_path)

    dataset = bird_script.make_bird_dataset(
        bird_image=image_path,
        bird_source_label="paper_bird_image:test",
        num_clients=4,
        seed=42,
        stride=2,
        partial_views=True,
    )
    third = dataset.posed_supports[2]
    span = third.max(axis=0) - third.min(axis=0)
    corr = np.corrcoef(third[:, 0], third[:, 1])[0, 1]
    roll_degrees = np.degrees(dataset.view_angles[2][2])

    assert span[0] > 1.05 * span[1]
    assert corr > 0.25
    assert 28.0 < roll_degrees < 36.0


def test_bird_dataset_uses_distinct_camera_viewpoints():
    dataset = bird_script.make_bird_dataset(num_clients=4, seed=42)
    yaws = np.asarray([angles[0] for angles in dataset.view_angles], dtype=np.float64)

    assert float(yaws.max() - yaws.min()) > 0.6


def test_bird_dataset_supports_3d_lifted_shape():
    dataset = bird_script.make_bird_dataset(num_clients=2, seed=42, dimension=3)

    assert dataset.dimension == 3
    assert dataset.measures[0].support.shape[1] == 3
    assert dataset.posed_supports[0].shape[1] == 3
    assert dataset.colors[0].shape[0] == dataset.measures[0].support.shape[0]


def test_3d_bird_network_snapshot_renders_projected_thumbnails():
    dataset = bird_script.make_bird_dataset(num_clients=2, seed=42, dimension=3)
    supports = np.stack([measure.support[:12] for measure in dataset.measures], axis=0)
    adjacency = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(3, 3), dpi=40)

    bird_script._draw_bird_network_snapshot(
        ax,
        dataset=dataset,
        node_supports=supports,
        adjacency=adjacency,
        topology="ring",
        seed=42,
        edge_color="gray",
        thumbnail_edge_color="black",
        thumbnail_edge_width=1.0,
    )
    fig.canvas.draw()
    plt.close(fig)


def test_paper_style_bird_cli_defaults_to_2d_only_outputs(tmp_path):
    output_dir = tmp_path / "paper_bird"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_paper_style_bird_barycenter.py",
            "--output-dir",
            str(output_dir),
            "--num-clients",
            "2",
            "--num-support",
            "18",
            "--rounds",
            "2",
            "--gossip-steps",
            "1",
            "--centralized-iterations",
            "2",
            "--solver",
            "emd",
            "--bird-source",
            "procedural",
            "--dpi",
            "45",
            "--skip-topology-animations",
            "--seed",
            "42",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert (output_dir / "bird_mean_shape_2d.png").is_file()
    assert not (output_dir / "bird_mean_shape_3d.png").exists()
    assert not (output_dir / "paper_style_bird_barycenter.png").exists()
    assert (output_dir / "local_data" / "local_bird_pointclouds_2d.png").is_file()
    assert not (output_dir / "local_data" / "local_bird_pointclouds_3d.png").exists()
    assert (output_dir / "metrics.json").is_file()
    with Image.open(output_dir / "bird_mean_shape_2d.png") as image:
        assert image.size[0] > 0
        assert image.size[1] > 0
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["concept"] == "bird_pointcloud_mean_shape_decentralized_barycenter"
    assert metrics["algorithm"].startswith("project InterpolateThenGossipRunner")
    assert metrics["config"]["eta"] == 0.9
    assert metrics["config"]["gossip_steps"] == 1
    assert metrics["config"]["bird_source"] == "procedural"
    assert metrics["config"]["dimensions"] == "2d"
    assert metrics["visual_metric"] == "wb_objective"
    assert "average_i W_2^2" in metrics["wb_objective_definition"]
    assert "objective_gap_definition" not in metrics
    assert metrics["outputs"]["topology_animations"] == {}
    assert metrics["outputs"]["topology_results"] == {}
    assert set(metrics["outputs"]["local_data"]) == {"2d"}
    assert metrics["outputs"]["local_data"]["2d"].endswith("local_data/local_bird_pointclouds_2d.png")
    assert set(metrics["decentralized_objective_history"]) == {"2d"}
    assert abs(metrics["decentralized_objective_history"]["2d"][0] - metrics["centralized_objective_history"]["2d"][0]) < 1e-12


def test_primary_topology_result_matches_main_png(tmp_path):
    output_dir = tmp_path / "paper_bird_topologies"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_paper_style_bird_barycenter.py",
            "--output-dir",
            str(output_dir),
            "--num-clients",
            "4",
            "--num-support",
            "12",
            "--rounds",
            "1",
            "--gossip-steps",
            "1",
            "--centralized-iterations",
            "1",
            "--solver",
            "emd",
            "--bird-source",
            "procedural",
            "--topology",
            "ring",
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
    main_png = output_dir / "bird_mean_shape_2d.png"
    primary_topology_png = output_dir / "topology_results" / "ring_bird_mean_shape_2d.png"
    other_topology_png = output_dir / "topology_results" / "fully-connected_bird_mean_shape_2d.png"
    topology_local_data_png = output_dir / "topology_animations" / "local_bird_pointclouds_2d.png"
    topology_client_png = output_dir / "topology_animations" / "client_1_2d.png"
    assert main_png.is_file()
    assert primary_topology_png.is_file()
    assert other_topology_png.is_file()
    assert topology_local_data_png.is_file()
    assert topology_client_png.is_file()
    assert primary_topology_png.read_bytes() == main_png.read_bytes()
    with Image.open(main_png) as main_image, Image.open(other_topology_png) as other_image:
        assert other_image.size == main_image.size
