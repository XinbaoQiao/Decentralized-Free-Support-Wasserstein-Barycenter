import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

import generate_fancy_wasserstein_scene as fancy_script


def test_fancy_curve_uses_raw_wb_objective_values():
    fig, ax = plt.subplots(figsize=(3, 2), dpi=50)
    objectives = np.asarray([0.83, 0.31, 0.22], dtype=np.float64)
    centralized = np.asarray([0.83, 0.28, 0.21], dtype=np.float64)

    fancy_script._draw_objective_curve(
        ax,
        objectives,
        completed_rounds=3,
        centralized_objectives=centralized,
    )

    assert ax.get_title() == "WB Objective"
    assert ax.get_ylabel() == ""
    decentralized_line = next(line for line in ax.get_lines() if line.get_label() == "Decentralized WB")
    centralized_line = next(line for line in ax.get_lines() if line.get_label() == "Centralized WB")
    assert np.allclose(decentralized_line.get_ydata(), objectives)
    assert np.allclose(centralized_line.get_ydata(), centralized)
    assert ax.get_legend().get_texts()[0].get_fontsize() >= 22
    assert np.isclose(decentralized_line.get_linewidth(), fancy_script.OBJECTIVE_MEAN_LINEWIDTH)
    assert np.isclose(centralized_line.get_linewidth(), fancy_script.OBJECTIVE_MEAN_LINEWIDTH)
    assert decentralized_line.get_color() == fancy_script.OBJECTIVE_DECENTRALIZED_COLOR
    assert centralized_line.get_color() == fancy_script.OBJECTIVE_CENTRALIZED_COLOR
    plt.close(fig)


def test_fancy_curve_draws_five_seed_mean_and_shaded_sample_std():
    network_samples = np.asarray(
        [
            [0.90, 0.50, 0.30],
            [0.80, 0.45, 0.28],
            [0.85, 0.48, 0.31],
            [0.88, 0.47, 0.29],
            [0.82, 0.46, 0.27],
        ],
        dtype=np.float64,
    )
    centralized_samples = network_samples - 0.04
    statistics = fancy_script._summarize_objective_curves(
        [42, 43, 44, 45, 46],
        network_samples,
        centralized_samples,
    )

    assert statistics.seeds == (42, 43, 44, 45, 46)
    assert np.allclose(statistics.network_mean, np.mean(network_samples, axis=0))
    assert np.allclose(statistics.network_std, np.std(network_samples, axis=0, ddof=1))

    fig, ax = plt.subplots(figsize=(3, 2), dpi=50)
    fancy_script._draw_objective_curve(
        ax,
        statistics.network_mean,
        completed_rounds=3,
        centralized_objectives=statistics.centralized_mean,
        network_error=statistics.network_std,
        centralized_error=statistics.centralized_std,
    )

    bands = [collection for collection in ax.collections if isinstance(collection, PolyCollection)]
    assert len(bands) == 2
    assert all(np.isclose(band.get_alpha(), fancy_script.OBJECTIVE_ERROR_BAND_ALPHA) for band in bands)
    assert np.allclose(
        bands[0].get_facecolor()[0, :3],
        matplotlib.colors.to_rgb(fancy_script.OBJECTIVE_DECENTRALIZED_COLOR),
    )
    assert np.allclose(
        bands[1].get_facecolor()[0, :3], matplotlib.colors.to_rgb(fancy_script.OBJECTIVE_CENTRALIZED_COLOR)
    )
    mean_lines = [line for line in ax.get_lines() if not line.get_label().startswith("_")]
    assert len(mean_lines) == 2
    assert all(np.isclose(line.get_linewidth(), fancy_script.OBJECTIVE_MEAN_LINEWIDTH) for line in mean_lines)
    plt.close(fig)


def test_replace_final_objective_panel_preserves_every_left_pixel():
    frozen = Image.new("RGB", (100, 20), color=(12, 34, 56))
    updated = Image.new("RGB", (100, 20), color=(210, 180, 150))

    merged = fancy_script._replace_final_objective_panel(frozen, updated)
    split_x = round(100 * fancy_script.FINAL_OBJECTIVE_PANEL_LEFT_FRACTION)

    assert merged.crop((0, 0, split_x, 20)).tobytes() == frozen.crop((0, 0, split_x, 20)).tobytes()
    assert merged.crop((split_x, 0, 100, 20)).tobytes() == updated.crop((split_x, 0, 100, 20)).tobytes()


def test_fancy_scene_script_writes_story_outputs(tmp_path):
    output_dir = tmp_path / "fancy_scene"
    stale_path = output_dir / "image_fusion_barycenter.gif"
    stale_final_path = output_dir / "figure4_style_final.png"
    output_dir.mkdir()
    stale_path.write_bytes(b"stale")
    stale_final_path.write_bytes(b"stale")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_fancy_wasserstein_scene.py",
            "--output-dir",
            str(output_dir),
            "--image-size",
            "32",
            "--frames",
            "4",
            "--rounds",
            "1",
            "--num-support",
            "16",
            "--source-points",
            "128",
            "--centralized-rounds",
            "2",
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
    assert (output_dir / "decentralized_pointcloud_barycenter.gif").is_file()
    assert (output_dir / "pointcloud_barycenter_final.png").is_file()
    assert (output_dir / "pointcloud_barycenter_final.pdf").is_file()
    assert (output_dir / "local_pointcloud_inputs.png").is_file()
    assert (output_dir / "pointcloud_style_gallery.png").is_file()
    assert (output_dir / "metrics.json").is_file()
    assert not stale_path.exists()
    assert not stale_final_path.exists()

    with Image.open(output_dir / "decentralized_pointcloud_barycenter.gif") as image:
        assert image.n_frames == 3
        assert image.size[0] > image.size[1]
        gif_size = image.size
    with Image.open(output_dir / "pointcloud_barycenter_final.png") as image:
        assert image.size[0] <= gif_size[0]
        assert image.size[1] < gif_size[1]

    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["concept"] == "decentralized_pointcloud_barycenter"
    assert metrics["algorithm"] == "trajectory-consistent interpolate-then-gossip"
    assert metrics["main_result"] == "decentralized WB consensus"
    assert metrics["centralized_reference"] == "centralized free-support WB reference"
    assert metrics["has_outlier"] is False
    assert metrics["minority_source"] is None
    assert metrics["visual_metric"] == "wb_objective"
    assert metrics["objective_metric_solver"] == "emd"
    assert metrics["solver"] == "emd"
    assert metrics["metric_solver"] == "emd"
    assert metrics["estimated_network_consensus_ot_objectives"]
    assert metrics["centralized_reference_ot_objectives"]
    assert metrics["visual_metric_y_axis"] == "WB Objective"
    assert metrics["visual_curve_round_cutoff"] == 20
    curve_stats = metrics["final_curve_statistics"]
    assert curve_stats["seeds"] == [42, 43, 44, 45, 46]
    assert curve_stats["num_seeds"] == 5
    assert curve_stats["center"] == "arithmetic_mean"
    assert curve_stats["error_band"] == "sample_standard_deviation"
    assert curve_stats["ddof"] == 1
    assert np.asarray(curve_stats["decentralized_samples"]).shape == (5, 1)
    assert np.asarray(curve_stats["centralized_samples"]).shape == (5, 1)
    assert curve_stats["mean_linewidth_points"] == fancy_script.OBJECTIVE_MEAN_LINEWIDTH
    assert curve_stats["error_band_alpha"] == fancy_script.OBJECTIVE_ERROR_BAND_ALPHA
    assert curve_stats["decentralized_color"] == fancy_script.OBJECTIVE_DECENTRALIZED_COLOR
    assert curve_stats["centralized_color"] == fancy_script.OBJECTIVE_CENTRALIZED_COLOR
    assert metrics["display_title"] == "Point-Cloud Wasserstein Barycenter"
    assert "not sampled spherical Gaussian noise" in metrics["initialization_note"]
    assert metrics["centralized_reference_method"].startswith("POT ot.lp.free_support_barycenter")
    assert metrics["centralized_reference_rounds"] == 2
    assert metrics["centralized_reference_support_count"] == metrics["decentralized_consensus_support_count"] == 16
    assert metrics["local_measure_point_count"] == metrics["source_points"] == 128
    assert metrics["local_measure_point_count"] >= 2 * metrics["decentralized_consensus_support_count"]
    assert metrics["point_render_sample_points"] == 900
    assert len(metrics["centralized_reference_ot_objectives"]) == 1
    assert len(metrics["centralized_reference_ot_objectives"]) == 1
    assert "same ordered initialization" in metrics["decentralized_centralized_visual_match_note"]
    assert metrics["pointcloud_scenario"] == "vehicles"
    assert metrics["available_pointcloud_scenarios"] == ["vehicles", "vehicles-chair", "planes-biplane", "chairs-table"]
    assert metrics["num_sources"] == 4
    assert metrics["outputs"]["algorithm_gif"].endswith("decentralized_pointcloud_barycenter.gif")
    assert metrics["outputs"]["final_png"].endswith("pointcloud_barycenter_final.png")
    assert metrics["outputs"]["final_pdf"].endswith("pointcloud_barycenter_final.pdf")
    assert metrics["outputs"]["style_gallery_png"].endswith("pointcloud_style_gallery.png")
    assert "image_fusion_gif" not in metrics["outputs"]


def test_final_figure_only_preserves_auxiliary_outputs(tmp_path):
    output_dir = tmp_path / "final_only"
    output_dir.mkdir()
    sentinels = {
        "decentralized_pointcloud_barycenter.gif": b"original-gif",
        "local_pointcloud_inputs.png": b"original-inputs",
        "pointcloud_style_gallery.png": b"original-gallery",
        "image_fusion_barycenter.gif": b"unrelated-stale-file",
    }
    for name, content in sentinels.items():
        (output_dir / name).write_bytes(content)

    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_fancy_wasserstein_scene.py",
            "--output-dir",
            str(output_dir),
            "--rounds",
            "1",
            "--num-support",
            "8",
            "--source-points",
            "32",
            "--centralized-rounds",
            "1",
            "--dpi",
            "30",
            "--final-figure-only",
            "--curve-seeds",
            "42",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert (output_dir / "pointcloud_barycenter_final.png").is_file()
    assert (output_dir / "pointcloud_barycenter_final.pdf").is_file()
    assert (output_dir / "metrics.json").is_file()
    for name, content in sentinels.items():
        assert (output_dir / name).read_bytes() == content
