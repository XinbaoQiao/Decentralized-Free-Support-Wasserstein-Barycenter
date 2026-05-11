import json
import subprocess
import sys
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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
        assert image.size[0] == gif_size[0]
        assert image.size[1] < gif_size[1]

    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["concept"] == "decentralized_pointcloud_barycenter"
    assert metrics["algorithm"] == "trajectory-consistent interpolate-then-gossip"
    assert metrics["main_result"] == "decentralized network consensus estimate"
    assert metrics["centralized_reference"] == "centralized free-support WB reference"
    assert metrics["has_outlier"] is False
    assert metrics["minority_source"] is None
    assert metrics["visual_metric"] == "relative_network_consensus_ot_objective_gap"
    assert metrics["objective_metric_solver"] == "emd"
    assert metrics["estimated_network_consensus_ot_objectives"]
    assert metrics["relative_network_consensus_ot_objective_gaps"]
    assert metrics["relative_centralized_ot_objective_gaps"]
    assert "F(consensus_r) - F_ref" in metrics["visual_metric_y_axis"]
    assert metrics["display_title"] == "Point-Cloud Wasserstein Barycenter"
    assert "not sampled spherical Gaussian noise" in metrics["initialization_note"]
    assert metrics["centralized_reference_method"].startswith("POT ot.lp.free_support_barycenter")
    assert metrics["centralized_reference_rounds"] == 2
    assert metrics["centralized_reference_support_count"] == metrics["decentralized_consensus_support_count"] == 16
    assert metrics["point_render_sample_points"] == 900
    assert len(metrics["centralized_reference_ot_objectives"]) == 1
    assert len(metrics["relative_centralized_ot_objective_gaps"]) == 1
    assert "same ordered initialization" in metrics["decentralized_centralized_visual_match_note"]
    assert metrics["pointcloud_scenario"] == "vehicles"
    assert metrics["available_pointcloud_scenarios"] == ["vehicles", "vehicles-chair", "planes-biplane", "chairs-table"]
    assert metrics["num_sources"] == 4
    assert metrics["outputs"]["algorithm_gif"].endswith("decentralized_pointcloud_barycenter.gif")
    assert metrics["outputs"]["final_png"].endswith("pointcloud_barycenter_final.png")
    assert metrics["outputs"]["style_gallery_png"].endswith("pointcloud_style_gallery.png")
    assert "image_fusion_gif" not in metrics["outputs"]
