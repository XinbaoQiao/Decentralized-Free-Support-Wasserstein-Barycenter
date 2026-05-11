import subprocess
import sys
from pathlib import Path
import json

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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
    assert metrics["topology_animation_metric"] == "relative_network_consensus_ot_objective_gap"
    assert metrics["topology_animation_metric_solver"] == "emd"
    assert metrics["relative_network_consensus_ot_objective_gaps"]
    assert metrics["relative_centralized_ot_objective_gaps"]
    assert metrics["centralized_reference_ot_objectives"]
    assert "directed-ring" not in metrics["outputs"]["topology_animations"]
    assert "barycentric_grid" not in metrics["outputs"]["fancy_wasserstein"]
    assert "displacement_morph" not in metrics["outputs"]["fancy_wasserstein"]
    assert metrics["outputs"]["fancy_wasserstein"]["free_support_particles"].endswith("free_support_particles.gif")
    assert "consensus_timeline" not in metrics["outputs"]
    assert "support_trajectories" not in metrics["outputs"]
    assert len(metrics["estimated_consensus_barycenter_objectives"]) == 1
