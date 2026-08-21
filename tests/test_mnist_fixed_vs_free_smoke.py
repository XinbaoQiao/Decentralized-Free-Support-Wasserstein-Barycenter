import json
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from decentralized_wb.mnist import images_to_grid_measures


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(script_name: str):
    path = PROJECT_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.removesuffix(".py"), path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_images_to_grid_measures_keeps_full_pixel_grid_by_default():
    images = np.zeros((2, 4, 4), dtype=np.float64)
    images[0, 1, 1] = 1.0
    images[1, 2, 2] = 2.0

    measures = images_to_grid_measures(images, images_per_agent=1, prune_zero_pixels=False, density_floor=1e-9)

    assert len(measures) == 2
    assert measures[0].support.shape == (16, 2)
    assert measures[1].support.shape == (16, 2)
    assert np.allclose(measures[0].weights.sum(), 1.0)
    assert np.allclose(measures[1].weights.sum(), 1.0)


def test_mnist_fixed_vs_free_script_writes_png_and_metrics_for_synthetic_smoke(tmp_path):
    config_path = tmp_path / "smoke.yaml"
    output_dir = tmp_path / "outputs"
    config_path.write_text(
        f"""
seed: 7
output_dir: {output_dir.as_posix()}

dataset:
  source: synthetic
  digit: 2
  image_shape: [8, 8]
  num_agents: 3
  images_per_agent: 1
  prune_zero_pixels: false
  density_floor: 1.0e-6

graph:
  topology: fully_connected
  grid_shape: null
  edge_prob: null

mixing:
  method: metropolis
  gossip_steps: 1

fixed_support:
  rounds: 2
  step_size: 0.2
  optimizer: exponentiated_gradient
  require_emd_dual: true

free_support:
  rounds: 1
  num_atoms: 5
  eta: 0.5
  solver: emd
  sinkhorn_reg: 0.05
  initialization: coarse_grid

evaluation:
  objective_solver: emd
  sinkhorn_reg: 0.05
  compute_sinkhorn_objective: true

visualization:
  image_size: 8
  splat_bandwidth: 0.12
""",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_mnist_fixed_vs_free.py",
            "--config",
            str(config_path),
            "--output-dir",
            str(output_dir),
            "--override",
            "run.progress_every=0",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    metrics_path = Path(summary["metrics"])
    figure_path = Path(summary["figure"])
    assert metrics_path.is_file()
    assert figure_path.is_file()
    with Image.open(figure_path) as image:
        assert image.size[0] > image.size[1]

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["comparison_type"] == "cost_quality_not_equal_rounds"
    assert "fixed_78" not in metrics["methods"]
    assert metrics["methods"]["fixed_support"]["name"] == "Fixed-support decentralized WB"
    assert metrics["methods"]["fixed_support"]["rounds"] == 2
    assert metrics["methods"]["free_support"]["rounds"] == 1
    assert metrics["methods"]["fixed_support"]["support_count"] == 64
    assert metrics["methods"]["free_support"]["support_count"] == 5
    assert metrics["methods"]["fixed_support"]["gradient_source"] == "emd_dual"
    round_data_dir = metrics_path.parent / metrics["round_data"]["directory"]
    assert round_data_dir.is_dir()
    assert (round_data_dir / "manifest.json").is_file()
    assert (round_data_dir / "fixed_round_metrics.jsonl").is_file()
    assert (round_data_dir / "free_round_metrics.jsonl").is_file()
    fixed_consensus = np.load(round_data_dir / "fixed_consensus_weights.npy")
    free_consensus = np.load(round_data_dir / "free_consensus_support.npy")
    assert fixed_consensus.shape == (2, 64)
    assert free_consensus.shape == (1, 5, 2)
    assert len((round_data_dir / "fixed_round_metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert len((round_data_dir / "free_round_metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    for method in ("fixed_support", "free_support"):
        communication = metrics["methods"][method]["communication"]
        assert communication["num_undirected_edges"] == 3
        assert communication["num_directed_messages"] == 6
        assert communication["gossip_steps"] == 1
        assert communication["communication_scalars"] > 0
        assert communication["communication_bytes"] == 8 * communication["communication_scalars"]
        assert np.isfinite(metrics["methods"][method]["final_emd_objective"])


def test_mnist_fixed_vs_free_script_can_use_dvurechenskii_fixed_algorithm(tmp_path):
    config_path = tmp_path / "dvurechenskii_smoke.yaml"
    output_dir = tmp_path / "outputs_dvurechenskii"
    config_path.write_text(
        f"""
seed: 13
output_dir: {output_dir.as_posix()}

dataset:
  source: synthetic
  digit: 2
  image_shape: [6, 6]
  num_agents: 4
  images_per_agent: 1
  prune_zero_pixels: false
  density_floor: 1.0e-6

graph:
  topology: erdos_renyi
  grid_shape: null
  edge_prob: 0.8

mixing:
  method: metropolis
  gossip_steps: 1

fixed_support:
  algorithm: dvurechenskii_apdsgd
  rounds: 3
  gamma: 0.1
  batch_size: 2

free_support:
  rounds: 1
  num_atoms: 4
  eta: 0.5
  solver: emd
  sinkhorn_reg: 0.05

evaluation:
  objective_solver: emd
  sinkhorn_reg: 0.05
  compute_sinkhorn_objective: false

visualization:
  image_size: 6
  splat_bandwidth: 0.12
""",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, "scripts/run_mnist_fixed_vs_free.py", "--config", str(config_path)],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    metrics = json.loads(Path(json.loads(result.stdout)["metrics"]).read_text(encoding="utf-8"))
    fixed = metrics["methods"]["fixed_support"]
    assert fixed["algorithm"] == "dvurechenskii_apdsgd"
    assert fixed["support_count"] == 36
    assert fixed["rounds"] == 3
    assert fixed["gradient_source"] == "entropic_stochastic_dual"
    assert fixed["computation"]["emd_call_count"] == 0
    assert fixed["computation"]["stochastic_sample_count"] == 4 * 3 * 2
    assert fixed["computation"]["softmax_cost_entries"] == 4 * 3 * 2 * 36
    assert fixed["communication"]["payload_dim"] == 36
    assert fixed["communication"]["gossip_steps"] == 1
    assert np.isfinite(fixed["final_emd_objective"])


def test_checkpoint_only_storage_keeps_only_requested_rounds(tmp_path):
    config_path = tmp_path / "checkpoint_only.yaml"
    output_dir = tmp_path / "checkpoint_outputs"
    config_path.write_text(
        f"""
seed: 19
output_dir: {output_dir.as_posix()}

run:
  save_round_data: true
  storage_mode: checkpoint_only
  history_mode: checkpoints
  round_metrics_mode: checkpoints
  save_checkpoint_node_states: true
  checkpoints:
    fixed_support: [0, 2]
    auxiliary_fixed_support: [0, 1, 2]
    free_support: [0, 1, 2]

dataset:
  source: synthetic
  image_shape: [4, 4]
  num_agents: 2
  images_per_agent: 1
  prune_zero_pixels: false
  density_floor: 1.0e-6

graph:
  topology: fully_connected

mixing:
  method: metropolis
  gossip_steps: 1

fixed_support:
  algorithm: emd_mirror_descent
  rounds: 2
  optimizer: exponentiated_gradient
  step_size: 0.2
  require_emd_dual: true

auxiliary_fixed_support:
  enabled: true
  prefix: fixed_78
  algorithm: emd_mirror_descent
  rounds: 2
  num_atoms: 4
  initialization: coarse_grid
  optimizer: exponentiated_gradient
  step_size: 0.2
  require_emd_dual: true

free_support:
  rounds: 2
  num_atoms: 4
  eta: 0.5
  solver: emd

evaluation:
  objective_solver: emd
  compute_sinkhorn_objective: false

visualization:
  image_size: 4
  splat_bandwidth: 0.12
""",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, "scripts/run_mnist_fixed_vs_free.py", "--config", str(config_path)],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    metrics_path = Path(json.loads(result.stdout)["metrics"])
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    round_data = metrics_path.parent / metrics["round_data"]["directory"]
    manifest = json.loads((round_data / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["storage_mode"] == "checkpoint_only"
    assert manifest["fixed_support"]["checkpoint_round_to_index"] == {"2": 0}
    assert manifest["fixed_78"]["checkpoint_round_to_index"] == {"1": 0, "2": 1}
    assert manifest["fixed_78"]["shares_primary_graph_and_mixing"] is True
    assert manifest["free_support"]["checkpoint_round_to_index"] == {"1": 0, "2": 1}
    assert np.load(round_data / "fixed_consensus_weights.npy").shape == (1, 16)
    assert np.load(round_data / "fixed_checkpoint_node_weights.npy").shape == (1, 2, 16)
    assert np.load(round_data / "fixed_78_support.npy").shape == (4, 2)
    assert np.load(round_data / "fixed_78_consensus_weights.npy").shape == (2, 4)
    assert np.load(round_data / "fixed_78_checkpoint_node_weights.npy").shape == (2, 2, 4)
    assert np.load(round_data / "free_consensus_support.npy").shape == (2, 4, 2)
    assert np.load(round_data / "free_checkpoint_node_supports.npy").shape == (2, 2, 4, 2)
    assert not (round_data / "fixed_previous_node_weights.npy").exists()
    assert not (round_data / "free_previous_node_supports.npy").exists()
    assert len((round_data / "fixed_round_metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert len((round_data / "fixed_78_round_metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert len((round_data / "free_round_metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert len(metrics["methods"]["fixed_support"]["history"]) == 1
    assert len(metrics["methods"]["fixed_78"]["history"]) == 2
    assert metrics["methods"]["fixed_78"]["support_count"] == 4
    assert metrics["methods"]["fixed_78"]["rounds"] == 2
    assert metrics["methods"]["fixed_78"]["optimizer"] == "exponentiated_gradient"
    assert metrics["methods"]["fixed_78"]["gradient_source"] == "emd_dual"
    assert metrics["methods"]["fixed_78"]["shares_primary_graph_and_mixing"] is True
    assert np.isfinite(metrics["methods"]["fixed_78"]["final_emd_objective"])
    assert len(metrics["methods"]["free_support"]["history"]) == 2
    renderer = _load_script_module("render_mnist_round_snapshots.py")
    assert [group["prefix"] for group in renderer._available_groups(round_data)] == ["fixed", "fixed_78", "free"]
    fixed_78_image = renderer._fixed_image(
        round_data,
        prefix="fixed_78",
        round_value=2,
        image_size=4,
        bandwidth=0.12,
        round_metadata=manifest["fixed_78"],
    )
    assert fixed_78_image.shape == (4, 4)
    assert np.all(np.isfinite(fixed_78_image))


def test_paper_config_matches_requested_mnist_algorithm2_setting():
    config_path = PROJECT_ROOT / "configs" / "mnist_fixed_vs_free_paper.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["dataset"]["source"] == "mnist"
    assert config["dataset"]["digit"] == 2
    assert config["dataset"]["image_shape"] == [28, 28]
    assert config["dataset"]["num_agents"] == 500
    assert config["dataset"]["images_per_agent"] == 1
    assert config["dataset"]["prune_zero_pixels"] is False
    assert config["graph"]["topology"] == "erdos_renyi"
    assert config["fixed_support"]["algorithm"] == "dvurechenskii_apdsgd"
    assert config["fixed_support"]["rounds"] == 4000
    assert config["fixed_support"]["gamma"] == 0.1
    assert config["fixed_support"]["batch_size"] == 100
    assert config["free_support"]["solver"] in {"emd", "sinkhorn"}


def test_formal_1024_config_locks_figure4_settings_and_scalable_storage():
    config_path = PROJECT_ROOT / "configs" / "mnist_fixed_vs_free_formal_1024.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["output_dir"] == "outputs/mnist_fixed_vs_free_formal_1024"
    assert config["dataset"]["source"] == "mnist"
    assert config["dataset"]["digit"] == 2
    assert config["dataset"]["num_agents"] == 1024
    assert config["dataset"]["images_per_agent"] == 1
    assert config["graph"] == {"topology": "erdos_renyi", "grid_shape": None, "edge_prob": 0.2}
    assert config["mixing"]["gossip_steps"] == 3
    assert config["fixed_support"]["algorithm"] == "emd_mirror_descent"
    assert config["fixed_support"]["rounds"] == 5000
    assert config["fixed_support"]["optimizer"] == "exponentiated_gradient"
    assert config["fixed_support"]["step_size"] == 0.02
    assert config["fixed_support"]["require_emd_dual"] is True
    assert config["auxiliary_fixed_support"] == {
        "enabled": True,
        "prefix": "fixed_78",
        "algorithm": "emd_mirror_descent",
        "rounds": 5000,
        "num_atoms": 78,
        "initialization": "coarse_grid",
        "optimizer": "exponentiated_gradient",
        "step_size": 0.02,
        "require_emd_dual": True,
        "allow_debug_fallback": False,
        "emd_num_iter_max": 100000,
        "emd_num_threads": 1,
    }
    assert config["free_support"]["rounds"] == 100
    assert config["free_support"]["num_atoms"] == 78
    assert config["free_support"]["eta"] == 0.9
    assert config["free_support"]["solver"] == "emd"
    assert config["run"]["storage_mode"] == "checkpoint_only"
    assert config["run"]["history_mode"] == "checkpoints"
    assert config["run"]["round_metrics_mode"] == "checkpoints"
    assert config["run"]["checkpoints"]["fixed_support"] == [0, 100, 1000, 5000]
    assert config["run"]["checkpoints"]["auxiliary_fixed_support"] == [0, 100, 1000, 5000]
    assert config["run"]["checkpoints"]["free_support"] == [0, 1, 3, 5, 100]


def test_round_snapshot_renderer_writes_png_and_pdf(tmp_path):
    renderer = _load_script_module("render_mnist_round_snapshots.py")
    output_dir = tmp_path / "outputs"
    round_data = output_dir / "round_data"
    round_data.mkdir(parents=True)
    image_shape = (4, 4)
    support_4 = np.array(
        [
            [0.2, 0.2],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.8, 0.8],
        ],
        dtype=np.float64,
    )
    support_6 = np.array(
        [
            [0.2, 0.2],
            [0.5, 0.2],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.5, 0.8],
            [0.8, 0.8],
        ],
        dtype=np.float64,
    )
    metrics = {
        "dataset": {"image_shape": list(image_shape)},
        "round_data": {"directory": "round_data"},
        "visualization": {"image_size": 4, "splat_bandwidth": 0.12},
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    y = 1.0 - (np.arange(4, dtype=np.float64) + 0.5) / 4.0
    x = (np.arange(4, dtype=np.float64) + 0.5) / 4.0
    grid_x, grid_y = np.meshgrid(x, y)
    np.save(round_data / "fixed_support.npy", np.column_stack([grid_x.ravel(), grid_y.ravel()]))
    np.save(round_data / "fixed_initial_node_weights.npy", np.full((2, 16), 1.0 / 16.0))
    np.save(round_data / "fixed_consensus_weights.npy", np.tile(np.eye(4, dtype=np.float64).ravel(), (2, 1)))
    np.save(round_data / "fixed_78_support.npy", support_4)
    np.save(round_data / "fixed_78_initial_node_weights.npy", np.full((2, 4), 0.25))
    np.save(round_data / "fixed_78_consensus_weights.npy", np.tile(np.array([0.7, 0.1, 0.1, 0.1]), (2, 1)))
    np.save(round_data / "free_initial_support.npy", support_4)
    np.save(round_data / "free_consensus_support.npy", np.stack([support_4, support_4 + 0.01], axis=0))
    np.save(round_data / "free_weights.npy", np.full(4, 0.25))
    np.save(round_data / "free_392_initial_support.npy", support_6)
    np.save(round_data / "free_392_consensus_support.npy", np.stack([support_6, support_6 + 0.01], axis=0))
    np.save(round_data / "free_392_weights.npy", np.full(6, 1.0 / 6.0))

    result = subprocess.run(
        [
            sys.executable,
            "scripts/render_mnist_round_snapshots.py",
            "--output-dir",
            str(output_dir),
            "--fixed-rounds",
            "0,1,2,2",
            "--free-rounds",
            "0,1,2,2",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    groups = renderer._available_groups(round_data)
    assert [group["prefix"] for group in groups] == ["fixed", "fixed_78", "free"]
    summary = json.loads(result.stdout)
    png_path = Path(summary["png"])
    pdf_path = Path(summary["pdf"])
    assert png_path.is_file()
    assert pdf_path.is_file()
    assert pdf_path.read_bytes().startswith(b"%PDF")
    with Image.open(png_path) as image:
        assert image.size[0] > image.size[1]


def test_snapshot_rasterizer_uses_probability_weights():
    renderer = _load_script_module("render_mnist_round_snapshots.py")
    support = np.array([[0.25, 0.25], [0.75, 0.75]], dtype=np.float64)

    uniform = renderer._rasterize_measure_image(
        support,
        np.array([0.5, 0.5], dtype=np.float64),
        image_size=24,
        bandwidth=0.08,
    )
    skewed = renderer._rasterize_measure_image(
        support,
        np.array([0.95, 0.05], dtype=np.float64),
        image_size=24,
        bandwidth=0.08,
    )

    assert not np.allclose(uniform, skewed)


def test_snapshot_renderer_resolves_compact_checkpoint_indices():
    renderer = _load_script_module("render_mnist_round_snapshots.py")
    metadata = {
        "checkpoint_rounds": [0, 100, 1000, 5000],
        "checkpoint_round_to_index": {"100": 0, "1000": 1, "5000": 2},
    }

    assert renderer._saved_round_index(100, 3, metadata) == 0
    assert renderer._saved_round_index(5000, 3, metadata) == 2
