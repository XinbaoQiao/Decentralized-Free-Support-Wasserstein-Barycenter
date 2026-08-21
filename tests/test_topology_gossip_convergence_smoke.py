import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_topology_script():
    module_path = PROJECT_ROOT / "scripts" / "run_topology_gossip_convergence.py"
    spec = importlib.util.spec_from_file_location("run_topology_gossip_convergence", module_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_topology_plot_uses_readable_topology_labels():
    module = _load_topology_script()

    assert module.draw_figure7_style_bar_axis.__module__ == "decentralized_wb.figure7_bar"
    assert module._topology_display_label("fully_connected") == "Fully connected"
    assert module._topology_display_label("erdos_renyi") == "Erdős-Rényi"
    assert module._topology_display_label("exponential") == "Exponential"
    assert module._topology_display_label("ring") == "Ring"


def test_large_graph_uses_loadable_hashed_compact_adjacency_artifact(tmp_path):
    module = _load_topology_script()
    num_agents = 128
    adjacency = np.zeros((num_agents, num_agents), dtype=np.float64)
    indices = np.arange(num_agents)
    adjacency[indices, (indices - 1) % num_agents] = 1.0
    adjacency[indices, (indices + 1) % num_agents] = 1.0
    topology_cfg = {
        "name": "ring",
        "topology": "ring",
        "seed": 3417,
        "grid_shape": None,
        "edge_prob": None,
        "geometric_radius": None,
    }

    graph = module._graph_payload(
        adjacency,
        output_dir=tmp_path,
        replicate_index=2,
        topology_index=3,
        topology_cfg=topology_cfg,
    )

    assert "adjacency" not in graph
    artifact = graph["adjacency_artifact"]
    assert artifact["path"] == "graph_artifacts/replicate_002/topology_03_seed_3417_adjacency.npz"
    assert artifact["path_relative_to"] == "output_dir"
    assert artifact["storage_format"] == "numpy_npz_compressed"
    assert artifact["array_key"] == "adjacency"
    assert artifact["shape"] == [num_agents, num_agents]
    assert artifact["dtype"] == "float64"
    assert artifact["sha256_scope"] == "artifact_file_bytes"
    assert artifact["replicate_index"] == 2
    assert artifact["topology_index"] == 3
    assert artifact["topology"] == {
        "name": "ring",
        "builder": "ring",
        "seed": 3417,
        "grid_shape": None,
        "edge_prob": None,
        "geometric_radius": None,
    }
    artifact_path = tmp_path / artifact["path"]
    assert artifact_path.is_file()
    assert hashlib.sha256(artifact_path.read_bytes()).hexdigest() == artifact["sha256"]
    with np.load(artifact_path, allow_pickle=False) as archive:
        restored = archive[artifact["array_key"]]
    np.testing.assert_array_equal(restored, adjacency)
    assert list(restored.shape) == artifact["shape"]
    assert str(restored.dtype) == artifact["dtype"]

    serialized_metrics = json.dumps(
        {
            "topology_results": [{"graph": graph}],
            "topology_replicates": [{"topology_results": [{"graph": graph}]}],
        },
        sort_keys=True,
    )
    assert '"adjacency": [' not in serialized_metrics
    assert len(serialized_metrics) < 4_000
    assert module._adjacency_artifact_relative_path(
        replicate_index=3,
        topology_index=3,
        topology_seed=3417,
    ) != Path(artifact["path"])


def test_small_graph_payload_preserves_inline_adjacency_schema(tmp_path):
    module = _load_topology_script()
    adjacency = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)

    graph = module._graph_payload(
        adjacency,
        output_dir=tmp_path,
        replicate_index=0,
        topology_index=0,
        topology_cfg={"name": "ring", "topology": "ring", "seed": 17},
    )

    assert graph == {
        "num_agents": 2,
        "num_undirected_edges": 1,
        "adjacency": [[0.0, 1.0], [1.0, 0.0]],
    }
    assert not (tmp_path / "graph_artifacts").exists()


def test_topology_gossip_convergence_quick_writes_metrics_and_figure(tmp_path):
    output_dir = tmp_path / "topology_outputs"

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_topology_gossip_convergence.py",
            "--config",
            "configs/topology_gossip_convergence_quick.yaml",
            "--output-dir",
            str(output_dir),
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert Path(summary["figure"]) == output_dir / "topology_gossip_convergence.png"
    assert Path(summary["figure_pdf"]) == output_dir / "topology_gossip_convergence.pdf"
    assert Path(summary["metrics"]).is_file()
    assert Path(summary["resolved_config"]).is_file()
    assert Path(summary["figure"]).is_file()
    assert Path(summary["figure_pdf"]).stat().st_size > 100

    metrics = json.loads(Path(summary["metrics"]).read_text(encoding="utf-8"))
    configured_names = [item["name"] for item in metrics["resolved_config"]["topologies"]]
    result_names = [item["topology"] for item in metrics["topology_results"]]
    assert result_names == configured_names
    assert result_names == ["ring", "star", "fully_connected", "grid", "erdos_renyi", "exponential"]
    assert metrics["seed_sweep"]["count"] == 1
    assert len(metrics["topology_summary"]) == len(configured_names)
    assert metrics["centralized_reference"]["same_setting_as_topology_runs"] is True
    for item in metrics["topology_results"]:
        diagnostics = item["mixing"]["diagnostics"]
        assert diagnostics["is_symmetric"] is True
        assert diagnostics["is_doubly_stochastic"] is True
        assert isinstance(item["graph"]["adjacency"], list)
        assert "adjacency_artifact" not in item["graph"]
        assert item["objective"]["eval_emd"] >= 0.0
        assert item["communication"]["communication_scalars"] > 0


def test_topology_figure_config_preserves_figure_7_setting():
    config_path = PROJECT_ROOT / "configs" / "topology_gossip_convergence_figure.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["seed_sweep"] == {"count": 5, "base_seed": 3407, "stride": 100}
    assert config["line"]["num_agents"] == 16
    assert config["line"]["local_support_size_train"] == 64
    assert config["line"]["local_support_size_eval"] == 256
    assert [item["name"] for item in config["topologies"]] == [
        "ring",
        "star",
        "fully_connected",
        "grid",
        "erdos_renyi",
        "exponential",
    ]
    grid = next(item for item in config["topologies"] if item["name"] == "grid")
    assert grid["grid_shape"] == [4, 4]
    assert config["mixing"]["gossip_steps"] == 3
    assert config["free"]["rounds"] == 25
    assert config["free"]["num_atoms"] == 64
    assert config["free"]["eta"] == 0.85
    assert config["evaluation"]["every_n_rounds"] == 5


def test_topology_1024_config_changes_only_agent_count_and_implied_grid_shape():
    original = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "topology_gossip_convergence_figure.yaml").read_text(encoding="utf-8")
    )
    scaled = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "topology_gossip_convergence_1024.yaml").read_text(encoding="utf-8")
    )

    assert scaled["line"]["num_agents"] == 1024
    assert scaled["seed_sweep"] == original["seed_sweep"]
    assert scaled["mixing"] == original["mixing"]
    assert scaled["free"] == original["free"]
    assert scaled["evaluation"] == original["evaluation"]
    assert scaled["visualization"] == original["visualization"]
    for key in (
        "mode",
        "dimension",
        "domain",
        "local_support_size_train",
        "local_support_size_eval",
        "endpoint_min_separation",
    ):
        assert scaled["line"][key] == original["line"][key]
    original_topologies = {item["name"]: item for item in original["topologies"]}
    scaled_topologies = {item["name"]: item for item in scaled["topologies"]}
    assert scaled_topologies["grid"]["grid_shape"] == [32, 32]
    assert {key: value for key, value in scaled_topologies["grid"].items() if key != "grid_shape"} == {
        key: value for key, value in original_topologies["grid"].items() if key != "grid_shape"
    }
    for name in set(original_topologies) - {"grid"}:
        assert scaled_topologies[name] == original_topologies[name]
