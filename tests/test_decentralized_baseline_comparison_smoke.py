import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_baseline_script():
    module_path = PROJECT_ROOT / "scripts" / "run_decentralized_baseline_comparison.py"
    spec = importlib.util.spec_from_file_location("run_decentralized_baseline_comparison", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_decentralized_baseline_comparison_quick_writes_staging_outputs(tmp_path):
    output_dir = tmp_path / "baseline_comparison"

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_decentralized_baseline_comparison.py",
            "--config",
            "configs/decentralized_baseline_comparison_quick.yaml",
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
    assert Path(summary["metrics"]).is_file()
    assert Path(summary["csv"]).is_file()
    assert Path(summary["latex_table"]).is_file()
    assert Path(summary["resolved_config"]).is_file()

    metrics = json.loads(Path(summary["metrics"]).read_text(encoding="utf-8"))
    assert metrics["experiment"] == "decentralized_baseline_comparison"
    assert metrics["measure_setting"]["num_measures"] == 15
    assert metrics["graph"]["topology"] == "exponential"
    expected = {
        "ours_decentralized_free_support_itg",
        "uribe_2018_distributed_agd",
        "dvurechenskii_2018_apdsgd",
        "kroshnin_2019_accelerated_dual",
        "baheri_2025_log_gossip_sinkhorn",
    }
    assert expected == {item["method_id"] for item in metrics["runs"]}

    with Path(summary["csv"]).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert expected == {row["method_id"] for row in rows}
    assert all(float(row["final_wb_objective"]) >= 0.0 for row in rows)

    latex = Path(summary["latex_table"]).read_text(encoding="utf-8")
    assert "\\begin{table*}" in latex
    assert "15 truncated Gaussian measures" in latex
    assert "exponential communication network" in latex


def test_decentralized_baseline_formal_config_preserves_figure_3_setting():
    config_path = PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_500.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["measure_setting"]["num_measures"] == 15
    assert config["measure_setting"]["local_support_size_train"] == 64
    assert config["measure_setting"]["local_support_size_eval"] == 256
    assert config["fixed_support"]["grid_shape"] == [8, 8]
    assert config["graph"]["topology"] == "exponential"
    assert config["budget"]["rounds"] == 500
    assert config["budget"]["gossip_steps"] == 3
    assert config["budget"]["convergence"] == {
        "enabled": False,
        "metric": "successive_update_residual",
        "tolerance": 1.0e-6,
        "patience": 2,
        "min_rounds": 1,
    }
    assert all(item["enabled"] for item in config["baselines"].values())


def test_decentralized_baseline_1024_config_changes_only_scale_and_execution_controls():
    original = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_500.yaml").read_text(encoding="utf-8")
    )
    scaled = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_1024.yaml").read_text(encoding="utf-8")
    )

    assert scaled["measure_setting"]["num_measures"] == 1024
    assert scaled["seed_sweep"] == {"seeds": [3407, 3419, 3431, 3443, 3457]}
    for key in ("fixed_support", "graph", "budget", "baselines", "evaluation"):
        assert scaled[key] == original[key]
    for key in (
        "dimension",
        "domain",
        "local_support_size_train",
        "local_support_size_eval",
        "center_radius_fraction",
        "center_jitter_fraction",
        "std_major_fraction",
        "std_minor_fraction",
    ):
        assert scaled["measure_setting"][key] == original["measure_setting"][key]
    assert scaled["execution"] == {
        "num_workers": 32,
        "ot_num_threads": 1,
        "method_schedule": "sequential",
        "ordered_agent_reduction": True,
        "compute_gossip_equivalence": False,
    }

    resolved = _load_baseline_script()._resolve_config(scaled)
    assert resolved["measure_setting"]["num_measures"] == 1024
    assert resolved["claim_tier"] == "reproduction_variant"
