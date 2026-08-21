import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXISTING_METHOD_IDS = (
    "ours_decentralized_free_support_itg",
    "uribe_2018_distributed_agd",
    "dvurechenskii_2018_apdsgd",
    "kroshnin_2019_accelerated_dual",
    "baheri_2025_log_gossip_sinkhorn",
)
A2DWB_METHOD_ID = "zhang_2023_a2dwb"


def _load_runner_module():
    path = PROJECT_ROOT / "scripts" / "run_decentralized_baseline_comparison.py"
    spec = importlib.util.spec_from_file_location("run_decentralized_baseline_comparison", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a2dwb_is_disabled_by_default_for_existing_figure_configs():
    raw = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_1024.yaml").read_text(
            encoding="utf-8"
        )
    )

    resolved = _load_runner_module()._resolve_config(raw)

    assert resolved["baselines"][A2DWB_METHOD_ID]["enabled"] is False


def test_formal_added_baseline_config_fails_closed_without_qualification_artifact():
    config = yaml.safe_load(
        (
            PROJECT_ROOT / "configs" / "decentralized_baseline_added_algorithms_1024.yaml"
        ).read_text(encoding="utf-8")
    )
    baseline = dict(config["baselines"][A2DWB_METHOD_ID])
    baseline["gamma_qualification_artifact"] = (
        "outputs/figure3_added_baselines/a2dwb_calibration/"
        "definitely_missing_test_qualification.json"
    )

    with pytest.raises(ValueError, match="qualification artifact is missing"):
        _load_runner_module()._validate_a2dwb_training_qualification(
            config=config,
            baseline_config=baseline,
            required=bool(baseline.pop("require_training_qualification")),
            artifact_value=baseline.pop("gamma_qualification_artifact"),
        )


def test_a2dwb_can_be_explicitly_selected_through_the_baseline_runner(tmp_path):
    output_dir = tmp_path / "a2dwb"
    command = [
        sys.executable,
        "scripts/run_decentralized_baseline_comparison.py",
        "--config",
        "configs/decentralized_baseline_comparison_quick.yaml",
        "--output-dir",
        str(output_dir),
        "--override",
        "budget.rounds=2",
        "--override",
        f"baselines.{A2DWB_METHOD_ID}.enabled=true",
        "--override",
        f"baselines.{A2DWB_METHOD_ID}.regularization=0.2",
        "--override",
        f"baselines.{A2DWB_METHOD_ID}.step_size=0.01",
        "--override",
        f"baselines.{A2DWB_METHOD_ID}.batch_size=4",
    ]
    for method_id in EXISTING_METHOD_IDS:
        command.extend(["--override", f"baselines.{method_id}.enabled=false"])

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    metrics = json.loads(Path(summary["metrics"]).read_text(encoding="utf-8"))
    assert [run["method_id"] for run in metrics["runs"]] == [A2DWB_METHOD_ID]
    run = metrics["runs"][0]
    assert run["extra"]["claim_tier"] == "controlled-baseline"
    assert run["extra"]["completed_rounds"] == 2
    assert run["communication"]["node_activations"] == 30
    assert run["trajectory"]["rounds"] == [0, 1, 2]
