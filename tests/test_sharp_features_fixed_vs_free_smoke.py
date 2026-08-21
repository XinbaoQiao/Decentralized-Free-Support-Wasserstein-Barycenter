import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

import run_sharp_features_fixed_vs_free as sharp_runner  # noqa: E402


def test_objective_evaluation_is_identical_with_ordered_parallel_workers():
    measures = [
        sharp_runner.DiscreteMeasure(
            support=np.array([[0.0, float(index)], [1.0, float(index)]], dtype=np.float64),
            weights=np.array([0.25, 0.75], dtype=np.float64),
        )
        for index in range(4)
    ]
    kwargs = {
        "support": np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64),
        "weights": np.array([0.5, 0.5], dtype=np.float64),
        "measures": measures,
        "num_iter_max": 100000,
        "num_threads": 1,
    }

    serial = sharp_runner._average_emd2_objective(**kwargs, num_workers=1)
    parallel = sharp_runner._average_emd2_objective(**kwargs, num_workers=2)

    assert parallel == serial


def test_fixed_stage_parser_preserves_exact_staged_schedule_and_rejects_mismatch():
    stages = sharp_runner._resolve_fixed_optimization_stages(
        [
            {"rounds": 80, "step_size": 0.02, "initial_weights_source": "uniform"},
            {"rounds": 40, "step_size": 0.05, "initial_weights_source": "previous_consensus"},
            {"rounds": 20, "step_size": 0.05, "initial_weights_source": "previous_consensus"},
            {"rounds": 20, "step_size": 0.05, "initial_weights_source": "previous_node"},
            {"rounds": 840, "step_size": 0.02, "initial_weights_source": "previous_node"},
        ],
        total_rounds=1000,
        default_step_size=0.02,
    )

    assert [(stage["rounds"], stage["step_size"], stage["initial_weights_source"]) for stage in stages] == [
        (80, 0.02, "uniform"),
        (40, 0.05, "previous_consensus"),
        (20, 0.05, "previous_consensus"),
        (20, 0.05, "previous_node"),
        (840, 0.02, "previous_node"),
    ]
    with pytest.raises(ValueError, match="must equal fixed.rounds"):
        sharp_runner._resolve_fixed_optimization_stages(
            [{"rounds": 2, "step_size": 0.02, "initial_weights_source": "uniform"}],
            total_rounds=3,
            default_step_size=0.02,
        )


def test_fixed_stage_runner_keeps_global_rounds_and_no_round_history():
    measures = [
        sharp_runner.DiscreteMeasure(
            support=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64),
            weights=np.array([0.5, 0.5], dtype=np.float64),
        ),
        sharp_runner.DiscreteMeasure(
            support=np.array([[0.0, 1.0], [1.0, 1.0]], dtype=np.float64),
            weights=np.array([0.5, 0.5], dtype=np.float64),
        ),
    ]
    result = sharp_runner._run_fixed_support_stages(
        measures=measures,
        fixed_support=np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            dtype=np.float64,
        ),
        mixing_matrix=np.full((2, 2), 0.5, dtype=np.float64),
        gossip_steps=1,
        fixed_config={
            "optimizer": "exponentiated_gradient",
            "require_emd_dual": True,
            "allow_debug_fallback": False,
            "min_weight": 1.0e-300,
            "emd_num_iter_max": 100000,
            "optimization_stages": [
                {"rounds": 1, "step_size": 0.02, "initial_weights_source": "uniform"},
                {"rounds": 1, "step_size": 0.05, "initial_weights_source": "previous_consensus"},
                {"rounds": 1, "step_size": 0.05, "initial_weights_source": "previous_node"},
            ],
        },
        execution_config={"num_workers": 1, "ot_num_threads": 1},
    )

    assert result["final_round_idx"] == 3
    assert result["round_results_retained"] == 0
    assert [(stage["round_idx_start"], stage["round_idx_end_exclusive"]) for stage in result["optimization_stages"]] == [
        (0, 1),
        (1, 2),
        (2, 3),
    ]
    assert [stage["initial_weights_shape"] for stage in result["optimization_stages"]] == [None, [4], [2, 4]]
    assert all(stage["round_results_retained"] == 0 for stage in result["optimization_stages"])


def test_figure_label_prefers_display_round_over_final_round():
    figure, axis = plt.subplots()
    sharp_runner._draw_metric_line(axis, {"params": {"rounds": 20}, "display_round": 10})
    assert [text.get_text() for text in axis.texts] == ["Round 10"]
    plt.close(figure)



def test_1024_agents_keep_independent_lines_and_render_all_agents():
    kwargs = {
        "dimension": 2,
        "local_support_size_train": 3,
        "local_support_size_eval": 4,
        "data_seed": 10,
        "train_sample_seed": 3408,
        "eval_sample_seed": 3409,
        "domain": [[-3.0, -3.0], [3.0, 3.0]],
        "endpoint_min_separation": 0.08,
        "endpoint_sampler": "independent_uniform",
    }
    paper = sharp_runner.make_claici_random_lines_dataset(num_agents=10, **kwargs)
    scaled = sharp_runner.make_claici_random_lines_dataset(num_agents=1024, **kwargs)

    paper_endpoints = np.asarray(paper.metadata["parameters"]["endpoints"], dtype=np.float64)
    scaled_parameters = scaled.metadata["parameters"]
    endpoints = np.asarray(scaled_parameters["endpoints"], dtype=np.float64)

    assert endpoints.shape == (1024, 2, 2)
    np.testing.assert_array_equal(endpoints[:10], paper_endpoints)
    assert np.unique(endpoints.reshape(1024, -1), axis=0).shape[0] == 1024
    assert not np.array_equal(endpoints[10:20], endpoints[:10])
    assert scaled.metadata["num_agents"] == 1024
    assert "num_source_templates" not in scaled.metadata
    assert "source_template_endpoints" not in scaled_parameters
    assert "agent_template_indices" not in scaled_parameters
    assert "source_template_assignment" not in scaled_parameters
    np.testing.assert_array_equal(sharp_runner._dataset_line_endpoints(scaled), endpoints)
    np.testing.assert_array_equal(
        sharp_runner._display_line_endpoints(scaled, max_count=1024, selection="first"),
        endpoints,
    )

    for agent_idx in range(10):
        np.testing.assert_array_equal(
            scaled.train_measures[agent_idx].support, paper.train_measures[agent_idx].support
        )
        np.testing.assert_array_equal(
            scaled.eval_measures[agent_idx].support, paper.eval_measures[agent_idx].support
        )

    for agent_idx, measure in enumerate(scaled.train_measures[:32]):
        start, end = endpoints[agent_idx]
        direction = end - start
        offsets = measure.support - start
        residual = np.abs(offsets[:, 0] * direction[1] - offsets[:, 1] * direction[0])
        assert float(np.max(residual)) <= 1.0e-12


def test_line_endpoint_display_selector_is_visualization_only():
    endpoints = np.array(
        [
            [[0.0, 0.0], [1.0, 0.0]],
            [[0.0, 1.0], [1.0, 1.0]],
        ],
        dtype=np.float64,
    )
    dataset = sharp_runner.make_claici_random_lines_dataset(
        num_agents=2,
        local_support_size_train=1,
        local_support_size_eval=1,
    )
    dataset.metadata["parameters"] = {"endpoints": endpoints.tolist()}

    np.testing.assert_array_equal(sharp_runner._dataset_line_endpoints(dataset), endpoints)
    np.testing.assert_array_equal(
        sharp_runner._display_line_endpoints(dataset, max_count=10, selection="first"),
        endpoints,
    )
    with pytest.raises(ValueError, match="max_count must be positive"):
        sharp_runner._display_line_endpoints(dataset, max_count=0, selection="first")
    with pytest.raises(ValueError, match="selection must be first"):
        sharp_runner._display_line_endpoints(dataset, max_count=1, selection="random")


def test_formal_1024_config_only_changes_agent_count_output_and_execution():
    figure_config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "sharp_features_fixed_vs_free_figure.yaml").read_text(encoding="utf-8")
    )
    formal_config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "sharp_features_fixed_vs_free_formal_1024.yaml").read_text(encoding="utf-8")
    )
    assert figure_config["line"]["num_agents"] == 10
    assert formal_config["line"]["num_agents"] == 1024
    assert "num_source_templates" not in formal_config["line"]
    assert formal_config["claim_tier"] == "reproduction_variant"
    assert formal_config["execution"] == {
        "num_workers": 32,
        "ot_num_threads": 1,
        "compute_gossip_equivalence": False,
    }
    for config in (figure_config, formal_config):
        visualization = config["visualization"]
        assert visualization["cmap"] == "Reds"
        assert visualization["result_color"] == "#ff1f1f"
        assert visualization["source_line_color"] == "#111827"
        assert visualization["source_line_max_count"] == 1024
        assert visualization["source_line_selection"] == "first"
        config.pop("output_dir")
        config.pop("execution")
        config["line"].pop("num_agents")
    assert formal_config == figure_config

def test_formal_10_and_1024_configs_differ_only_by_agent_count_and_output():
    low = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "sharp_features_fixed_vs_free_formal_10.yaml").read_text(encoding="utf-8")
    )
    scaled = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "sharp_features_fixed_vs_free_formal_1024.yaml").read_text(encoding="utf-8")
    )
    assert low["line"]["num_agents"] == 10
    assert scaled["line"]["num_agents"] == 1024
    for config in (low, scaled):
        config.pop("output_dir")
        config["line"].pop("num_agents")
    assert low == scaled


def test_sharp_features_fixed_vs_free_quick_config_writes_outputs_and_honors_overrides(tmp_path):
    output_dir = tmp_path / "sharp_outputs"

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_sharp_features_fixed_vs_free.py",
            "--config",
            "configs/sharp_features_fixed_vs_free_quick.yaml",
            "--output-dir",
            str(output_dir),
            "--override",
            "seed=123",
            "--override",
            "line.local_support_size_train=5",
            "--override",
            "line.local_support_size_eval=7",
            "--override",
            "fixed.rounds=1",
            "--override",
            "free.rounds=2",
            "--override",
            "centralized.rounds=2",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    figure_path = Path(summary["figure"])
    metrics_path = Path(summary["metrics"])
    resolved_path = Path(summary["resolved_config"])

    assert figure_path == output_dir / "sharp_features_fixed_vs_free.png"
    assert metrics_path == output_dir / "sharp_features_fixed_vs_free_metrics.json"
    assert resolved_path == output_dir / "resolved_config.yaml"
    assert figure_path.is_file()
    assert metrics_path.is_file()
    assert resolved_path.is_file()

    with Image.open(figure_path) as image:
        assert image.size[0] > 100
        assert image.size[1] > 100

    resolved = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    assert resolved["seed"] == 123
    assert resolved["line"]["mode"] == "claici_random_lines"
    assert resolved["line"]["local_support_size_train"] == 5
    assert resolved["line"]["local_support_size_eval"] == 7
    assert resolved["output_dir"] == str(output_dir)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["resolved_config"] == resolved
    assert metrics["claim_tier"] == "proxy_diagnostic"
    assert metrics["execution"] == {
        "num_workers": 1,
        "ot_num_threads": 1,
        "compute_gossip_equivalence": True,
    }
    assert metrics["seeds"]["base"] == 123
    assert metrics["line"]["mode"] == "claici_random_lines"
    assert metrics["line"]["local_support_size_train"] == 5
    assert metrics["line"]["local_support_size_eval"] == 7
    assert metrics["methods"]["fixed"]["support_count"] == 16
    assert metrics["methods"]["free"]["support_count"] == 4
    assert metrics["methods"]["centralized"]["support_count"] == 4
    assert metrics["methods"]["fixed"]["payload_dim"] == 16
    assert metrics["methods"]["free"]["payload_dim"] == 8
    assert metrics["methods"]["centralized"]["payload_dim"] == 8
    assert metrics["methods"]["fixed"]["objective"]["eval_emd"] >= 0.0
    assert metrics["methods"]["free"]["objective"]["eval_emd"] >= 0.0
    assert metrics["methods"]["centralized"]["objective"]["eval_emd"] >= 0.0
    assert metrics["methods"]["fixed"]["fixed_support_fixed_error"] == 0.0
    assert metrics["methods"]["fixed"]["final_round"] == 1
    assert metrics["methods"]["fixed"]["display_round"] == 1
    assert metrics["methods"]["fixed"]["round_results_retained"] == 0
    assert metrics["methods"]["free"]["final_round"] == 2
    assert metrics["methods"]["free"]["display_round"] == 1
    assert metrics["methods"]["centralized"]["final_round"] == 2
    assert metrics["methods"]["centralized"]["display_round"] == 1
    assert metrics["artifacts"]["state_role"] == "optimization_final_state"
    assert metrics["figure_artifacts"]["state_role"] == "paper_display_state"
    assert metrics["figure_artifacts"]["free_round"] == 1
    assert metrics["figure_artifacts"]["centralized_round"] == 1
    assert metrics["figure_artifacts"]["free_support"] == metrics["figure_artifacts"]["free_support_round1"]
    assert metrics["figure_artifacts"]["centralized_support"] == metrics["figure_artifacts"][
        "centralized_support_round1"
    ]
    assert metrics["methods"]["free"]["mobility"]["max_displacement"] >= 0.0
    assert metrics["methods"]["centralized"]["mobility"]["max_displacement"] >= 0.0
    assert metrics["methods"]["fixed"]["communication"]["communication_scalars"] > 0
    assert metrics["methods"]["free"]["communication"]["communication_scalars"] > 0
    assert metrics["methods"]["centralized"]["communication"]["communication_scalars"] > 0
    assert metrics["methods"]["fixed"]["computation"]["ot_cost_matrix_entries"] > 0
    assert metrics["methods"]["free"]["computation"]["ot_cost_matrix_entries"] > 0
    assert metrics["methods"]["centralized"]["computation"]["ot_cost_matrix_entries"] > 0
