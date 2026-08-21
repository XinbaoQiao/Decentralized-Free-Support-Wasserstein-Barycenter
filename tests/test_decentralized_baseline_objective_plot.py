import importlib.util
import json
from pathlib import Path
from typing import cast

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.offsetbox import AnnotationBbox
from matplotlib.patches import FancyArrowPatch
from matplotlib.text import Text
import numpy as np
from PIL import Image

from provenance_chain_fixture import attach_five_seed_provenance


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_plot_module():
    path = PROJECT_ROOT / "scripts" / "plot_decentralized_baseline_objective_curves.py"
    spec = importlib.util.spec_from_file_location("plot_decentralized_baseline_objective_curves", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _metrics(seed: int, runtimes: dict[str, float], *, timing: bool = False) -> dict:
    method_ids = [
        "ours_decentralized_free_support_itg",
        "uribe_2018_distributed_agd",
        "dvurechenskii_2018_apdsgd",
        "kroshnin_2019_accelerated_dual",
    ]
    final_round = 5 if timing else 25
    rounds = list(range(1, final_round + 1))
    convergence_policy = {
        "enabled": timing,
        "metric": "objective_change",
        "tolerance": 1.0e-5,
        "patience": 5,
        "min_rounds": 1,
    }
    baselines = {method_id: {} for method_id in method_ids}
    baselines["baheri_2025_log_gossip_sinkhorn"] = {"enabled": not timing}
    resolved_config = {
        "seed": seed,
        "budget": {"convergence": convergence_policy},
        "baselines": baselines,
    }
    if timing:
        resolved_config["budget"]["convergence"]["enabled"] = True
    return {
        "resolved_config": resolved_config,
        "thread_environment": {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        },
        "convergence_policy": convergence_policy,
        "common_initialization": {"initial_wb_objective": 0.24},
        "runs": [
            {
                "method_id": method_id,
                "trajectory": {
                    "rounds": rounds,
                    "objective_values": [
                        0.24 - 0.002 * index - 0.01 * min(round_idx, 5) for round_idx in rounds
                    ],
                },
                "runtime": {"total_seconds": runtimes[method_id]},
                "communication": {
                    "rounds": final_round,
                    "communication_bytes": final_round * (index + 1) * 1_000,
                    "communication_scalars": final_round * (index + 1) * 125,
                },
                "computation": {
                    "rounds": final_round,
                    "training_cost_entries": final_round * (index + 1) * 2_000,
                    "objective_cost_entries": final_round * (index + 1) * 2_000,
                },
                "extra": {
                    "completed_rounds": final_round,
                    "converged": False,
                    "stopping_reason": "max_rounds",
                },
            }
            for index, method_id in enumerate(method_ids)
        ],
    }


def _metrics_with_controlled_adaptations(seed: int, runtimes: dict[str, float]) -> dict:
    payload = _metrics(seed, runtimes)
    payload["resolved_config"]["baselines"]["zhang_2023_a2dwb"] = {"enabled": True}
    payload["resolved_config"]["baselines"]["baheri_2025_log_gossip_sinkhorn"].update(
        {
            "initialization": "shared_uniform",
            "inner_objective_monitoring_round_limit": 1_475.0,
        }
    )
    controlled = (
        ("baheri_2025_log_gossip_sinkhorn", 0.185),
        ("zhang_2023_a2dwb", 0.205),
    )
    for method_id, initial_value in controlled:
        rounds = list(range(26))
        objective_values = [
            initial_value - 0.0015 * min(round_idx, 12) for round_idx in rounds
        ]
        if method_id == "baheri_2025_log_gossip_sinkhorn":
            objective_values[0] = 0.24
            cumulative_messages = [236 * round_idx for round_idx in rounds]
            communication = {
                "num_directed_messages_per_gossip": 4,
                "communication_scalars": 236 * 25 * 3,
                "communication_bytes": 236 * 25 * 3 * 8,
                "communication_round_equivalents": 59.0 * 25,
            }
        else:
            cumulative_messages = [4 * (round_idx + 1) for round_idx in rounds]
            communication = {
                "num_directed_messages_per_sweep": 4,
                "initialization_directed_messages": 4,
                "communication_scalars": 4 * 26 * 3,
                "communication_bytes": 4 * 26 * 3 * 8,
            }
        trajectory = {
            "rounds": rounds,
            "objective_values": objective_values,
            "cumulative_directed_messages": cumulative_messages,
            "cumulative_communication_scalars": [
                message_count * 3 for message_count in cumulative_messages
            ],
            "cumulative_compute_cost_entries": [
                10 + 20 * round_idx for round_idx in rounds
            ],
            "cumulative_runtime_seconds": [
                0.1 + 0.2 * round_idx for round_idx in rounds
            ],
        }
        if method_id == "baheri_2025_log_gossip_sinkhorn":
            trace_rounds = list(range(59 * 25 + 1))
            trace_values = [objective_values[0]]
            for outer_round in range(1, 26):
                previous = objective_values[outer_round - 1]
                current = objective_values[outer_round]
                trace_values.extend(
                    previous + (current - previous) * inner_step / 59.0
                    for inner_step in range(1, 60)
                )
            trajectory["cumulative_communication_rounds"] = [
                float(59 * outer_round) for outer_round in rounds
            ]
            trajectory["communication_checkpoints"] = {
                "schema": "baheri_post_gossip_objective_trace_v2",
                "rounds": trace_rounds,
                "objective_values": trace_values,
                "consensus_residual": [0.0] * len(trace_rounds),
                "native_outer_rounds": [
                    0 if display_round == 0 else (display_round - 1) // 59 + 1
                    for display_round in trace_rounds
                ],
                "phases": [
                    "initial" if display_round == 0 else "inner_gossip"
                    for display_round in trace_rounds
                ],
                "inner_steps": [
                    0 if display_round == 0 else (display_round - 1) % 59 + 1
                    for display_round in trace_rounds
                ],
                "terminal_outer_checkpoint": [
                    display_round % 59 == 0 for display_round in trace_rounds
                ],
                "cumulative_directed_messages": [
                    4 * display_round for display_round in trace_rounds
                ],
                "objective_evaluation_seconds": [0.01] * len(trace_rounds),
                "objective_source": "fixed_support_eval_emd",
                "readout_type": "offline_network_mean",
                "centralized_at_evaluation": True,
                "fed_back_into_algorithm": False,
                "additional_diagnostic_evaluation_overhead_excluded_from_algorithm_runtime": True,
            }
        payload["runs"].append(
            {
                "method_id": method_id,
                "trajectory": trajectory,
                "runtime": {"total_seconds": 1.0},
                "communication": {"rounds": 25, **communication},
                "computation": {"rounds": 25},
                "extra": {
                    "claim_tier": "controlled-baseline",
                    "readout_type": "offline_network_mean",
                    "centralized_at_evaluation": True,
                    "completed_rounds": 25,
                    **(
                        {
                            "actual_inner_steps_per_round": [59] * 25,
                            "active_broadcasts_per_round": [1024] * 25,
                            "converged": True,
                            "convergence_metric": "projective_log_scaling_residual",
                            "stopping_reason": "projective_log_scaling_residual_tolerance",
                            "outer_stopping_semantics": {
                                "post_stop_updates": False,
                            },
                        }
                        if method_id == "baheri_2025_log_gossip_sinkhorn"
                        else {}
                    ),
                },
            }
        )
    return payload


def _baheri_inner_diagnostic_metrics(formal_metrics: dict) -> dict:
    seed = int(formal_metrics["resolved_config"]["seed"])
    resolved_config = json.loads(
        json.dumps(formal_metrics["resolved_config"])
    )
    resolved_config["claim_tier"] = "controlled_baseline_diagnostic"
    resolved_config["budget"]["rounds"] = 3
    resolved_config["baselines"]["baheri_2025_log_gossip_sinkhorn"][
        "inner_objective_monitoring_round_limit"
    ] = 177

    formal_baheri = next(
        run
        for run in formal_metrics["runs"]
        if run["method_id"] == "baheri_2025_log_gossip_sinkhorn"
    )
    outer_values = [
        float(value)
        for value in formal_baheri["trajectory"]["objective_values"][:4]
    ]
    trace_values = [outer_values[0]]
    phases = ["initial"]
    inner_steps = [0]
    native_outer_rounds = [0]
    terminal = [True]
    for outer_round in range(1, 4):
        event_value = outer_values[outer_round - 1] + 0.012
        for inner_step in range(1, 60):
            remaining_fraction = float(59 - inner_step) / 59.0
            trace_values.append(
                outer_values[outer_round]
                + (event_value - outer_values[outer_round])
                * remaining_fraction**2
            )
            phases.append("inner_gossip")
            inner_steps.append(inner_step)
            native_outer_rounds.append(outer_round)
            terminal.append(inner_step == 59)

    trace_rounds = list(range(178))
    return {
        "resolved_config": resolved_config,
        "thread_environment": {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        },
        "common_initialization": dict(formal_metrics["common_initialization"]),
        "runs": [
            {
                "method_id": "baheri_2025_log_gossip_sinkhorn",
                "trajectory": {
                    "rounds": [0, 1, 2, 3],
                    "objective_values": outer_values,
                    "communication_checkpoints": {
                        "schema": "baheri_post_gossip_objective_trace_v2",
                        "rounds": trace_rounds,
                        "objective_values": trace_values,
                        "consensus_residual": [0.0] * len(trace_rounds),
                        "native_outer_rounds": native_outer_rounds,
                        "phases": phases,
                        "inner_steps": inner_steps,
                        "terminal_outer_checkpoint": terminal,
                        "cumulative_directed_messages": [
                            4 * display_round for display_round in trace_rounds
                        ],
                        "objective_evaluation_seconds": [0.01]
                        * len(trace_rounds),
                        "objective_source": "fixed_support_eval_emd",
                        "readout_type": "offline_network_mean",
                        "centralized_at_evaluation": True,
                        "fed_back_into_algorithm": False,
                        "monitoring_round_limit": 177.0,
                        "additional_diagnostic_evaluation_overhead_excluded_from_algorithm_runtime": True,
                    },
                },
                "runtime": {
                    "total_seconds": 1.0,
                    "monitored_checkpoint_objective_evaluation_seconds": 1.78,
                    "additional_diagnostic_objective_evaluation_seconds": 1.74,
                    "additional_diagnostic_objective_overhead_excluded": True,
                },
                "communication": {
                    "rounds": 3,
                    "num_directed_messages_per_gossip": 4,
                },
                "computation": {
                    "rounds": 3,
                    "objective_cost_entries_per_evaluation": 10,
                    "monitored_checkpoint_eval_count": 178,
                    "reused_formal_outer_eval_count": 4,
                    "additional_diagnostic_eval_count": 174,
                    "additional_diagnostic_objective_cost_entries": 1740,
                    "additional_diagnostic_objective_cost_excluded_from_algorithm_resources": True,
                },
                "extra": {
                    "actual_inner_steps_per_round": [59, 59, 59],
                    "active_broadcasts_per_round": [1024, 1024, 1024],
                },
            }
        ],
        "seed": seed,
    }


def _attach_protocol_v2_provenance(
    curve_paths: list[Path],
    timing_paths: list[Path],
) -> dict:
    attach_five_seed_provenance(curve_paths, timing_paths)
    first_payload = json.loads(curve_paths[0].read_text(encoding="utf-8"))
    qualification = first_payload["provenance_root"]["qualification"]
    amendment = {
        "schema": "a2dwb_post_formal_protocol_amendment_provenance_v1",
        "id": "a2dwb_cancellation_ratio_category_error_amendment_v1",
        "status": "post_formal_protocol_amendment",
        "legacy_gate": "cancellation_ratio_bounded",
        "replacement_gate": "softmax_reconstruction_error_bounded",
        "reason": (
            "the legacy elementwise cancellation ratio is a state-decomposition "
            "condition proxy, not a measured floating-point reconstruction error"
        ),
        "gamma_reopened": False,
        "screening_or_ranking_reopened": False,
        "legacy_formal_metrics_reused_as_pass_evidence": False,
        "qualification": dict(qualification),
        "numerical_audit_protocol": "a2dwb_softmax_centered_extended_precision_v2",
        "numerical_audit_thresholds": {
            "max_expression_relative_error": 1.0e-12,
            "max_softmax_input_reconstruction_error": 1.0e-12,
            "max_primal_weight_l1_reconstruction_error": 1.0e-12,
        },
        "reference_precision": {
            "dtype": "longdouble",
            "bits": 64,
            "float64_bits": 53,
            "eps": 1.0e-19,
        },
        "failed_formal_manifest": {
            "artifact": str(curve_paths[0].parent / "legacy_failed_manifest.json"),
            "sha256": "a" * 64,
            "source_contract_sha256": "b" * 64,
            "legacy_qualification_sha256": "c" * 64,
            "failed_seeds": [3431, 3457],
            "legacy_failure_gate": "cancellation_ratio_bounded",
            "legacy_metrics_reused_as_pass_evidence": False,
        },
    }
    for curve_path in curve_paths:
        payload = json.loads(curve_path.read_text(encoding="utf-8"))
        payload["provenance_root"]["protocol_amendment"] = amendment
        curve_path.write_text(json.dumps(payload), encoding="utf-8")
    return amendment


def test_multiseed_figure_uses_exact_convergence_time_matching_colors_and_clickable_legend(tmp_path):
    module = _load_plot_module()
    assert module.draw_figure7_style_bar_axis.__module__ == "decentralized_wb.figure7_bar"
    first_timing = {
        "ours_decentralized_free_support_itg": 12.0,
        "uribe_2018_distributed_agd": 8.0,
        "dvurechenskii_2018_apdsgd": 10.0,
        "kroshnin_2019_accelerated_dual": 6.0,
    }
    second_timing = {method_id: value + 2.0 for method_id, value in first_timing.items()}
    full_runtime = {method_id: value * 10.0 for method_id, value in first_timing.items()}
    metric_paths = []
    timing_paths = []
    for index, (seed, timing_values) in enumerate(((101, first_timing), (202, second_timing))):
        metric_path = tmp_path / f"seed_{index}_curve.json"
        metric_path.write_text(json.dumps(_metrics(seed, full_runtime)), encoding="utf-8")
        metric_paths.append(metric_path)
        timing_path = tmp_path / f"seed_{index}_timing.json"
        timing_path.write_text(json.dumps(_metrics(seed, timing_values, timing=True)), encoding="utf-8")
        timing_paths.append(timing_path)

    summary_path = tmp_path / "summary.json"
    figure_path = module.save_figure(
        metric_paths,
        tmp_path,
        timing_metrics_paths=timing_paths,
        summary_output=summary_path,
    )

    assert figure_path.is_file()
    assert figure_path.with_suffix(".pdf").is_file()
    paper_tex = tmp_path / module.PAPER_TEX_FILENAME
    assert paper_tex.is_file()
    paper_text = paper_tex.read_text(encoding="utf-8")
    assert "includegraphics[width=#1]" in paper_text
    assert "0.755\\BaselineObjectiveW" in paper_text
    assert "stable relative-minimum-gap convergence round" in paper_text
    assert "\\BaselineObjectiveLegend" in paper_text
    assert "pattern=north east lines" in paper_text
    assert "pattern=crosshatch" in paper_text
    assert "filldraw[fill=#1,draw=BaselineRefGray" in paper_text
    assert "pattern=north east lines,pattern color=white" in paper_text
    assert paper_text.count("opacity=0.22,line width=5pt") == 4
    assert "\\usetikzlibrary{calc,patterns}" in paper_text
    assert "\\providecommand{\\BaselineLegendTriangle}" in paper_text
    assert "\\" in paper_text
    assert paper_text.count(r"\\\noalign{\vskip0.45em}") == 3
    assert r"\\[0.45em]" not in paper_text
    assert "\\cref{alg:interpolation_then_gossip}" in paper_text
    assert "\\citet{8619160}" in paper_text
    assert "\\citet{NEURIPS2018_161882dd}" in paper_text
    assert "\\citet{pmlr-v97-kroshnin19a}" in paper_text
    assert r"\providecolor{BaselineUribeFigureColor}{HTML}{0072B2}" in paper_text
    assert r"\providecolor{BaselineDvureFigureColor}{HTML}{D55E00}" in paper_text
    assert "\\resizebox" not in paper_text
    with Image.open(figure_path) as image:
        assert image.width > 2.5 * image.height

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["num_seeds"] == 2
    assert summary["convergence_definition"]["metric"] == (
        "stable_relative_gap_to_run_minimum"
    )
    assert "baheri_curve_grid" not in summary["convergence_definition"]
    assert "no new timing rerun" in summary["convergence_time_measurement"]
    assert "not time to a common WB-objective target" in summary["convergence_time_comparison_scope"]
    assert "fixed order" in summary["convergence_time_remaining_caveat"]
    assert summary["timing_thread_environment"] == module.EXPECTED_THREAD_ENVIRONMENT
    assert summary["rendering_contract"]["method_colors"] == module.METHOD_COLORS
    assert module.METHOD_COLORS == {
        "ours_decentralized_free_support_itg": "#b23a48",
        "uribe_2018_distributed_agd": "#0072b2",
        "dvurechenskii_2018_apdsgd": "#d55e00",
        "kroshnin_2019_accelerated_dual": "#56b4e9",
    }
    assert summary["rendering_contract"]["curve_markers"] == module.METHOD_MARKERS
    assert len(set(summary["rendering_contract"]["curve_linestyles"].values())) == 4
    assert len(set(summary["rendering_contract"]["runtime_bar_hatches"].values())) == 4
    assert summary["rendering_contract"]["setting_note"] == "1,024 agents; exponential graph"
    assert "not widened" in summary["rendering_contract"]["uncertainty_visibility"]
    objective_comparison = summary["improvement_comparisons"]["wb_objective_at_display_round"]
    assert objective_comparison["round"] == module.DISPLAY_ROUND_LIMIT
    assert objective_comparison["best_baseline_method_id"] == "kroshnin_2019_accelerated_dual"
    assert np.isclose(objective_comparison["relative_reduction_percent"], -3.260869565217394)
    time_comparison = summary["improvement_comparisons"]["estimated_convergence_time"]
    assert time_comparison["best_baseline_method_id"] == "kroshnin_2019_accelerated_dual"
    assert np.isclose(time_comparison["relative_reduction_percent"], -85.71428571428571)
    for method_id, first_value in first_timing.items():
        method = summary["methods"][method_id]
        assert method["convergence_round_samples"] == [5, 5]
        assert method["convergence_time_samples_seconds"] == [first_value, first_value + 2.0]
        method_index = list(module.DECENTRALIZED_METHOD_LABELS).index(method_id) + 1
        expected_bytes = 5 * method_index * 1_000
        expected_scalars = 5 * method_index * 125
        expected_compute = 5 * method_index * 4_000
        assert method["convergence_communication_bytes_samples"] == [expected_bytes, expected_bytes]
        assert method["convergence_communication_bytes_mean"] == expected_bytes
        assert method["convergence_communication_scalars_samples"] == [expected_scalars, expected_scalars]
        assert method["convergence_communication_scalars_mean"] == expected_scalars
        assert method["convergence_compute_cost_entries_samples"] == [expected_compute, expected_compute]
        assert method["convergence_compute_cost_entries_mean"] == expected_compute
        assert method["convergence_time_mean_seconds"] == first_value + 1.0
        assert np.isclose(method["convergence_time_std_seconds"], np.sqrt(2.0))
        assert "horizon lower bound" in method["convergence_time_metric"]
        assert (
            "controlled convergence_timing runtime.total_seconds / completed_rounds"
            in method["convergence_time_source_field"]
        )
        assert "per-round objective evaluation" in method["convergence_time_scope_includes"]
        assert "shared data/support/graph setup" in method["convergence_time_scope_excludes"]

    figure, axis = plt.subplots()
    aggregated = {
        method_id: {
            "convergence_time_mean": float(index + 1),
            "convergence_time_std": 0.0,
            "stable_observed_samples": np.asarray([True]),
        }
        for index, method_id in enumerate(module.DECENTRALIZED_METHOD_LABELS)
    }
    module._draw_convergence_time_axis(axis, aggregated)
    assert axis.get_ylabel() == "Estimated\nTime (s)"
    assert axis.yaxis.label.get_position()[1] == 0.50
    assert axis.yaxis.label.get_fontsize() == module.RUNTIME_AXIS_LABEL_FONTSIZE
    assert axis.get_xticks().size == 0
    assert axis.yaxis.label.get_fontfamily()[0] == module.PAPER_FONT_FAMILY
    assert not axis.spines["bottom"].get_visible()
    assert [item.get_text() for item in axis.texts if item.get_text()] == ["1.0"]
    assert axis.texts[0].get_color() == module.METHOD_COLORS[module.OURS_METHOD_ID]
    improvement_label = cast(
        AnnotationBbox,
        next(item for item in axis.artists if isinstance(item, AnnotationBbox)),
    )
    assert improvement_label.xy[0] == 0.0
    title_row, percentage_box = improvement_label.offsetbox.get_children()
    title_box, arrow_box = title_row.get_children()
    title_text = cast(Text, title_box.get_children()[0])
    percentage_text = cast(Text, percentage_box.get_children()[0])
    assert title_text.get_text() == "Cost"
    assert percentage_text.get_text() == "50.0%"
    assert title_text.get_color() == module.IMPROVEMENT_COLOR
    assert title_text.get_fontsize() == 23.0
    arrow_patch = cast(FancyArrowPatch, arrow_box.get_children()[0])
    assert arrow_patch.get_linewidth() == 2.30
    assert not any(getattr(item, "arrow_patch", None) is not None for item in axis.texts)
    comparison_line = next(
        line
        for line in axis.lines
        if np.asarray(line.get_xdata()).tolist() == [0.0, 1.0]
        and np.asarray(line.get_ydata()).tolist() == [2.0, 2.0]
    )
    assert comparison_line.get_linestyle() != "-"
    comparison_points = cast(
        PathCollection,
        next(
            collection
            for collection in axis.collections
            if np.asarray(cast(PathCollection, collection).get_offsets()).tolist()
            == [[0.0, 1.0], [1.0, 2.0]]
        ),
    )
    assert np.asarray(comparison_points.get_sizes()).tolist() == [54.0]
    assert axis.texts[0].get_transform() == axis.get_yaxis_transform()
    assert [patch.get_hatch() for patch in axis.patches] == [
        module.METHOD_HATCHES[method_id] for method_id in module.DECENTRALIZED_METHOD_LABELS
    ]
    assert [patch.get_facecolor() for patch in axis.patches] == [
        mcolors.to_rgba(module.METHOD_COLORS[method_id]) for method_id in module.DECENTRALIZED_METHOD_LABELS
    ]
    plt.close(figure)


def test_controlled_adaptations_add_six_curves_and_six_matching_timing_bars(tmp_path):
    module = _load_plot_module()
    timing_values = {
        "ours_decentralized_free_support_itg": 12.0,
        "uribe_2018_distributed_agd": 8.0,
        "dvurechenskii_2018_apdsgd": 10.0,
        "kroshnin_2019_accelerated_dual": 6.0,
    }
    curve_paths = []
    timing_paths = []
    diagnostic_paths = []
    for index, seed in enumerate((101, 202, 303, 404, 505)):
        curve_path = tmp_path / f"controlled_curve_{index}.json"
        curve_metrics = _metrics_with_controlled_adaptations(seed, timing_values)
        curve_metrics["resolved_config"]["claim_tier"] = (
            "controlled-baseline-augmented-figure"
        )
        curve_metrics["resolved_config"]["requested_change"] = (
            "add_baheri_v4_and_a2dwb_v1_controlled_objective_curves"
        )
        curve_path.write_text(
            json.dumps(curve_metrics),
            encoding="utf-8",
        )
        curve_paths.append(curve_path)
        diagnostic_path = tmp_path / f"controlled_baheri_inner_{index}.json"
        diagnostic_path.write_text(
            json.dumps(_baheri_inner_diagnostic_metrics(curve_metrics)),
            encoding="utf-8",
        )
        diagnostic_paths.append(diagnostic_path)
        timing_path = tmp_path / f"controlled_timing_{index}.json"
        timing_path.write_text(
            json.dumps(_metrics(seed, timing_values, timing=True)),
            encoding="utf-8",
        )
        timing_paths.append(timing_path)
    amendment = _attach_protocol_v2_provenance(curve_paths, timing_paths)

    no_diagnostic_summary = tmp_path / "without_inner_diagnostics.json"
    module.save_figure(
        curve_paths,
        tmp_path / "without_inner_diagnostics",
        timing_metrics_paths=timing_paths,
        summary_output=no_diagnostic_summary,
        curve_method_ids=module.ALL_PLOTTABLE_METHOD_IDS,
        timing_method_ids=module.ALL_PLOTTABLE_METHOD_IDS,
        show_objective_comparison=False,
    )

    summary_path = tmp_path / "controlled_summary.json"
    figure_path = module.save_figure(
        curve_paths,
        tmp_path,
        timing_metrics_paths=timing_paths,
        summary_output=summary_path,
        curve_method_ids=module.ALL_PLOTTABLE_METHOD_IDS,
        timing_method_ids=module.ALL_PLOTTABLE_METHOD_IDS,
        show_objective_comparison=True,
        baheri_inner_metrics_paths=diagnostic_paths,
    )

    assert figure_path.is_file()
    assert figure_path.with_suffix(".pdf").is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["rendering_contract"]["curve_method_ids"] == list(
        module.ALL_PLOTTABLE_METHOD_IDS
    )
    assert summary["rendering_contract"]["timing_method_ids"] == list(
        module.ALL_PLOTTABLE_METHOD_IDS
    )
    assert summary["rendering_contract"]["x_axis_label"] == "Round"
    assert summary["rendering_contract"]["y_axis_label"] == "WB Objective"
    assert "mean W2-squared" in summary["rendering_contract"]["y_axis_semantics"]
    assert summary["rendering_contract"]["objective_axis_limits"] == list(
        module.ORIGINAL_OBJECTIVE_AXIS_LIMITS
    )
    assert summary["rendering_contract"]["runtime_axis_limits"] == list(
        module.ORIGINAL_RUNTIME_AXIS_LIMITS
    )
    assert summary["provenance_root"]["num_seeds"] == 5
    assert summary["protocol_amendment"] == amendment
    assert set(summary["rendered_artifacts"]) == {
        "figure_png",
        "figure_pdf",
        "figure_tex",
    }
    assert summary["controlled_adaptation_scope"]["claim_tier"] == "controlled-baseline"
    assert (
        summary["controlled_adaptation_scope"]["metric_name"]
        == "offline_network_mean_primal_exact_emd_mean_w2_squared"
    )
    assert (
        summary["controlled_adaptation_scope"]["mathematical_definition"]
        == "F(b_bar)=mean_j W2^2((fixed_support,b_bar),eval_measure_j), "
        "b_bar=mean_i softmax(z_i)"
    )
    assert summary["rendering_contract"]["baheri_curve_drawstyle"].startswith(
        "straight segments"
    )
    assert summary["controlled_adaptation_scope"]["centralized_at_evaluation"] is True
    assert summary["controlled_adaptation_scope"]["fed_back_into_algorithm"] is False
    assert (
        summary["controlled_adaptation_scope"]["paper_exact_promotion_status"]
        == "blocked"
    )
    assert summary["rendering_contract"]["method_colors"] == {
        "ours_decentralized_free_support_itg": "#b23a48",
        "uribe_2018_distributed_agd": "#0072b2",
        "dvurechenskii_2018_apdsgd": "#d55e00",
        "kroshnin_2019_accelerated_dual": "#56b4e9",
        "baheri_2025_log_gossip_sinkhorn": "#009e73",
        "zhang_2023_a2dwb": "#7a5195",
    }
    assert len(
        set(summary["rendering_contract"]["method_colors"].values())
    ) == 6
    assert summary["rendering_contract"]["curve_markers"] == {
        method_id: module.PLOTTABLE_METHOD_MARKERS[method_id]
        for method_id in module.ALL_PLOTTABLE_METHOD_IDS
    }
    assert summary["rendering_contract"]["runtime_bar_hatches"][
        "zhang_2023_a2dwb"
    ] == "---"
    assert "baheri_inner_diagnostic_provenance" not in summary
    baheri_summary = summary["methods"]["baheri_2025_log_gossip_sinkhorn"]
    assert baheri_summary["rounds"] == [59 * value for value in range(26)]
    assert len(baheri_summary["objective_mean"]) == 26
    assert baheri_summary["checkpoint_observation_round_samples"] == [1475] * 5
    assert baheri_summary["checkpoint_observation_native_round_samples"] == [25] * 5
    assert baheri_summary["stable_observed_samples"] == [True] * 5
    assert baheri_summary["num_right_censored"] == 0
    assert (
        baheri_summary["convergence_time_metric"]
        == "method-native projective log-scaling residual tolerance at the completed outer checkpoint"
    )
    summary_without_diagnostics = json.loads(
        no_diagnostic_summary.read_text(encoding="utf-8")
    )
    assert (
        summary_without_diagnostics["methods"][
            "baheri_2025_log_gossip_sinkhorn"
        ]
        == baheri_summary
    )
    objective_comparison = summary["improvement_comparisons"][
        "wb_objective_at_display_round"
    ]
    assert objective_comparison["displayed"] is True
    assert objective_comparison["relative_reduction_percent"] is not None
    assert objective_comparison["comparison_eligible_method_ids"] == list(
        module.DEFAULT_METHOD_IDS
    )
    assert objective_comparison["excluded_controlled_method_ids"] == list(
        module.CONTROLLED_ADDED_METHOD_IDS
    )
    assert objective_comparison["best_baseline_method_id"] in (
        "uribe_2018_distributed_agd",
        "dvurechenskii_2018_apdsgd",
        "kroshnin_2019_accelerated_dual",
    )
    timing_comparison = summary["improvement_comparisons"][
        "estimated_convergence_time"
    ]
    assert timing_comparison["right_censor_arrows"] is True
    assert timing_comparison["right_censor_text_labels"] is False
    for method_id in module.CONTROLLED_ADDED_METHOD_IDS:
        method = summary["methods"][method_id]
        expected_status = (
            "included_with_method_native_observed_stop"
            if method_id == module.BAHERI_METHOD_ID
            else "included_with_right_censor_disclosure"
        )
        assert method["runtime_panel_status"] == expected_status
        assert method["convergence_time_mean_seconds"] > 0.0
        assert method["timing_source"] == "controlled_checkpoint_cumulative_runtime_seconds"

    paper_text = (tmp_path / module.PAPER_TEX_FILENAME).read_text(encoding="utf-8")
    assert "\\citet{baheri2025geometry}" in paper_text
    assert "\\citet{zhang2023asynchronous}" in paper_text
    assert (
        r"\providecolor{BaselineZhangFigureColor}{HTML}{7A5195}"
        in paper_text
    )
    assert r"\BaselineLegendCross{BaselineZhangFigureColor}" in paper_text
    assert "pattern=horizontal lines,pattern color=white" in paper_text
    assert "controlled fixed-support entropic comparators" in paper_text
    assert "Method-specific macro-round" not in paper_text
    assert "(curve only)" not in paper_text
    assert "actual shared-uniform algorithm state at Round~0" in paper_text
    assert "only after each completed outer iteration" in paper_text
    assert "no inner-gossip objective is evaluated for the curve" in paper_text
    assert "external exact-EMD mean squared-$W_2$ cost" in paper_text
    assert r"\bar b=N^{-1}\sum_i\operatorname{softmax}(z_i)" in paper_text
    assert "projective log-scaling residual tolerance" in paper_text
    assert "inner-consensus residual" in paper_text
    assert "checkpoint-aligned controlled-simulator" in paper_text
    assert "Upward arrows mark" in paper_text
    assert "red Performance annotation at Round~160" in paper_text
    assert "best of the original three Figure~3 baselines" in paper_text
    assert "Neither added controlled method enters" in paper_text

    invalid_method_contracts = (
        (
            (*module.DEFAULT_METHOD_IDS, "zhang_2023_a2dwb"),
            module.ALL_PLOTTABLE_METHOD_IDS,
                "controlled-adaptation rendering",
        ),
        (
            (*module.DEFAULT_METHOD_IDS, "baheri_2025_log_gossip_sinkhorn"),
            module.ALL_PLOTTABLE_METHOD_IDS,
                "controlled-adaptation rendering",
        ),
        (
            module.ALL_PLOTTABLE_METHOD_IDS,
            tuple(reversed(module.DEFAULT_METHOD_IDS)),
                "controlled-adaptation rendering",
        ),
    )
    for curve_method_ids, timing_method_ids, message in invalid_method_contracts:
        with np.testing.assert_raises_regex(ValueError, message):
            module.save_figure(
                curve_paths,
                tmp_path / f"invalid_{message}",
                timing_metrics_paths=timing_paths,
                summary_output=tmp_path / f"invalid_{message}.json",
                curve_method_ids=curve_method_ids,
                timing_method_ids=timing_method_ids,
                show_objective_comparison=False,
            )

    enabled_summary = tmp_path / "enabled_summary.json"
    module.save_figure(
        curve_paths,
        tmp_path / "enabled",
        timing_metrics_paths=timing_paths,
        summary_output=enabled_summary,
        curve_method_ids=module.ALL_PLOTTABLE_METHOD_IDS,
        timing_method_ids=module.ALL_PLOTTABLE_METHOD_IDS,
        show_objective_comparison=True,
        baheri_inner_metrics_paths=diagnostic_paths,
    )
    assert json.loads(enabled_summary.read_text(encoding="utf-8"))[
        "improvement_comparisons"
    ]["wb_objective_at_display_round"]["displayed"] is True

    missing_root = json.loads(curve_paths[0].read_text(encoding="utf-8"))
    del missing_root["provenance_root"]
    curve_paths[0].write_text(json.dumps(missing_root), encoding="utf-8")
    with np.testing.assert_raises_regex(ValueError, "missing its provenance root"):
        module.save_figure(
            curve_paths,
            tmp_path / "missing_root",
            timing_metrics_paths=timing_paths,
            summary_output=tmp_path / "missing_root.json",
            curve_method_ids=module.ALL_PLOTTABLE_METHOD_IDS,
            timing_method_ids=module.ALL_PLOTTABLE_METHOD_IDS,
            show_objective_comparison=False,
        )


def test_controlled_rendering_fails_closed_on_missing_or_inconsistent_protocol_amendment(
    tmp_path,
):
    module = _load_plot_module()
    timing_values = {
        "ours_decentralized_free_support_itg": 12.0,
        "uribe_2018_distributed_agd": 8.0,
        "dvurechenskii_2018_apdsgd": 10.0,
        "kroshnin_2019_accelerated_dual": 6.0,
    }
    curve_paths = []
    timing_paths = []
    for index, seed in enumerate((101, 202, 303, 404, 505)):
        curve_path = tmp_path / f"curve_{index}.json"
        curve_path.write_text(
            json.dumps(_metrics_with_controlled_adaptations(seed, timing_values)),
            encoding="utf-8",
        )
        curve_paths.append(curve_path)
        timing_path = tmp_path / f"timing_{index}.json"
        timing_path.write_text(
            json.dumps(_metrics(seed, timing_values, timing=True)),
            encoding="utf-8",
        )
        timing_paths.append(timing_path)
    _attach_protocol_v2_provenance(curve_paths, timing_paths)

    missing = json.loads(curve_paths[0].read_text(encoding="utf-8"))
    del missing["provenance_root"]["protocol_amendment"]
    curve_paths[0].write_text(json.dumps(missing), encoding="utf-8")
    with np.testing.assert_raises_regex(ValueError, "missing.*protocol_amendment"):
        module.save_figure(
            curve_paths,
            tmp_path / "missing",
            timing_metrics_paths=timing_paths,
            summary_output=tmp_path / "missing.json",
            curve_method_ids=module.ALL_PLOTTABLE_METHOD_IDS,
            timing_method_ids=module.ALL_PLOTTABLE_METHOD_IDS,
            show_objective_comparison=False,
        )

    _attach_protocol_v2_provenance(curve_paths, timing_paths)
    inconsistent = json.loads(curve_paths[-1].read_text(encoding="utf-8"))
    inconsistent["provenance_root"]["protocol_amendment"]["reason"] = "different"
    curve_paths[-1].write_text(json.dumps(inconsistent), encoding="utf-8")
    with np.testing.assert_raises_regex(ValueError, "identical across every seed"):
        module.save_figure(
            curve_paths,
            tmp_path / "inconsistent",
            timing_metrics_paths=timing_paths,
            summary_output=tmp_path / "inconsistent.json",
            curve_method_ids=module.ALL_PLOTTABLE_METHOD_IDS,
            timing_method_ids=module.ALL_PLOTTABLE_METHOD_IDS,
            show_objective_comparison=False,
        )


def test_objective_comparison_indicator_connects_two_endpoints_without_horizontal_caps():
    module = _load_plot_module()
    figure, axis = plt.subplots()

    module._draw_split_comparison_indicator(
        axis,
        x=8.0,
        reference_x=12.0,
        reference_value=0.16,
        ours_value=0.08,
        label="Performance\n50.0%",
        fontsize=17.0,
        gap_fraction=0.18,
        show_reference_arrow=False,
        direction="up",
    )

    assert len(axis.lines) == 2
    assert not any(getattr(item, "arrow_patch", None) is not None for item in axis.texts)
    assert len(axis.collections) == 1
    comparison_points = cast(PathCollection, axis.collections[0])
    assert np.asarray(comparison_points.get_offsets()).tolist() == [
        [8.0, 0.16],
        [8.0, 0.08],
    ]
    assert np.asarray(comparison_points.get_sizes()).tolist() == [58.0]
    comparison_label = cast(
        AnnotationBbox,
        next(item for item in axis.artists if isinstance(item, AnnotationBbox)),
    )
    title_row, percentage_box = comparison_label.offsetbox.get_children()
    title_box, arrow_box = title_row.get_children()
    title_text = cast(Text, title_box.get_children()[0])
    percentage_text = cast(Text, percentage_box.get_children()[0])
    assert title_text.get_fontsize() == 17.0
    assert title_text.get_color() == module.IMPROVEMENT_COLOR
    assert percentage_text.get_text() == "50.0%"
    arrow_patch = cast(FancyArrowPatch, arrow_box.get_children()[0])
    assert arrow_patch.get_linewidth() == 2.30
    plt.close(figure)


def test_convergence_time_samples_must_be_finite_and_nonnegative():
    module = _load_plot_module()
    method_id = "ours_decentralized_free_support_itg"
    valid = {
        method_id: 1.0,
        "uribe_2018_distributed_agd": 8.0,
        "dvurechenskii_2018_apdsgd": 10.0,
        "kroshnin_2019_accelerated_dual": 6.0,
    }
    invalid = dict(valid)
    invalid[method_id] = -1.0
    curve = _metrics(101, valid)
    timing = _metrics(101, invalid, timing=True)

    try:
        module._aggregate_method_convergence_time([curve], {101: timing}, method_id)
    except ValueError as exc:
        assert "invalid convergence time" in str(exc)
    else:
        raise AssertionError("negative convergence times must be rejected")


def test_timing_thread_environment_must_match_formal_full_runs():
    module = _load_plot_module()
    runtimes = {
        "ours_decentralized_free_support_itg": 12.0,
        "uribe_2018_distributed_agd": 8.0,
        "dvurechenskii_2018_apdsgd": 10.0,
        "kroshnin_2019_accelerated_dual": 6.0,
    }
    timing = _metrics(101, runtimes, timing=True)
    timing["thread_environment"]["OPENBLAS_NUM_THREADS"] = "32"
    try:
        module._validate_convergence_timing_config(timing, seed=101)
    except ValueError as exc:
        assert "thread environment mismatch" in str(exc)
    else:
        raise AssertionError("timing runs with a different thread environment must be rejected")


def test_timing_config_must_match_full_curve_outside_allowed_overrides():
    module = _load_plot_module()
    runtimes = {
        "ours_decentralized_free_support_itg": 12.0,
        "uribe_2018_distributed_agd": 8.0,
        "dvurechenskii_2018_apdsgd": 10.0,
        "kroshnin_2019_accelerated_dual": 6.0,
    }
    curve = _metrics(101, runtimes)
    timing = _metrics(101, runtimes, timing=True)
    curve["resolved_config"]["execution"] = {"num_workers": 32}
    timing["resolved_config"]["execution"] = {"num_workers": 16}

    try:
        module._convergence_time_sample(curve, timing, "ours_decentralized_free_support_itg")
    except ValueError as exc:
        assert "resolved_config differs outside" in str(exc)
    else:
        raise AssertionError("timing config differences that change wall-clock time must be rejected")


def test_timing_trajectory_must_match_full_curve():
    module = _load_plot_module()
    runtimes = {
        "ours_decentralized_free_support_itg": 12.0,
        "uribe_2018_distributed_agd": 8.0,
        "dvurechenskii_2018_apdsgd": 10.0,
        "kroshnin_2019_accelerated_dual": 6.0,
    }
    curve = _metrics(101, runtimes)
    timing = _metrics(101, runtimes, timing=True)
    timing["runs"][0]["trajectory"]["objective_values"][3] += 1.0e-3

    try:
        module._convergence_time_sample(curve, timing, "ours_decentralized_free_support_itg")
    except ValueError as exc:
        assert "timing trajectory differs" in str(exc)
    else:
        raise AssertionError("mismatched timing trajectories must be rejected")


def test_formal_plot_can_require_exact_seed_count(tmp_path):
    module = _load_plot_module()
    runtimes = {
        "ours_decentralized_free_support_itg": 12.0,
        "uribe_2018_distributed_agd": 8.0,
        "dvurechenskii_2018_apdsgd": 10.0,
        "kroshnin_2019_accelerated_dual": 6.0,
    }
    metric_path = tmp_path / "seed_curve.json"
    metric_path.write_text(json.dumps(_metrics(101, runtimes)), encoding="utf-8")
    timing_path = tmp_path / "seed_timing.json"
    timing_path.write_text(json.dumps(_metrics(101, runtimes, timing=True)), encoding="utf-8")

    try:
        module.save_figure(
            [metric_path],
            tmp_path / "figure",
            timing_metrics_paths=[timing_path],
            expected_num_seeds=5,
        )
    except ValueError as exc:
        assert "expected 5 seed metrics" in str(exc)
    else:
        raise AssertionError("formal rendering must reject an incomplete seed set")


def test_pdf_only_delivery_does_not_emit_png(tmp_path):
    module = _load_plot_module()
    runtimes = {
        "ours_decentralized_free_support_itg": 12.0,
        "uribe_2018_distributed_agd": 8.0,
        "dvurechenskii_2018_apdsgd": 10.0,
        "kroshnin_2019_accelerated_dual": 6.0,
    }
    metric_path = tmp_path / "seed_curve.json"
    metric_path.write_text(json.dumps(_metrics(101, runtimes)), encoding="utf-8")
    timing_path = tmp_path / "seed_timing.json"
    timing_path.write_text(
        json.dumps(_metrics(101, runtimes, timing=True)),
        encoding="utf-8",
    )
    output_dir = tmp_path / "pdf_only"

    figure_path = module.save_figure(
        [metric_path],
        output_dir,
        timing_metrics_paths=[timing_path],
        write_png=False,
    )

    assert figure_path == output_dir / "decentralized_baseline_wb_objective_curves.pdf"
    assert figure_path.is_file()
    assert not (output_dir / module.FIGURE_FILENAME).exists()
    assert (output_dir / module.PAPER_TEX_FILENAME).is_file()


def test_controlled_round_mapping_does_not_double_charge_baheri_outer_events():
    module = _load_plot_module()
    native_rounds = np.asarray([0.0, 1.0, 2.0])
    baheri = {
        "method_id": module.BAHERI_METHOD_ID,
        "trajectory": {
            "cumulative_directed_messages": [0, 40, 100],
            "cumulative_outer_event_directed_messages": [0, 20, 40],
        },
        "communication": {"num_directed_messages_per_gossip": 20},
    }
    a2dwb = {
        "method_id": module.A2DWB_METHOD_ID,
        "trajectory": {"cumulative_directed_messages": [20, 40, 60]},
        "communication": {
            "num_directed_messages_per_sweep": 20,
            "initialization_directed_messages": 20,
        },
    }

    assert module._communication_rounds(baheri, native_rounds).tolist() == [0.0, 2.0, 5.0]
    assert module._communication_rounds(a2dwb, native_rounds).tolist() == [0.0, 1.0, 2.0]
    horizon_baheri = {
        "method_id": module.BAHERI_METHOD_ID,
        "trajectory": {
            "cumulative_directed_messages": [0, 59 * 500 * 20],
            "cumulative_outer_event_directed_messages": [0, 500 * 20],
        },
        "communication": {"num_directed_messages_per_gossip": 20},
    }
    assert module._communication_rounds(
        horizon_baheri,
        np.asarray([0.0, 500.0]),
    ).tolist() == [0.0, 29_500.0]


def test_baheri_plot_is_one_continuous_observed_communication_segment():
    module = _load_plot_module()
    run = {
        "method_id": module.BAHERI_METHOD_ID,
        "trajectory": {
            "communication_checkpoints": {
                "native_outer_rounds": [0, 1, 1, 2, 2],
            },
        },
    }
    segments = module._curve_plot_segments(run, np.arange(5, dtype=np.float64))
    assert [segment.tolist() for segment in segments] == [[0, 1, 2, 3, 4]]


def test_baheri_curve_uses_real_shared_uniform_per_communication_trace():
    module = _load_plot_module()
    run = {
        "method_id": module.BAHERI_METHOD_ID,
        "trajectory": {
            "rounds": [0, 1, 2],
            "objective_values": [0.223, 0.13, 0.131],
            "cumulative_directed_messages": [0, 20, 40],
            "cumulative_communication_rounds": [0.0, 1.0, 2.0],
            "communication_checkpoints": {
                "schema": "baheri_post_gossip_objective_trace_v2",
                "rounds": [0, 1, 2],
                "objective_values": [0.223, 0.13, 0.131],
                "consensus_residual": [0.0, 0.1, 0.01],
                "native_outer_rounds": [0, 1, 2],
                "phases": ["initial", "inner_gossip", "inner_gossip"],
                "inner_steps": [0, 1, 1],
                "terminal_outer_checkpoint": [True, True, True],
                "cumulative_directed_messages": [0, 20, 40],
                "objective_evaluation_seconds": [0.1, 0.1, 0.1],
                "objective_source": "fixed_support_eval_emd",
                "readout_type": "offline_network_mean",
                "centralized_at_evaluation": True,
                "fed_back_into_algorithm": False,
                "additional_diagnostic_evaluation_overhead_excluded_from_algorithm_runtime": True,
            },
        },
        "communication": {
            "num_directed_messages_per_gossip": 20,
            "communication_round_equivalents": 2.0,
        },
        "extra": {
            "completed_rounds": 2,
            "outer_stopping_semantics": {"post_stop_updates": False},
        },
    }

    rounds, values = module._curve_trajectory_arrays(
        run,
        initial_objective=0.223,
    )

    assert rounds.tolist() == [0.0, 1.0, 2.0]
    assert values.tolist() == [0.223, 0.13, 0.131]


def test_baheri_curve_rejects_missing_communication_round():
    module = _load_plot_module()
    metrics = _metrics_with_controlled_adaptations(101, {
        "ours_decentralized_free_support_itg": 1.0,
        "uribe_2018_distributed_agd": 1.0,
        "dvurechenskii_2018_apdsgd": 1.0,
        "kroshnin_2019_accelerated_dual": 1.0,
    })
    run = next(
        item
        for item in metrics["runs"]
        if item["method_id"] == module.BAHERI_METHOD_ID
    )
    trace = run["trajectory"]["communication_checkpoints"]
    for field in (
        "rounds",
        "objective_values",
        "consensus_residual",
        "native_outer_rounds",
        "phases",
        "inner_steps",
        "terminal_outer_checkpoint",
        "cumulative_directed_messages",
        "objective_evaluation_seconds",
    ):
        del trace[field][1]

    with np.testing.assert_raises_regex(ValueError, "every integer Round"):
        module._curve_trajectory_arrays(run, initial_objective=0.24)


def test_controlled_baheri_resource_sample_does_not_double_charge_event_subset():
    module = _load_plot_module()
    metrics = {
        "common_initialization": {"initial_wb_objective": 3.0},
        "runs": [
            {
                "method_id": module.BAHERI_METHOD_ID,
                "trajectory": {
                    "rounds": [0, 1, 2],
                    "objective_values": [3.0, 1.0, 2.0],
                    "cumulative_directed_messages": [0, 40, 100],
                    "cumulative_outer_event_directed_messages": [0, 20, 40],
                    "cumulative_runtime_seconds": [0.0, 1.0, 2.0],
                    "cumulative_communication_scalars": [0, 300, 750],
                    "cumulative_compute_cost_entries": [0, 10, 20],
                },
                "communication": {
                    "num_directed_messages_per_gossip": 20,
                    "payload_dim": 3,
                    "communication_scalars": 750,
                    "communication_bytes": 6_000,
                },
                "extra": {
                    "completed_rounds": 2,
                    "converged": True,
                    "convergence_metric": "projective_log_scaling_residual",
                    "stopping_reason": "projective_log_scaling_residual_tolerance",
                },
            },
        ],
    }
    sample = module._controlled_convergence_time_sample(
        metrics,
        module.BAHERI_METHOD_ID,
    )
    assert sample == (2, 5, 2.0, 6_000, 750, 20, True)


def test_no_stable_suffix_is_right_censored_and_six_bar_colors_match_curves():
    module = _load_plot_module()
    assert (
        module._objective_convergence_round(
            np.asarray([0.0, 1.0, 2.0, 500.0]),
            np.asarray([8.0, 4.0, 4.001, 4.08]),
        )
        is None
    )
    values = [16.5, 472.4, 768.4, 515.2, 1049.7, 528.5]
    aggregated = {}
    for index, method_id in enumerate(module.ALL_PLOTTABLE_METHOD_IDS):
        observed = np.asarray([True, True])
        if method_id in {
            "kroshnin_2019_accelerated_dual",
            module.BAHERI_METHOD_ID,
            module.A2DWB_METHOD_ID,
        }:
            observed[-1] = False
        aggregated[method_id] = {
            "convergence_time_mean": values[index],
            "convergence_time_std": 1.0,
            "stable_observed_samples": observed,
        }

    figure, axis = plt.subplots()
    module._draw_convergence_time_axis(
        axis,
        aggregated,
        module.ALL_PLOTTABLE_METHOD_IDS,
    )

    assert axis.get_ylim() == module.ORIGINAL_RUNTIME_AXIS_LIMITS
    assert [patch.get_facecolor() for patch in axis.patches] == [
        mcolors.to_rgba(module.PLOTTABLE_METHOD_COLORS[method_id])
        for method_id in module.ALL_PLOTTABLE_METHOD_IDS
    ]
    assert [patch.get_hatch() for patch in axis.patches] == [
        module.METHOD_HATCHES[method_id] for method_id in module.ALL_PLOTTABLE_METHOD_IDS
    ]
    censor_arrows = [
        text
        for text in axis.texts
        if getattr(text, "arrow_patch", None) is not None
    ]
    assert len(censor_arrows) == 3
    assert all(float(text.xy[1]) > float(text.xyann[1]) for text in censor_arrows)
    censor_labels = [text.get_text() for text in axis.texts if "cens." in text.get_text()]
    assert censor_labels == []
    plt.close(figure)
