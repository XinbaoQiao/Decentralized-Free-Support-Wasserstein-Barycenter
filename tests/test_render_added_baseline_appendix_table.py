import importlib.util
import json
from pathlib import Path
import sys

import pytest

from provenance_chain_fixture import attach_five_seed_provenance


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = PROJECT_ROOT / "scripts" / "render_added_baseline_appendix_table.py"
    spec = importlib.util.spec_from_file_location("render_added_baseline_appendix_table", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _original_run(method_id, seed, *, timing):
    final_round = 3 if timing else 500
    rounds = list(range(1, final_round + 1))
    objectives = [6.0 + seed * 1e-8, 4.001] + [4.0] * (final_round - 2)
    return {
        "method_id": method_id,
        "support_count": 3,
        "trajectory": {"rounds": rounds, "objective_values": objectives},
        "communication": {"rounds": final_round, "communication_scalars": final_round * 100},
        "computation": {
            "rounds": final_round,
            "num_measures": 4,
            "training_cost_entries": final_round * 100,
            "objective_cost_entries": final_round * 100,
        },
        "runtime": {"total_seconds": 6.0 + seed * 0.01},
        "extra": {
            "completed_rounds": final_round,
            "display_round_semantics": "one_synchronous_global_round",
        },
    }


def _controlled_run(method_id, seed):
    baheri = method_id == "baheri_2025_log_gossip_sinkhorn"
    baheri_stop = 4
    baheri_display_stop = 8
    base = {
        "method_id": method_id,
        "support_count": 3,
        "trajectory": {
            "rounds": [0, 1, 2, baheri_stop if baheri else 500],
            "objective_values": [
                8.0 + seed * 1e-8,
                5.0,
                4.001,
                4.01 if baheri else 4.0,
            ],
            "cumulative_compute_cost_entries": [10, 20, 31, 43],
            "cumulative_communication_scalars": [0, 7, 19, 32],
            "cumulative_node_activations": [0, 4, 8, 12],
            "cumulative_runtime_seconds": [0.1, 0.2, 0.35, 0.5],
        },
        "communication": {
            "payload_dim": 3,
            "num_directed_messages_per_gossip": 10,
        },
        "computation": {"objective_eval_count": 4, "objective_cost_entries": 40},
        "extra": {
            "claim_tier": "controlled-baseline",
            "display_round_semantics": (
                "outer_sinkhorn_iteration"
                if baheri
                else "random_permutation_sweep_of_all_nodes"
            ),
            **(
                {
                    "completed_rounds": baheri_stop,
                    "converged": True,
                    "convergence_metric": "projective_log_scaling_residual",
                    "stopping_reason": "projective_log_scaling_residual_tolerance",
                    "epsilon": 0.08,
                    "initialization": "shared_uniform",
                    "communication_checkpoint_semantics": "not_recorded",
                    "offline_consensus_aggregation": (
                        "paper_shared_candidate_exp_normalize_mean_log_state_after_inner_consensus"
                    ),
                    "initialization_audit": {
                        "round_zero_is_shared_uniform": True,
                        "round_zero_requires_central_aggregation": False,
                        "round_zero_directed_messages": 0,
                        "paper_native_initial_s_preserved": True,
                        "paper_native_s_last_preserved": True,
                        "paper_native_neighbor_cache_preserved": True,
                        "paper_algorithm_one_initialization_exact": False,
                        "round_zero_objective_uses_actual_algorithm_state": True,
                    },
                }
                if baheri
                else {}
            ),
        },
    }
    if method_id == "zhang_2023_a2dwb":
        base["trajectory"].pop("cumulative_compute_cost_entries")
        base["trajectory"].pop("cumulative_communication_scalars")
        base["trajectory"]["cumulative_stochastic_samples"] = [0, 4, 8, 12]
        base["trajectory"]["cumulative_directed_messages"] = [2, 4, 6, 1002]
        base["communication"].pop("num_directed_messages_per_gossip")
        base["communication"]["num_directed_messages_per_sweep"] = 2
        base["communication"]["initialization_directed_messages"] = 2
    else:
        base["trajectory"]["cumulative_directed_messages"] = [
            0,
            20,
            40,
            baheri_display_stop * 10,
        ]
        base["trajectory"]["cumulative_outer_event_directed_messages"] = [
            0,
            10,
            20,
            40,
        ]
    return base


def _protocol_amendment():
    return {
        "schema": "a2dwb_post_formal_protocol_amendment_provenance_v1",
        "id": "a2dwb_cancellation_ratio_category_error_amendment_v1",
        "status": "post_formal_protocol_amendment",
        "reason": (
            "the legacy elementwise cancellation ratio is a state-decomposition condition "
            "proxy, not a measured floating-point reconstruction error"
        ),
        "legacy_gate": "cancellation_ratio_bounded",
        "replacement_gate": "softmax_reconstruction_error_bounded",
        "gamma_reopened": False,
        "screening_or_ranking_reopened": False,
        "legacy_formal_metrics_reused_as_pass_evidence": False,
        "qualification": {"artifact": "qualification.json", "sha256": "a" * 64},
        "numerical_audit_protocol": (
            "a2dwb_softmax_centered_extended_precision_v2"
        ),
        "numerical_audit_thresholds": {
            "max_expression_relative_error": 1.0e-12,
            "max_softmax_input_reconstruction_error": 1.0e-12,
            "max_primal_weight_l1_reconstruction_error": 1.0e-10,
        },
        "reference_precision": {
            "dtype": "longdouble",
            "bits": 64,
            "eps": 1.0e-19,
            "float64_bits": 53,
        },
        "failed_formal_manifest": {
            "artifact": "failed_manifest.json",
            "sha256": "b" * 64,
            "source_contract_sha256": "c" * 64,
            "legacy_qualification_sha256": "d" * 64,
            "failed_seeds": [3431, 3457],
            "legacy_failure_gate": "cancellation_ratio_bounded",
            "legacy_metrics_reused_as_pass_evidence": False,
        },
    }


def _write_five_seed_fixture(tmp_path):
    module = _load_module()
    tmp_path.mkdir(parents=True, exist_ok=True)
    curve_paths = []
    timing_paths = []
    for seed in [11, 22, 33, 44, 55]:
        curve = {
            "resolved_config": {"seed": seed},
            "common_initialization": {"initial_wb_objective": 8.0 + seed * 1e-8},
            "runs": [
                *[_original_run(method_id, seed, timing=False) for method_id in module.ORIGINAL_METHODS],
                *[_controlled_run(method_id, seed) for method_id in module.CONTROLLED_METHODS],
            ],
        }
        timing = {
            "resolved_config": {"seed": seed},
            "common_initialization": {"initial_wb_objective": 8.0 + seed * 1e-8},
            "runs": [_original_run(method_id, seed, timing=True) for method_id in module.ORIGINAL_METHODS],
        }
        curve_path = tmp_path / f"curve_{seed}.json"
        timing_path = tmp_path / f"timing_{seed}.json"
        curve_path.write_text(json.dumps(curve), encoding="utf-8")
        timing_path.write_text(json.dumps(timing), encoding="utf-8")
        curve_paths.append(curve_path)
        timing_paths.append(timing_path)
    attach_five_seed_provenance(curve_paths, timing_paths)
    amendment = _protocol_amendment()
    for curve_path in curve_paths:
        payload = json.loads(curve_path.read_text(encoding="utf-8"))
        payload["provenance_root"]["protocol_amendment"] = amendment
        curve_path.write_text(json.dumps(payload), encoding="utf-8")
    return module, curve_paths, timing_paths


def test_six_method_five_seed_table_and_sidecar(tmp_path):
    module, curve_paths, timing_paths = _write_five_seed_fixture(tmp_path)
    output_tex = tmp_path / "added_baselines.tex"
    output_json = tmp_path / "added_baselines.json"

    sidecar = module.render_appendix_table(
        curve_metric_paths=curve_paths,
        timing_metric_paths=timing_paths,
        output_tex=output_tex,
        output_json=output_json,
    )

    tex = output_tex.read_text(encoding="utf-8")
    persisted = json.loads(output_json.read_text(encoding="utf-8"))
    assert len(sidecar["methods"]) == 5
    assert persisted == sidecar
    assert sidecar["num_seeds"] == 5
    assert sidecar["provenance_root"]["num_seeds"] == 5
    assert sidecar["protocol_amendment"] == _protocol_amendment()
    assert sidecar["rendered_artifacts"]["table_tex"]["sha256"]
    assert "Method & Support & Stable round & Compute & Comm." in tex
    assert "\\label{tab:decentralized-baseline-comparison}" in tex
    assert "Final WB objective" in tex
    assert "Baheri--Vahid" not in tex
    assert "A$^2$DWB$^\\dagger$" in tex
    assert "N/A" not in tex
    assert sidecar["methods"]["zhang_2023_a2dwb"]["wall_clock"]["mean"] > 0.0
    assert sidecar["methods"]["zhang_2023_a2dwb"]["objective_checkpoint"] == 500
    assert "controlled simulator" in sidecar["methods"]["zhang_2023_a2dwb"][
        "timing_comparability"
    ]
    assert "upward arrow without a bar-top text label" in tex
    assert "five-seed sample standard deviation" in tex
    assert sidecar["methods"]["ours_decentralized_free_support_itg"]["communication"]["samples"] == [
        200.0
    ] * 5
    assert sidecar["methods"]["ours_decentralized_free_support_itg"]["wall_clock"]["samples"][0] == pytest.approx(
        (6.0 + 0.11) * 2.0 / 3.0
    )
    assert sidecar["methods"]["zhang_2023_a2dwb"]["round_semantics"] == [
        "normalized_full_network_1024_activation_sweep"
    ]
    for seed_payload in sidecar["per_seed"].values():
        for method_payload in seed_payload.values():
            assert method_payload["checkpoint_observation_time_seconds"] == pytest.approx(
                method_payload["wall_clock"]
            )
            assert method_payload["stable_observed"] is not method_payload["right_censored"]


def test_missing_controlled_checkpoint_audit_field_fails_closed(tmp_path):
    module, curve_paths, timing_paths = _write_five_seed_fixture(tmp_path)
    broken = json.loads(curve_paths[0].read_text(encoding="utf-8"))
    a2dwb = next(
        run for run in broken["runs"] if run["method_id"] == "zhang_2023_a2dwb"
    )
    del a2dwb["trajectory"]["cumulative_stochastic_samples"]
    curve_paths[0].write_text(json.dumps(broken), encoding="utf-8")

    with pytest.raises(ValueError, match="cumulative_stochastic_samples"):
        module.render_appendix_table(
            curve_metric_paths=curve_paths,
            timing_metric_paths=timing_paths,
            output_tex=tmp_path / "should_not_exist.tex",
            output_json=tmp_path / "should_not_exist.json",
        )

    assert not (tmp_path / "should_not_exist.tex").exists()
    assert not (tmp_path / "should_not_exist.json").exists()


def test_a2dwb_checkpoint_trace_rejects_nonincreasing_rounds(tmp_path):
    module, curve_paths, timing_paths = _write_five_seed_fixture(tmp_path)
    broken = json.loads(curve_paths[0].read_text(encoding="utf-8"))
    a2dwb = next(
        run for run in broken["runs"] if run["method_id"] == "zhang_2023_a2dwb"
    )
    a2dwb["trajectory"]["cumulative_directed_messages"][2] = 4
    curve_paths[0].write_text(json.dumps(broken), encoding="utf-8")

    with pytest.raises(ValueError, match="displayed rounds must be strictly increasing"):
        module.render_appendix_table(
            curve_metric_paths=curve_paths,
            timing_metric_paths=timing_paths,
            output_tex=tmp_path / "gap.tex",
            output_json=tmp_path / "gap.json",
        )


def test_fully_observed_stable_round_uses_sample_standard_deviation():
    module = _load_module()
    payload = {
        "mean": 9.0,
        "std": 1.5811388300841898,
        "num_observed": 5,
        "num_right_censored": 0,
    }

    assert module._format_stable_round(payload) == r"9.0 $\pm$ 1.6"


def test_stable_checkpoint_returns_none_after_late_rebound():
    module = _load_module()

    index, stable_round = module._stable_checkpoint(
        [0, 1, 2, 500],
        [8.0, 4.0, 4.001, 4.08],
    )

    assert index is None
    assert stable_round is None


def test_censored_resource_format_omits_misleading_symmetric_sd():
    module = _load_module()
    payload = {"mean": 515.181, "std": 132.991}

    assert module._format_observation_resource(
        payload, censored=True, digits=2
    ) == r"$\geq$ 515.18"
    assert r"\pm" in module._format_observation_resource(
        payload, censored=False, digits=2
    )


def test_table_fails_closed_on_missing_root_and_tampered_timing(tmp_path):
    module, curve_paths, timing_paths = _write_five_seed_fixture(tmp_path)
    missing = json.loads(curve_paths[0].read_text(encoding="utf-8"))
    del missing["provenance_root"]
    curve_paths[0].write_text(json.dumps(missing), encoding="utf-8")
    with pytest.raises(ValueError, match="missing its provenance root"):
        module.render_appendix_table(
            curve_metric_paths=curve_paths,
            timing_metric_paths=timing_paths,
            output_tex=tmp_path / "missing.tex",
            output_json=tmp_path / "missing.json",
        )

    module, curve_paths, timing_paths = _write_five_seed_fixture(tmp_path / "tampered")
    timing_paths[0].write_text(
        timing_paths[0].read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="authority-index SHA256 mismatch"):
        module.render_appendix_table(
            curve_metric_paths=curve_paths,
            timing_metric_paths=timing_paths,
            output_tex=tmp_path / "tampered.tex",
            output_json=tmp_path / "tampered.json",
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing", "missing protocol amendment provenance"),
        ("tampered", "invalid amendment fields"),
        ("inconsistent", "identical across every seed"),
    ],
)
def test_table_rejects_protocol_amendment_provenance_failures(
    tmp_path, mutation, message
):
    module, curve_paths, timing_paths = _write_five_seed_fixture(tmp_path)
    payload = json.loads(curve_paths[0].read_text(encoding="utf-8"))
    amendment = payload["provenance_root"]["protocol_amendment"]
    if mutation == "missing":
        del payload["provenance_root"]["protocol_amendment"]
    elif mutation == "tampered":
        amendment["gamma_reopened"] = True
        for curve_path in curve_paths:
            current = json.loads(curve_path.read_text(encoding="utf-8"))
            current["provenance_root"]["protocol_amendment"] = amendment
            curve_path.write_text(json.dumps(current), encoding="utf-8")
        payload = json.loads(curve_paths[0].read_text(encoding="utf-8"))
    else:
        amendment["reason"] = "different across one seed"
    curve_paths[0].write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        module.render_appendix_table(
            curve_metric_paths=curve_paths,
            timing_metric_paths=timing_paths,
            output_tex=tmp_path / "should_not_exist.tex",
            output_json=tmp_path / "should_not_exist.json",
        )

    assert not (tmp_path / "should_not_exist.tex").exists()
    assert not (tmp_path / "should_not_exist.json").exists()
