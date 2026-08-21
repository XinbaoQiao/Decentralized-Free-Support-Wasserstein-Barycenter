from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = PROJECT_ROOT / "scripts" / "render_sinkhorn_paper_figure3.py"


@pytest.fixture(scope="module")
def module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("render_sinkhorn_paper_figure3", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def _scope(emd: int, sinkhorn: int) -> dict[str, Any]:
    return {
        "solver_requested": {"emd": emd, "sinkhorn": sinkhorn},
        "effective_solver": {"emd": emd, "sinkhorn": sinkhorn},
        "sinkhorn_calls": sinkhorn,
        "sinkhorn_converged": sinkhorn,
        "sinkhorn_not_converged": 0,
        "emd_fallbacks": 0,
    }


def _run(method_id: str, *, solver: str | None = None) -> dict[str, Any]:
    extra: dict[str, Any] = {"completed_rounds": 2}
    if solver is not None:
        extra.update(
            {
                "solver": solver,
                "ot_solver_audit": {
                    "solver_requested": {"emd": 4, "sinkhorn": 8},
                    "effective_solver": {"emd": 4, "sinkhorn": 8},
                    "sinkhorn_calls": 8,
                    "sinkhorn_converged": 8,
                    "sinkhorn_not_converged": 0,
                    "emd_fallbacks": 0,
                    "scopes": {
                        "exact_emd_evaluation": _scope(4, 0),
                        "round_diagnostic": _scope(0, 4),
                        "unspecified": _scope(0, 0),
                        "update_local_ot": _scope(0, 4),
                    },
                },
            }
        )
    return {
        "method_id": method_id,
        "extra": extra,
        "trajectory": {"rounds": [1, 2], "objective_values": [0.2, 0.1]},
    }


def _metrics(
    module: ModuleType,
    *,
    solver: str,
    output_dir: str,
    variant: bool,
    sinkhorn_reg: float = 0.05,
) -> dict[str, Any]:
    ours = {
        "enabled": True,
        "rounds": 2,
        "solver": solver,
        "sinkhorn_reg": 0.05,
    }
    runs = [_run(module.OURS_METHOD_ID, solver=solver)]
    if not variant:
        runs.extend(_run(method_id) for method_id in module.BASELINE_METHOD_IDS)
    resolved_config = {
        "output_dir": output_dir,
        "claim_tier": "reproduction_variant",
        "requested_change": "num_agents_1024",
        "budget": {"rounds": 2, "convergence": {"enabled": False}},
        "baselines": {
            module.OURS_METHOD_ID: ours,
            **{
                method_id: {"enabled": not variant, "rounds": 2}
                for method_id in module.BASELINE_METHOD_IDS
            },
            "baheri_2025_log_gossip_sinkhorn": {"enabled": not variant},
            "zhang_2023_a2dwb": (
                {"enabled": False} if variant else {}
            ),
        },
        "execution": {"num_workers": 1},
        "evaluation": {"objective_solver": "emd", "sinkhorn_reg": sinkhorn_reg},
        "fixed_support": {"grid_shape": [1, 2]},
        "graph": {"seed": 19, "topology": "ring"},
        "measure_setting": {
            "data_seed": 7,
            "eval_sample_seed": 8,
            "num_measures": 2,
        },
        "seed": 7,
    }
    return {
        "common_initialization": {"initial_wb_objective": 0.3},
        "resolved_config": resolved_config,
        "budget": copy.deepcopy(resolved_config["budget"]),
        "convergence_policy": copy.deepcopy(
            resolved_config["budget"]["convergence"]
        ),
        "execution": copy.deepcopy(resolved_config["execution"]),
        "runs": runs,
    }


def test_merge_replaces_only_ours_and_preserves_baseline_payloads(module):
    authority = _metrics(module, solver="emd", output_dir="base", variant=False)
    variant = _metrics(module, solver="sinkhorn", output_dir="variant", variant=True)
    merged, hashes = module._merge_seed_metrics(authority, variant)
    assert [run["method_id"] for run in merged["runs"]] == [
        module.OURS_METHOD_ID,
        *module.BASELINE_METHOD_IDS,
    ]
    assert merged["runs"][0]["extra"]["solver"] == "sinkhorn"
    for method_id in module.BASELINE_METHOD_IDS:
        assert module._canonical_sha256(module._run_by_id(merged, method_id)) == hashes[
            method_id
        ]


def test_scientific_diff_rejects_changed_evaluation_solver(module):
    authority = _metrics(module, solver="emd", output_dir="base", variant=False)
    variant = _metrics(module, solver="sinkhorn", output_dir="variant", variant=True)
    variant["resolved_config"]["evaluation"]["objective_solver"] = "sinkhorn"
    with pytest.raises(module.FigureContractError, match="outside the exact"):
        module._scientific_solver_diff(authority, variant)


def test_scientific_diff_rejects_top_level_convergence_drift(module):
    authority = _metrics(module, solver="emd", output_dir="base", variant=False)
    variant = _metrics(module, solver="sinkhorn", output_dir="variant", variant=True)
    variant["convergence_policy"]["enabled"] = True
    with pytest.raises(module.FigureContractError, match="convergence_policy"):
        module._scientific_solver_diff(authority, variant)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("budget", "rounds"), 3),
        (("budget", "convergence", "enabled"), True),
        (("measure_setting", "data_seed"), 99),
        (("fixed_support", "grid_shape"), [2, 1]),
        (("graph", "seed"), 20),
        (("seed",), 8),
        (("baselines", "uribe_2018_distributed_agd", "rounds"), 3),
        (("baselines", "ours_decentralized_free_support_itg", "rounds"), 3),
        (("evaluation", "sinkhorn_reg"), 0.1),
    ],
)
def test_scientific_diff_rejects_non_allowlisted_drift(module, path, value):
    authority = _metrics(module, solver="emd", output_dir="base", variant=False)
    variant = _metrics(module, solver="sinkhorn", output_dir="variant", variant=True)
    target = variant["resolved_config"]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(module.FigureContractError):
        module._scientific_solver_diff(authority, variant)


def test_scientific_diff_allows_only_disabled_execution_pruning(module):
    authority = _metrics(module, solver="emd", output_dir="base", variant=False)
    variant = _metrics(module, solver="sinkhorn", output_dir="variant", variant=True)
    diff = module._scientific_solver_diff(authority, variant)
    assert diff["path"] == f"baselines.{module.OURS_METHOD_ID}.solver"


def test_scientific_diff_accepts_explicit_tau001(module):
    authority = _metrics(module, solver="emd", output_dir="base", variant=False)
    variant = _metrics(
        module,
        solver="sinkhorn",
        output_dir="variant_tau001",
        variant=True,
        sinkhorn_reg=0.01,
    )
    diff = module._scientific_solver_diff(
        authority,
        variant,
        expected_sinkhorn_reg=0.01,
    )
    assert diff["sinkhorn_reg"] == 0.01


def test_scientific_diff_rejects_enabling_or_mutating_disabled_method(module):
    authority = _metrics(module, solver="emd", output_dir="base", variant=False)
    variant = _metrics(module, solver="sinkhorn", output_dir="variant", variant=True)
    variant["resolved_config"]["baselines"]["uribe_2018_distributed_agd"][
        "enabled"
    ] = "false"
    with pytest.raises(module.FigureContractError, match="disabled-only"):
        module._scientific_solver_diff(authority, variant)


def test_merge_rejects_fallback(module):
    authority = _metrics(module, solver="emd", output_dir="base", variant=False)
    variant = _metrics(module, solver="sinkhorn", output_dir="variant", variant=True)
    variant["runs"][0]["extra"]["ot_solver_audit"]["emd_fallbacks"] = 1
    with pytest.raises(module.FigureContractError, match="emd_fallbacks"):
        module._merge_seed_metrics(authority, variant)


@pytest.mark.parametrize(
    ("scope", "field", "value"),
    [
        ("exact_emd_evaluation", "solver_requested", {"emd": 3, "sinkhorn": 0}),
        ("exact_emd_evaluation", "effective_solver", {"emd": 3, "sinkhorn": 0}),
        ("round_diagnostic", "sinkhorn_calls", 3),
        ("update_local_ot", "sinkhorn_converged", 3),
        ("unspecified", "sinkhorn_calls", 1),
        ("round_diagnostic", "sinkhorn_not_converged", 1),
    ],
)
def test_merge_rejects_inexact_purpose_scope_counts(module, scope, field, value):
    authority = _metrics(module, solver="emd", output_dir="base", variant=False)
    variant = _metrics(module, solver="sinkhorn", output_dir="variant", variant=True)
    audit = variant["runs"][0]["extra"]["ot_solver_audit"]
    audit["scopes"][scope][field] = value
    with pytest.raises(module.FigureContractError, match=scope):
        module._merge_seed_metrics(authority, variant)


def test_merge_rejects_completed_round_count_mismatch(module):
    authority = _metrics(module, solver="emd", output_dir="base", variant=False)
    variant = _metrics(module, solver="sinkhorn", output_dir="variant", variant=True)
    variant["runs"][0]["extra"]["completed_rounds"] = 3
    with pytest.raises(module.FigureContractError, match="count mismatch"):
        module._merge_seed_metrics(authority, variant)


def _variant_evidence(
    module: ModuleType,
) -> tuple[
    dict[tuple[str, int], dict[str, Any]],
    dict[tuple[str, int], dict[str, Any]],
    dict[str, Any],
]:
    jobs: dict[tuple[str, int], dict[str, Any]] = {}
    metrics_by_job: dict[tuple[str, int], dict[str, Any]] = {}
    summary_records: dict[str, Any] = {}
    for phase in ("full", "timing"):
        key = (phase, 7)
        metrics = _metrics(
            module,
            solver="sinkhorn",
            output_dir=f"variant/{phase}",
            variant=True,
        )
        audit = copy.deepcopy(metrics["runs"][0]["extra"]["ot_solver_audit"])
        validation = {
            "phase": phase,
            "seed": 7,
            "job_id": f"{phase}_seed_7",
            "completed_rounds": 2,
            "metrics": (
                f"variant/{phase}/seed_7/run/"
                f"{module.METRICS_FILENAME}"
            ),
            "metrics_sha256": "synthetic-hash",
            "audit": audit,
        }
        jobs[key] = {"validation": validation}
        metrics_by_job[key] = metrics
        summary_records[f"{phase}_seed_7"] = copy.deepcopy(validation)
    summary = {
        "claim_tier": "reproduction-variant",
        "sinkhorn_tau": 0.05,
        "evidence_status": "formal_controlled_reproduction_variant_complete",
        "validated_variant_artifacts": summary_records,
        "solver_audit_totals": {
            "sinkhorn_calls": 16,
            "sinkhorn_converged": 16,
            "sinkhorn_not_converged": 0,
            "emd_fallbacks": 0,
            "exact_emd_evaluation_calls": 8,
        },
        "aggregate": {
            "stable_round": {
                "sinkhorn": {"num_right_censored": 1, "num_observed": 0}
            }
        },
    }
    return jobs, metrics_by_job, summary


def _patch_synthetic_evidence_paths(module: ModuleType, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        module,
        "_variant_path",
        lambda _root, phase, _seed: module.PROJECT_ROOT
        / "variant"
        / phase
        / "seed_7"
        / "run"
        / module.METRICS_FILENAME,
    )
    monkeypatch.setattr(module, "_sha256", lambda _path: "synthetic-hash")


def test_variant_evidence_aligns_metrics_manifest_summary_and_aggregate(
    module, monkeypatch
):
    jobs, metrics_by_job, summary = _variant_evidence(module)
    monkeypatch.setattr(module, "SEEDS", (7,))
    _patch_synthetic_evidence_paths(module, monkeypatch)
    module._validate_variant_evidence(summary, jobs, metrics_by_job)


def test_variant_evidence_rejects_manifest_scope_mismatch(module, monkeypatch):
    jobs, metrics_by_job, summary = _variant_evidence(module)
    monkeypatch.setattr(module, "SEEDS", (7,))
    _patch_synthetic_evidence_paths(module, monkeypatch)
    jobs[("full", 7)]["validation"]["audit"]["scopes"]["round_diagnostic"][
        "sinkhorn_calls"
    ] = 3
    with pytest.raises(module.FigureContractError, match="round_diagnostic"):
        module._validate_variant_evidence(summary, jobs, metrics_by_job)


def test_variant_evidence_rejects_summary_aggregate_mismatch(module, monkeypatch):
    jobs, metrics_by_job, summary = _variant_evidence(module)
    monkeypatch.setattr(module, "SEEDS", (7,))
    _patch_synthetic_evidence_paths(module, monkeypatch)
    summary["solver_audit_totals"]["exact_emd_evaluation_calls"] = 7
    with pytest.raises(module.FigureContractError, match="aggregate"):
        module._validate_variant_evidence(summary, jobs, metrics_by_job)


def test_validate_existing_rejects_stale_input_evidence(module, tmp_path, monkeypatch):
    output_root = tmp_path / "figure3"
    output_root.mkdir()
    manifest_path = output_root / module.MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps({"status": "complete", "inputs": {"old": True}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        module,
        "_prepare_inputs",
        lambda *_args, **_kwargs: ([], [], {"fresh": True}),
    )
    with pytest.raises(module.FigureContractError, match="fresh inputs"):
        module.validate_existing(output_root)


def test_prepare_inputs_rejects_renderer_source_drift(module, tmp_path, monkeypatch):
    changed_renderer = tmp_path / "renderer.py"
    changed_renderer.write_text("# changed\n", encoding="utf-8")
    monkeypatch.setattr(module, "PLOT_SOURCE", changed_renderer)
    with pytest.raises(module.FigureContractError, match="renderer source SHA256"):
        module._prepare_inputs(tmp_path / "out", write=False)


def _native_timing_metrics(
    module: ModuleType,
    *,
    rounds: int = 22,
    runtime: float = 160.0,
) -> dict[str, Any]:
    return {
        "convergence_policy": {
            "enabled": True,
            "metric": "objective_change",
            "tolerance": 1.0e-5,
            "patience": 5,
            "min_rounds": 20,
        },
        "runs": [
            {
                "method_id": module.OURS_METHOD_ID,
                "runtime": {"total_seconds": runtime},
                "communication": {
                    "rounds": rounds,
                    "communication_bytes": rounds * 400,
                    "communication_scalars": rounds * 50,
                },
                "computation": {
                    "rounds": rounds,
                    "training_cost_entries": rounds * 100,
                    "objective_cost_entries": rounds * 150,
                },
                "extra": {
                    "completed_rounds": rounds,
                    "converged": True,
                    "convergence_metric": "objective_change",
                    "convergence_tolerance": 1.0e-5,
                    "convergence_patience": 5,
                    "min_rounds": 20,
                    "stopping_reason": "objective_change_tolerance",
                },
            }
        ],
    }


def test_native_timing_uses_observed_stop_not_right_censoring(module):
    sample = module._native_ours_timing_sample(
        _native_timing_metrics(module, rounds=23, runtime=163.5)
    )
    assert sample == (23, 163.5, 9200, 1150, 5750)


def test_native_timing_rejects_nonconverged_run(module):
    metrics = _native_timing_metrics(module)
    metrics["runs"][0]["extra"]["converged"] = False
    with pytest.raises(module.FigureContractError, match="extra.converged"):
        module._native_ours_timing_sample(metrics)


def test_six_method_authority_uses_current_metrics_and_audited_rendering(module):
    assert module.SIX_METHOD_AUTHORITY_ROOT.name == "source_metrics"
    assert (
        module.SIX_METHOD_SUMMARY.parents[1].name
        == "final_figure"
    )
    assert module._sha256(module.SIX_METHOD_SUMMARY) == (
        "8c4341c486c5bcf9013642c3a74a901b2d66f71e2fedc1f1d0477ac1266710b8"
    )


def test_shared_uniform_baheri_uses_completed_outer_objective_trace(module):
    for seed in module.SEEDS:
        metrics = module._read_json(module._authority_path("full", seed))
        run = module._run_by_id(metrics, "baheri_2025_log_gossip_sinkhorn")
        trajectory = run["trajectory"]
        rounds = trajectory["cumulative_communication_rounds"]
        values = trajectory["objective_values"]
        assert rounds[0] == 0
        assert len(rounds) == len(values)
        assert len(rounds) == len(trajectory["rounds"])
        assert "communication_checkpoints" not in trajectory
        assert run["extra"]["initialization"] == "shared_uniform"
        assert run["extra"]["communication_checkpoint_semantics"] == "not_recorded"
        assert run["extra"]["initialization_audit"][
            "round_zero_objective_uses_actual_algorithm_state"
        ]
        assert any(
            later > earlier
            for earlier, later in zip(values, values[1:], strict=False)
        )


def test_legacy_projective_stop_curve_adapter_is_removed(module):
    assert not hasattr(module, "_install_frozen_six_method_curve_adapter")


def test_patch_summary_marks_best_observed_checkpoint(module, tmp_path, monkeypatch):
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "methods": {
                    module.OURS_METHOD_ID: {
                        "convergence_time_mean_seconds": 500.0,
                    }
                },
                "improvement_comparisons": {
                    "estimated_convergence_time": {"relative_reduction_percent": 10.0}
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "SEEDS", (7, 8))
    timing_paths = [tmp_path / "timing7.json", tmp_path / "timing8.json"]
    timing_paths[0].write_text(
        json.dumps(_native_timing_metrics(module, rounds=22, runtime=160.0)),
        encoding="utf-8",
    )
    timing_paths[1].write_text(
        json.dumps(_native_timing_metrics(module, rounds=23, runtime=166.0)),
        encoding="utf-8",
    )
    curve_paths = [tmp_path / "curve7.json", tmp_path / "curve8.json"]
    for seed, curve_path, values in zip(
        (7, 8),
        curve_paths,
        ([0.2, 0.1, 0.15], [0.21, 0.11, 0.16]),
        strict=True,
    ):
        curve_path.write_text(
            json.dumps(
                {
                    "resolved_config": {"seed": seed},
                    "runs": [
                        {
                            "method_id": module.OURS_METHOD_ID,
                            "trajectory": {
                                "rounds": [1, 2, 500],
                                "objective_values": values,
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
    result = module._patch_summary_for_best_observed_ours(
        summary_path,
        curve_paths,
        timing_paths,
        best_to_round500_paired_mean_percent=50.0,
    )
    patched = json.loads(summary_path.read_text(encoding="utf-8"))
    assert (
        patched["methods"][module.OURS_METHOD_ID]["convergence_time_status"]
        == "estimated_at_post_hoc_best_observed_checkpoint"
    )
    assert patched["methods"][module.OURS_METHOD_ID]["num_right_censored"] == 0
    assert result["round_samples"] == [2, 2]
    assert result["objective_samples"] == [0.1, 0.11]
    assert result["interpretation"] == "best_observed_checkpoint_not_convergence"


def test_patch_tex_uses_appendix_path_label_caption_and_best_checkpoint(module, tmp_path):
    path = tmp_path / "figure.tex"
    path.write_text(
        (
            module.PROJECT_ROOT
            / "outputs"
            / "figure3_added_baselines"
            / "final_figure"
            / "decentralized_baseline_wb_objective_curves_figure.tex"
        ).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    module._patch_figure_tex(
        path,
        {
            "runtime_mean_seconds": 14.74,
            "runtime_sample_std_seconds": 0.95,
            "best_to_round500_exact_emd_paired_mean_percent": 4.4779,
        },
    )
    text = path.read_text(encoding="utf-8")
    assert "Figures/figure3_sinkhorn.pdf" in text
    assert r"\label{fig:gaussian-sinkhorn-tau001}" in text
    assert "Additional Sinkhorn variant" in text
    assert "main-text EMD Figure~3 remains unchanged" in text
    assert "all five occur at Round~2" in text
    assert r"14.74$\pm$0.95-second time" in text
    assert r"Ours--Sinkhorn ($\tau=0.01$)" in text
    assert r"A$^2$DWB~\citep{zhang2023asynchronous}" in text
    assert "legacy Figure 3" not in text
    assert "main Figure 3 macro definitions are absent" in text
    assert r"\usepackage{graphicx,xcolor,tikz,float,amsmath}" in text
    assert r"\begin{figure}[H]" in text
    assert "post-hoc" in text
    assert "not a convergence claim" in text
    assert "A$^2$DWB is a controlled fixed-support comparator" in text


def test_formal_best_to_round500_exact_emd_paired_mean(module):
    paths = [
        module._variant_path(
            module.PROJECT_ROOT
            / "tmp"
            / "recovery"
            / "sinkhorn_output_cleanup"
            / "sinkhorn_tau_001_variant"
            / "figure3",
            "full",
            seed,
        )
        for seed in module.SEEDS
    ]
    assert module._ours_best_to_round500_paired_mean_percent(paths) == pytest.approx(
        4.4778800363
    )


def test_dry_run_contract_uses_formal_inputs(module):
    variant_root = (
        module.PROJECT_ROOT
        / "tmp"
        / "recovery"
        / "sinkhorn_output_cleanup"
        / "sinkhorn_tau_001_variant"
        / "figure3"
    )
    full, timing, evidence = module._prepare_inputs(
        module.DEFAULT_OUTPUT,
        write=False,
        variant_root=variant_root,
        expected_sinkhorn_reg=0.01,
    )
    assert len(full) == len(timing) == len(module.SEEDS)
    assert evidence["scientific_diff"]["base"] == "emd"
    assert evidence["scientific_diff"]["variant"] == "sinkhorn"
