import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import matplotlib.pyplot as plt
import pytest

from provenance_chain_fixture import attach_five_seed_provenance


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from decentralized_wb.added_baseline_provenance import artifact_record, validate_merged_provenance


METHOD_IDS = (
    "ours_decentralized_free_support_itg",
    "uribe_2018_distributed_agd",
    "dvurechenskii_2018_apdsgd",
    "kroshnin_2019_accelerated_dual",
    "zhang_2023_a2dwb",
)
EXPECTED_METHOD_COLORS = {
    "ours_decentralized_free_support_itg": "#b23a48",
    "uribe_2018_distributed_agd": "#0072b2",
    "dvurechenskii_2018_apdsgd": "#d55e00",
    "kroshnin_2019_accelerated_dual": "#56b4e9",
    "zhang_2023_a2dwb": "#7a5195",
}
EXPECTED_CURVE_MARKERS = dict(
    zip(METHOD_IDS, ("^", "s", "D", "o", "X"))
)
EXPECTED_RUNTIME_BAR_HATCHES = dict(
    zip(METHOD_IDS, ("///", r"\\\\", "xx", "..", "---"))
)
EXPECTED_OBJECTIVE_AXIS_LIMITS = (
    0.07309520803814361,
    0.2394245074974851,
)
EXPECTED_RUNTIME_AXIS_LIMITS = (
    -93.84792971003795,
    922.8379754787574,
)


def _load_module():
    path = PROJECT_ROOT / "scripts" / "assemble_added_baseline_manuscript.py"
    spec = importlib.util.spec_from_file_location("assemble_added_baseline_manuscript", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_render_sidecars(tmp_path, figure_pdf, figure_tex, table_tex):
    tmp_path.mkdir(parents=True, exist_ok=True)
    curve_paths = []
    timing_paths = []
    for seed in (11, 22, 33, 44, 55):
        curve = tmp_path / f"curve_{seed}.json"
        timing = tmp_path / f"timing_{seed}.json"
        payload = {"resolved_config": {"seed": seed}, "runs": []}
        curve.write_text(json.dumps(payload), encoding="utf-8")
        timing.write_text(json.dumps(payload), encoding="utf-8")
        curve_paths.append(curve)
        timing_paths.append(timing)
    attach_five_seed_provenance(curve_paths, timing_paths)
    curve_payloads = [
        json.loads(path.read_text(encoding="utf-8")) for path in curve_paths
    ]
    root = validate_merged_provenance(
        curve_metric_paths=curve_paths,
        curve_payloads=curve_payloads,
        timing_metric_paths=timing_paths,
    )
    failed_manifest = tmp_path / "failed_formal_manifest.json"
    failed_manifest.write_text(
        json.dumps({"failed_seeds": [3431, 3457]}),
        encoding="utf-8",
    )
    amendment = {
        "schema": "a2dwb_post_formal_protocol_amendment_provenance_v1",
        "id": "a2dwb_cancellation_ratio_category_error_amendment_v1",
        "status": "post_formal_protocol_amendment",
        "reason": (
            "the legacy elementwise cancellation ratio is a state-decomposition "
            "condition proxy, not a measured floating-point reconstruction error"
        ),
        "legacy_gate": "cancellation_ratio_bounded",
        "replacement_gate": "softmax_reconstruction_error_bounded",
        "gamma_reopened": False,
        "screening_or_ranking_reopened": False,
        "legacy_formal_metrics_reused_as_pass_evidence": False,
        "qualification": {
            "artifact": root["qualification"]["path"],
            "sha256": root["qualification"]["sha256"],
        },
        "numerical_audit_protocol": "a2dwb_softmax_centered_extended_precision_v2",
        "numerical_audit_thresholds": {
            "max_expression_relative_error": 1.0658141036401506e-14,
            "max_softmax_input_reconstruction_error": 1.0e-12,
            "max_primal_weight_l1_reconstruction_error": 1.0e-10,
        },
        "reference_precision": {
            "dtype": "longdouble",
            "bits": 64,
            "float64_bits": 53,
        },
        "failed_formal_manifest": {
            "artifact": str(failed_manifest),
            "sha256": hashlib.sha256(failed_manifest.read_bytes()).hexdigest(),
            "source_contract_sha256": "a" * 64,
            "legacy_qualification_sha256": "b" * 64,
            "failed_seeds": [3431, 3457],
            "legacy_failure_gate": "cancellation_ratio_bounded",
            "legacy_metrics_reused_as_pass_evidence": False,
        },
    }
    figure_methods: dict[str, dict[str, object]] = {
        method_id: {"label": method_id} for method_id in METHOD_IDS
    }
    table_methods = {
        method_id: {"wall_clock": {"mean": 1.0, "std": 0.0}}
        for method_id in METHOD_IDS
    }
    per_seed = {}
    for seed in root["seeds"]:
        per_seed[str(seed)] = {}
        for method_id in METHOD_IDS:
            horizon_round = 500
            observed_round = 25
            stable_observed = seed != 55
            checkpoint_round = observed_round if stable_observed else horizon_round
            per_seed[str(seed)][method_id] = {
                "wall_clock": 1.0,
                "checkpoint_observation_time_seconds": 1.0,
                "stable_observed": stable_observed,
                "right_censored": not stable_observed,
                "checkpoint_round": checkpoint_round,
                "observation_horizon_round": horizon_round,
                "stable_round": observed_round if stable_observed else None,
            }
    figure_summary = tmp_path / "figure_summary.json"
    table_sidecar = tmp_path / "table_sidecar.json"
    figure_summary.write_text(
        json.dumps(
            {
                "provenance_root": root,
                "protocol_amendment": amendment,
                "rendering_contract": {
                    "curve_method_ids": list(METHOD_IDS),
                    "timing_method_ids": list(METHOD_IDS),
                    "x_axis_label": "Round",
                    "objective_axis_limits": list(
                        EXPECTED_OBJECTIVE_AXIS_LIMITS
                    ),
                    "runtime_axis_limits": list(
                        EXPECTED_RUNTIME_AXIS_LIMITS
                    ),
                    "method_colors": dict(EXPECTED_METHOD_COLORS),
                    "curve_markers": dict(EXPECTED_CURVE_MARKERS),
                    "runtime_bar_hatches": dict(
                        EXPECTED_RUNTIME_BAR_HATCHES
                    ),
                },
                "convergence_definition": {
                    "grid": "method-specific observed checkpoints",
                },
                "controlled_adaptation_scope": {
                    "included_controlled_method_ids": ["zhang_2023_a2dwb"],
                },
                "methods": figure_methods,
                "rendered_artifacts": {
                    "figure_pdf": artifact_record(figure_pdf),
                    "figure_tex": artifact_record(figure_tex),
                },
            }
        ),
        encoding="utf-8",
    )
    table_sidecar.write_text(
        json.dumps(
            {
                "provenance_root": root,
                "protocol_amendment": amendment,
                "methods": table_methods,
                "per_seed": per_seed,
                "controlled_comparator_constraints": {
                    "right_censor_visual_semantics": (
                        "upward_arrow_no_bar_top_text"
                    ),
                    "fully_observed_uncertainty": (
                        "five_seed_sample_standard_deviation"
                    ),
                },
                "rendered_artifacts": {"table_tex": artifact_record(table_tex)},
            }
        ),
        encoding="utf-8",
    )
    return figure_summary, table_sidecar


def test_assemble_replaces_only_declared_manuscript_members(tmp_path):
    module = _load_module()
    figure_pdf = tmp_path / "figure.pdf"
    figure, axis = plt.subplots()
    axis.plot([0, 1], [0, 1])
    figure.savefig(figure_pdf)
    plt.close(figure)
    figure_tex = tmp_path / "figure.tex"
    figure_tex.write_text(
        "\n".join(
            [
                r"\usetikzlibrary{calc,patterns}",
                r"\providecolor{BaselineZhangFigureColor}{HTML}{7A5195}",
                r"\begin{figure}[t]",
                r"\BaselineObjectiveLinkedFigure[0.91\linewidth]{Figures/decentralized_baseline_wb_objective_curves.pdf}",
                r"\caption{Controlled fixed-support adaptations, not paper-exact reproductions.}",
                r"\label{fig:decentralized_baseline_wb_objective_curves}",
                r"\end{figure}",
            ]
        ),
        encoding="utf-8",
    )
    table_tex = tmp_path / "table.tex"
    table_tex.write_text(
        "\n".join(
            [
                r"\begin{table*}[t]",
                r"\caption{Five-method controlled table.}",
                r"\label{tab:decentralized-baseline-comparison}",
                r"\begin{tabular}{l}A$^2$DWB$^\dagger$\end{tabular}",
                r"\end{table*}",
            ]
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "expanded"
    output_zip = tmp_path / "revised.zip"
    figure_summary, table_sidecar = _write_render_sidecars(
        tmp_path, figure_pdf, figure_tex, table_tex
    )

    provenance = module.assemble(
        source_zip=PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip",
        figure_pdf=figure_pdf,
        figure_tex=figure_tex,
        appendix_table_tex=table_tex,
        figure_summary_json=figure_summary,
        table_sidecar_json=table_sidecar,
        output_dir=output_dir,
        output_zip=output_zip,
    )

    assert output_zip.is_file()
    assert output_zip.with_suffix(".provenance.json").is_file()
    persisted = json.loads(output_zip.with_suffix(".provenance.json").read_text(encoding="utf-8"))
    assert persisted == provenance
    assert provenance["claim_tier"] == "controlled-baseline"
    assert provenance["provenance_root"]["num_seeds"] == 5
    assert provenance["figure_summary"]["sha256"]
    assert provenance["table_sidecar"]["sha256"]
    assert provenance["member_count"] == 39
    with zipfile.ZipFile(output_zip) as archive:
        assert archive.testzip() is None
        main = archive.read(module.MAIN_MEMBER).decode("utf-8")
        appendix = archive.read(module.APPENDIX_MEMBER).decode("utf-8")
        bibliography = archive.read(module.BIB_MEMBER).decode("utf-8")
        assert archive.read(module.FIGURE_MEMBER) == figure_pdf.read_bytes()
        assert archive.read(module.ICLR_FIGURE_MEMBER) == figure_pdf.read_bytes()
    assert "a controlled fixed-support comparator based on" in main
    assert "compares five external" in main
    assert "A$^2$DWB is a fixed-support controlled comparator" in main
    assert "normalized full-network sweep of 1,024 activations" in main
    assert "lower bounds/right-censors" in main
    assert "upward arrows without bar-top text labels" in main
    assert "five-seed sample standard deviation" in main
    assert "all five methods" in main
    assert "Baheri" not in main
    assert main.count(r"\label{fig:decentralized_baseline_wb_objective_curves}") == 1
    assert "Checkpoint-aligned observation times" in appendix
    assert "right-censored observation and is never treated as stable" in appendix
    assert "A$^2$DWB, one Round is a normalized full-network sweep" in appendix
    assert "upward arrows without bar-top text labels" in appendix
    assert "five-seed sample" in appendix
    assert "all five" in appendix
    assert "Baheri" not in appendix
    assert "versioned post-formal protocol amendment" in appendix
    assert "condition proxy as a measured" in appendix
    assert "screening and ranking" in appendix
    assert "legacy formal metrics" in appendix
    assert appendix.count(r"\label{tab:decentralized-baseline-comparison}") == 1
    assert "Five-method controlled table" in appendix
    with zipfile.ZipFile(
        PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip"
    ) as source:
        assert bibliography == source.read(module.BIB_MEMBER).decode("utf-8")
    assert provenance["protocol_amendment"]["gamma_reopened"] is False


def test_assemble_rejects_root_mismatch_and_fake_pdf(tmp_path):
    module = _load_module()
    figure_pdf = tmp_path / "figure.pdf"
    figure, axis = plt.subplots()
    axis.plot([0, 1], [1, 0])
    figure.savefig(figure_pdf)
    plt.close(figure)
    figure_tex = tmp_path / "figure.tex"
    figure_tex.write_text("figure", encoding="utf-8")
    table_tex = tmp_path / "table.tex"
    table_tex.write_text("table", encoding="utf-8")
    figure_summary, matching_table_sidecar = _write_render_sidecars(
        tmp_path / "chain_a", figure_pdf, figure_tex, table_tex
    )
    _, table_sidecar = _write_render_sidecars(
        tmp_path / "chain_b", figure_pdf, figure_tex, table_tex
    )
    with pytest.raises(ValueError, match="provenance roots differ"):
        module.assemble(
            source_zip=PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip",
            figure_pdf=figure_pdf,
            figure_tex=figure_tex,
            appendix_table_tex=table_tex,
            figure_summary_json=figure_summary,
            table_sidecar_json=table_sidecar,
            output_dir=tmp_path / "mismatch_dir",
            output_zip=tmp_path / "mismatch.zip",
        )

    figure_tex.write_text("tampered figure", encoding="utf-8")
    with pytest.raises(ValueError, match="figure TeX SHA256 mismatch"):
        module.assemble(
            source_zip=PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip",
            figure_pdf=figure_pdf,
            figure_tex=figure_tex,
            appendix_table_tex=table_tex,
            figure_summary_json=figure_summary,
            table_sidecar_json=matching_table_sidecar,
            output_dir=tmp_path / "tampered_dir",
            output_zip=tmp_path / "tampered.zip",
        )

    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n% fake\n%%EOF\n")
    with pytest.raises(ValueError, match="structurally incomplete"):
        module.assemble(
            source_zip=PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip",
            figure_pdf=fake_pdf,
            figure_tex=figure_tex,
            appendix_table_tex=table_tex,
            figure_summary_json=figure_summary,
            table_sidecar_json=table_sidecar,
            output_dir=tmp_path / "fake_dir",
            output_zip=tmp_path / "fake.zip",
        )


def test_assemble_rejects_incomplete_method_and_amendment_contracts(tmp_path):
    module = _load_module()
    figure_pdf = tmp_path / "figure.pdf"
    figure, axis = plt.subplots()
    axis.plot([0, 1], [0, 1])
    figure.savefig(figure_pdf)
    plt.close(figure)
    figure_tex = tmp_path / "figure.tex"
    figure_tex.write_text("figure", encoding="utf-8")
    table_tex = tmp_path / "table.tex"
    table_tex.write_text("table", encoding="utf-8")

    figure_summary, table_sidecar = _write_render_sidecars(
        tmp_path / "method_contract",
        figure_pdf,
        figure_tex,
        table_tex,
    )
    summary = json.loads(figure_summary.read_text(encoding="utf-8"))
    summary["rendering_contract"]["curve_method_ids"].remove(
        "zhang_2023_a2dwb"
    )
    figure_summary.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="exact five-method objective contract"):
        module.assemble(
            source_zip=PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip",
            figure_pdf=figure_pdf,
            figure_tex=figure_tex,
            appendix_table_tex=table_tex,
            figure_summary_json=figure_summary,
            table_sidecar_json=table_sidecar,
            output_dir=tmp_path / "method_contract_output",
            output_zip=tmp_path / "method_contract.zip",
        )

    figure_summary, table_sidecar = _write_render_sidecars(
        tmp_path / "timing_contract",
        figure_pdf,
        figure_tex,
        table_tex,
    )
    summary = json.loads(figure_summary.read_text(encoding="utf-8"))
    summary["rendering_contract"]["timing_method_ids"] = list(METHOD_IDS[:4])
    figure_summary.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="exact five-method timing contract"):
        module.assemble(
            source_zip=PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip",
            figure_pdf=figure_pdf,
            figure_tex=figure_tex,
            appendix_table_tex=table_tex,
            figure_summary_json=figure_summary,
            table_sidecar_json=table_sidecar,
            output_dir=tmp_path / "timing_contract_output",
            output_zip=tmp_path / "timing_contract.zip",
        )

    figure_summary, table_sidecar = _write_render_sidecars(
        tmp_path / "amendment_contract",
        figure_pdf,
        figure_tex,
        table_tex,
    )
    table_payload = json.loads(table_sidecar.read_text(encoding="utf-8"))
    table_payload["protocol_amendment"]["gamma_reopened"] = True
    table_sidecar.write_text(json.dumps(table_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol amendments differ"):
        module.assemble(
            source_zip=PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip",
            figure_pdf=figure_pdf,
            figure_tex=figure_tex,
            appendix_table_tex=table_tex,
            figure_summary_json=figure_summary,
            table_sidecar_json=table_sidecar,
            output_dir=tmp_path / "amendment_contract_output",
            output_zip=tmp_path / "amendment_contract.zip",
        )


def test_assemble_rejects_missing_checkpoint_time_and_source_anchor_ambiguity(tmp_path):
    module = _load_module()
    figure_pdf = tmp_path / "figure.pdf"
    figure, axis = plt.subplots()
    axis.plot([0, 1], [0, 1])
    figure.savefig(figure_pdf)
    plt.close(figure)
    figure_tex = tmp_path / "figure.tex"
    figure_tex.write_text("figure", encoding="utf-8")
    table_tex = tmp_path / "table.tex"
    table_tex.write_text("table", encoding="utf-8")
    figure_summary, table_sidecar = _write_render_sidecars(
        tmp_path / "wall_clock",
        figure_pdf,
        figure_tex,
        table_tex,
    )
    table_payload = json.loads(table_sidecar.read_text(encoding="utf-8"))
    table_payload["per_seed"]["11"]["zhang_2023_a2dwb"][
        "checkpoint_observation_time_seconds"
    ] = None
    table_sidecar.write_text(json.dumps(table_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint-aligned observation time"):
        module.assemble(
            source_zip=PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip",
            figure_pdf=figure_pdf,
            figure_tex=figure_tex,
            appendix_table_tex=table_tex,
            figure_summary_json=figure_summary,
            table_sidecar_json=table_sidecar,
            output_dir=tmp_path / "wall_clock_output",
            output_zip=tmp_path / "wall_clock.zip",
        )

    figure_summary, table_sidecar = _write_render_sidecars(
        tmp_path / "right_censor",
        figure_pdf,
        figure_tex,
        table_tex,
    )
    table_payload = json.loads(table_sidecar.read_text(encoding="utf-8"))
    censored = table_payload["per_seed"]["55"]["zhang_2023_a2dwb"]
    censored["stable_round"] = 500
    table_sidecar.write_text(json.dumps(table_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="horizon lower-bound/right-censor"):
        module.assemble(
            source_zip=PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip",
            figure_pdf=figure_pdf,
            figure_tex=figure_tex,
            appendix_table_tex=table_tex,
            figure_summary_json=figure_summary,
            table_sidecar_json=table_sidecar,
            output_dir=tmp_path / "right_censor_output",
            output_zip=tmp_path / "right_censor.zip",
        )

    with zipfile.ZipFile(
        PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip"
    ) as archive:
        main = archive.read(module.MAIN_MEMBER).decode("utf-8")
    start_token = r"\usetikzlibrary{calc,patterns}"
    label_token = r"\label{fig:decentralized_baseline_wb_objective_curves}"
    with pytest.raises(ValueError, match="start token must occur exactly once"):
        module._replace_figure_block(
            main + "\n" + start_token,
            label_token,
        )
    with pytest.raises(ValueError, match="exactly one Figure 3 label"):
        module._replace_figure_block(
            main.replace(label_token, label_token + "\n" + label_token),
            label_token,
        )


@pytest.mark.parametrize(
    "unsafe_member",
    [
        "/absolute.tex",
        "../escape.tex",
        r"nested\escape.tex",
        "nested//noncanonical.tex",
    ],
)
def test_source_zip_member_validation_rejects_unsafe_names(tmp_path, unsafe_member):
    module = _load_module()
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(unsafe_member, "unsafe")
    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(ValueError, match="unsafe or noncanonical"):
            module._validated_source_members(archive)


def test_source_zip_member_validation_rejects_duplicates_and_unfrozen_zip(tmp_path):
    module = _load_module()
    duplicate_path = tmp_path / "duplicate.zip"
    with pytest.warns(UserWarning, match="Duplicate name"):
        with zipfile.ZipFile(duplicate_path, "w") as archive:
            archive.writestr("same.tex", "first")
            archive.writestr("same.tex", "second")
    with zipfile.ZipFile(duplicate_path) as archive:
        with pytest.raises(ValueError, match="duplicate member names"):
            module._validated_source_members(archive)

    unfrozen = tmp_path / "unfrozen.zip"
    unfrozen.write_bytes(
        (PROJECT_ROOT / "Decentralized_Free_Support_Wasserstein_Barycenter.zip").read_bytes()
        + b"tamper"
    )
    figure_pdf = tmp_path / "figure.pdf"
    figure, axis = plt.subplots()
    axis.plot([0, 1], [0, 1])
    figure.savefig(figure_pdf)
    plt.close(figure)
    figure_tex = tmp_path / "figure.tex"
    figure_tex.write_text("figure", encoding="utf-8")
    table_tex = tmp_path / "table.tex"
    table_tex.write_text("table", encoding="utf-8")
    figure_summary, table_sidecar = _write_render_sidecars(
        tmp_path / "unfrozen",
        figure_pdf,
        figure_tex,
        table_tex,
    )
    with pytest.raises(ValueError, match="differs from the frozen manuscript authority"):
        module.assemble(
            source_zip=unfrozen,
            figure_pdf=figure_pdf,
            figure_tex=figure_tex,
            appendix_table_tex=table_tex,
            figure_summary_json=figure_summary,
            table_sidecar_json=table_sidecar,
            output_dir=tmp_path / "unfrozen_output",
            output_zip=tmp_path / "unfrozen_output.zip",
        )
