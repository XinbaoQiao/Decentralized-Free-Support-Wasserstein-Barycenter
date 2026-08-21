import importlib.util
import json
from pathlib import Path

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = PROJECT_ROOT / "scripts" / "run_sinkhorn_variant_experiment.py"
    spec = importlib.util.spec_from_file_location("run_sinkhorn_variant_experiment", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _configs():
    base = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_1024.yaml").read_text(encoding="utf-8")
    )
    variant = yaml.safe_load(
        (
            PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_1024_sinkhorn.yaml"
        ).read_text(encoding="utf-8")
    )
    return base, variant


def _metrics(
    module,
    *,
    seed: int,
    solver: str,
    values=(2.0, 1.002, 1.0005, 1.0),
    runtime=10.0,
    curve_shift=0.0,
    right_censored=False,
):
    enabled = {
        method_id: {"enabled": method_id == module.OURS_METHOD_ID}
        for method_id in module.ALL_METHOD_IDS
    }
    enabled[module.OURS_METHOD_ID]["solver"] = solver
    extra = {
        "solver": solver,
        "allow_emd_fallback": solver != "sinkhorn",
        "requested_rounds": 500,
        "completed_rounds": 500,
    }
    calls = module.EXPECTED_UPDATE_CALLS

    def scope(emd, sinkhorn):
        iterations = (
            {"count": sinkhorn, "total": sinkhorn * 2, "min": 2, "max": 2, "mean": 2.0}
            if sinkhorn
            else {"count": 0, "total": 0, "min": None, "max": None, "mean": None}
        )
        return {
            "sinkhorn_calls": sinkhorn,
            "converged_count": sinkhorn,
            "sinkhorn_converged": sinkhorn,
            "nonconverged_count": 0,
            "sinkhorn_not_converged": 0,
            "fallback_count": 0,
            "emd_fallbacks": 0,
            "solver_requested": {"emd": emd, "sinkhorn": sinkhorn},
            "effective_solver": {"emd": emd, "sinkhorn": sinkhorn},
            "effective_solver_status": "mixed" if emd and sinkhorn else ("sinkhorn" if sinkhorn else ("emd" if emd else "none")),
            "iterations": iterations,
            "max_final_error": 1.0e-12 if sinkhorn else None,
        }

    if solver == "sinkhorn":
        scopes = {
            "update_local_ot": scope(0, calls),
            "round_diagnostic": scope(0, calls),
            "exact_emd_evaluation": scope(calls, 0),
            "unspecified": scope(0, 0),
        }
        aggregate = scope(calls, calls * 2)
    else:
        scopes = {
            "update_local_ot": scope(calls, 0),
            "round_diagnostic": scope(calls, 0),
            "exact_emd_evaluation": scope(calls, 0),
            "unspecified": scope(0, 0),
        }
        aggregate = scope(calls * 3, 0)
    extra["ot_solver_audit"] = {
        **aggregate,
        "numeric_contract": dict(module.EXPECTED_SINKHORN_NUMERIC_CONTRACT),
        "scopes": scopes,
    }
    right_censored_value = min(float(value) for value in values[:3])
    right_censored_value += max(0.01, abs(right_censored_value) * 0.01)
    objective_values = (
        [float(values[0]) + curve_shift]
        + [float(values[1]) + curve_shift] * 98
        + [float(values[2]) + curve_shift] * 151
        + [
            (right_censored_value if right_censored else float(values[3])) + curve_shift
        ]
        * 250
    )
    return {
        "measure_setting": {"num_measures": 1024},
        "thread_environment": {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        },
        "common_initialization": {"initial_wb_objective": 3.0 + curve_shift},
        "resolved_config": {
            "seed": seed,
            "measure_setting": {
                "data_seed": seed,
                "train_sample_seed": seed + 1,
                "eval_sample_seed": seed + 2,
            },
            "graph": {"seed": seed + 20},
            "budget": {"rounds": 500},
            "evaluation": {"objective_solver": "emd", "sinkhorn_reg": 0.05},
            "baselines": enabled,
        },
        "runs": [
            {
                "method_id": module.OURS_METHOD_ID,
                "final_wb_objective": objective_values[-1],
                "objective": {"source": "emd"},
                "trajectory": {
                    "rounds": list(range(1, 501)),
                    "objective_values": objective_values,
                    "cumulative_runtime_seconds": [
                        runtime * round_number / 501.0
                        for round_number in range(1, 501)
                    ],
                },
                "runtime": {"total_seconds": runtime},
                "extra": extra,
            }
        ],
    }


def test_scientific_diff_guard_allows_only_metadata_output_and_solver():
    module = _load_module()
    base, variant = _configs()
    evidence = module.assert_controlled_config_diff(base, variant)

    solver_path = f"baselines.{module.OURS_METHOD_ID}.solver"
    assert evidence["status"] == "passed"
    assert evidence["scientific_change"] == {
        solver_path: {"base": "emd", "variant": "sinkhorn"}
    }
    assert evidence["evaluation_contract"] == {
        "objective_solver": "emd",
        "sinkhorn_reg": 0.05,
    }

    variant["budget"]["rounds"] = 499
    with pytest.raises(module.ExperimentContractError, match="budget.rounds"):
        module.assert_controlled_config_diff(base, variant)


def test_job_command_pins_seed_compute_selection_and_cpu_environment(tmp_path):
    module = _load_module()
    jobs = module.build_jobs(seeds=[3419, 3431], output_root=tmp_path, python="python-test")

    assert [job.job_id for job in jobs] == [
        "emd_seed_3419",
        "sinkhorn_seed_3419",
        "emd_seed_3431",
        "sinkhorn_seed_3431",
    ]
    for job in jobs:
        command = list(job.command)
        overrides = {}
        for index, value in enumerate(command[:-1]):
            if value == "--override":
                key, raw = command[index + 1].split("=", 1)
                overrides[key] = raw
        assert overrides["seed"] == str(job.seed)
        assert overrides["measure_setting.data_seed"] == str(job.seed)
        assert overrides["measure_setting.train_sample_seed"] == str(job.seed + 1)
        assert overrides["measure_setting.eval_sample_seed"] == str(job.seed + 2)
        assert overrides["graph.seed"] == str(job.seed + 20)
        assert f"baselines.{module.OURS_METHOD_ID}.enabled" not in overrides
        assert all(
            overrides[f"baselines.{method_id}.enabled"] == "false"
            for method_id in module.ALL_METHOD_IDS
            if method_id != module.OURS_METHOD_ID
        )
    assert module.THREAD_ENV["CUDA_VISIBLE_DEVICES"] == ""
    assert set(module.THREAD_ENV.values()) == {"", "1"}


def test_validator_requires_exact_emd_and_sinkhorn_audit(tmp_path):
    module = _load_module()
    path = tmp_path / "metrics.json"
    metrics = _metrics(module, seed=3407, solver="sinkhorn")
    path.write_text(json.dumps(metrics), encoding="utf-8")
    (tmp_path / module.RESOLVED_CONFIG_FILENAME).write_text(
        yaml.safe_dump(metrics["resolved_config"]),
        encoding="utf-8",
    )

    evidence = module.validate_metrics(path, solver="sinkhorn", seed=3407)
    assert evidence["final_exact_emd_wb_objective"] == 1.0
    assert evidence["stable_relative_gap_0_1pct_round"] == 100
    assert evidence["time_to_stable_seconds"] == pytest.approx(10.0 * 100.0 / 501.0)
    assert evidence["full_runtime_seconds"] == 10.0
    assert evidence["sinkhorn_audit"]["fallback_count"] == 0
    assert (
        evidence["sinkhorn_audit"]["scopes"]["update_local_ot"]["iterations"]["count"]
        == module.EXPECTED_UPDATE_CALLS
    )
    assert evidence["sinkhorn_audit"]["numeric_contract"]["numItermax"] == 1000

    bad = _metrics(module, seed=3407, solver="sinkhorn")
    bad["runs"][0]["extra"]["ot_solver_audit"]["scopes"]["update_local_ot"]["nonconverged_count"] = 1
    bad["runs"][0]["extra"]["ot_solver_audit"]["scopes"]["update_local_ot"]["sinkhorn_not_converged"] = 1
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(module.ExperimentContractError, match="update_local_ot"):
        module.validate_metrics(path, solver="sinkhorn", seed=3407)

    wrong_update = _metrics(module, seed=3407, solver="sinkhorn")
    update_scope = wrong_update["runs"][0]["extra"]["ot_solver_audit"]["scopes"]["update_local_ot"]
    update_scope["solver_requested"] = {"emd": 1, "sinkhorn": module.EXPECTED_UPDATE_CALLS - 1}
    update_scope["effective_solver"] = {"emd": 1, "sinkhorn": module.EXPECTED_UPDATE_CALLS - 1}
    path.write_text(json.dumps(wrong_update), encoding="utf-8")
    with pytest.raises(module.ExperimentContractError, match="update_local_ot scope"):
        module.validate_metrics(path, solver="sinkhorn", seed=3407)

    missing = _metrics(module, seed=3407, solver="sinkhorn")
    del missing["runs"][0]["extra"]["ot_solver_audit"]
    path.write_text(json.dumps(missing), encoding="utf-8")
    with pytest.raises(module.ExperimentContractError, match="missing extra.ot_solver_audit"):
        module.validate_metrics(path, solver="sinkhorn", seed=3407)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing", "must contain all 500 rounds"),
        ("wrong_length", "must contain all 500 rounds"),
        ("nonmonotonic", "monotonically nondecreasing"),
        ("exceeds_full", "cannot exceed full runtime"),
    ],
)
def test_validator_rejects_invalid_cumulative_runtime_trajectory(tmp_path, mutation, message):
    module = _load_module()
    path = tmp_path / "metrics.json"
    metrics = _metrics(module, seed=3407, solver="sinkhorn")
    trajectory = metrics["runs"][0]["trajectory"]
    if mutation == "missing":
        del trajectory["cumulative_runtime_seconds"]
    elif mutation == "wrong_length":
        trajectory["cumulative_runtime_seconds"].pop()
    elif mutation == "nonmonotonic":
        trajectory["cumulative_runtime_seconds"][250] = 0.001
    elif mutation == "exceeds_full":
        trajectory["cumulative_runtime_seconds"][-1] = 11.0
    path.write_text(json.dumps(metrics), encoding="utf-8")
    (tmp_path / module.RESOLVED_CONFIG_FILENAME).write_text(
        yaml.safe_dump(metrics["resolved_config"]), encoding="utf-8"
    )

    with pytest.raises(module.ExperimentContractError, match=message):
        module.validate_metrics(path, solver="sinkhorn", seed=3407)


def test_stable_round_time_mapping_includes_round_zero():
    module = _load_module()
    run = _metrics(module, seed=3407, solver="emd")["runs"][0]
    assert module.stable_relative_gap_round(run, initial_objective=3.0) == 100
    assert module.stable_round_time_seconds(run, stable_round=100) == pytest.approx(
        10.0 * 100.0 / 501.0
    )

    already_stable = {
        "trajectory": {
            "rounds": [1, 2],
            "objective_values": [1.0, 1.0],
            "cumulative_runtime_seconds": [0.5, 1.0],
        }
    }
    stable_round = module.stable_relative_gap_round(already_stable, initial_objective=1.0)
    assert stable_round == 0
    assert module.stable_round_time_seconds(already_stable, stable_round=stable_round) == 0.0


def test_suffix_stability_is_right_censored_when_horizon_leaves_run_minimum_band(tmp_path):
    module = _load_module()
    path = tmp_path / "metrics.json"
    metrics = _metrics(
        module,
        seed=3407,
        solver="sinkhorn",
        values=(2.0, 1.0, 1.05, 1.1),
        right_censored=True,
    )
    path.write_text(json.dumps(metrics), encoding="utf-8")
    (tmp_path / module.RESOLVED_CONFIG_FILENAME).write_text(
        yaml.safe_dump(metrics["resolved_config"]), encoding="utf-8"
    )

    evidence = module.validate_metrics(path, solver="sinkhorn", seed=3407)
    assert evidence["stable_relative_gap_0_1pct_reached"] is False
    assert evidence["stable_relative_gap_0_1pct_round"] is None
    assert evidence["time_to_stable_seconds"] is None
    assert evidence["horizon_round"] == 500
    assert evidence["observed_time_through_horizon_seconds"] == pytest.approx(
        10.0 * 500.0 / 501.0
    )
    run = metrics["runs"][0]
    assert module.stable_relative_gap_round(run, initial_objective=3.0) is None
    assert module.stable_relative_gap_evidence(run, initial_objective=3.0) == {
        "reached": False,
        "stable_round": None,
        "horizon_round": 500,
    }


def test_validator_rejects_diagnostic_fallback_unspecified_calls_and_bad_emd_audit(tmp_path):
    module = _load_module()
    path = tmp_path / "metrics.json"

    diagnostic = _metrics(module, seed=3407, solver="sinkhorn")
    scope = diagnostic["runs"][0]["extra"]["ot_solver_audit"]["scopes"]["round_diagnostic"]
    scope["fallback_count"] = scope["emd_fallbacks"] = 1
    path.write_text(json.dumps(diagnostic), encoding="utf-8")
    (tmp_path / module.RESOLVED_CONFIG_FILENAME).write_text(
        yaml.safe_dump(diagnostic["resolved_config"]), encoding="utf-8"
    )
    with pytest.raises(module.ExperimentContractError, match="round_diagnostic"):
        module.validate_metrics(path, solver="sinkhorn", seed=3407)

    unspecified = _metrics(module, seed=3407, solver="sinkhorn")
    scope = unspecified["runs"][0]["extra"]["ot_solver_audit"]["scopes"]["unspecified"]
    scope["solver_requested"]["emd"] = scope["effective_solver"]["emd"] = 1
    scope["effective_solver_status"] = "emd"
    path.write_text(json.dumps(unspecified), encoding="utf-8")
    with pytest.raises(module.ExperimentContractError, match="unspecified"):
        module.validate_metrics(path, solver="sinkhorn", seed=3407)

    bad_emd = _metrics(module, seed=3407, solver="emd")
    scope = bad_emd["runs"][0]["extra"]["ot_solver_audit"]["scopes"]["update_local_ot"]
    scope["solver_requested"]["emd"] -= 1
    scope["effective_solver"]["emd"] -= 1
    path.write_text(json.dumps(bad_emd), encoding="utf-8")
    (tmp_path / module.RESOLVED_CONFIG_FILENAME).write_text(
        yaml.safe_dump(bad_emd["resolved_config"]), encoding="utf-8"
    )
    with pytest.raises(module.ExperimentContractError, match="emd update_local_ot"):
        module.validate_metrics(path, solver="emd", seed=3407)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("baselines", "ours_decentralized_free_support_itg", "eta"), 0.123),
        (("baselines", "ours_decentralized_free_support_itg", "num_atoms"), 99),
        (("graph", "topology"), "fully_connected"),
    ],
)
def test_full_resolved_config_binding_rejects_scientific_tampering(tmp_path, path, value):
    module = _load_module()
    job = next(
        job
        for job in module.build_jobs(seeds=[3407], output_root=tmp_path)
        if job.solver == "sinkhorn"
    )
    metrics = _metrics(module, seed=job.seed, solver=job.solver)
    metrics["resolved_config"] = module._expected_resolved_config(job)
    cursor = metrics["resolved_config"]
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value
    job.output_dir.mkdir(parents=True)
    job.metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    job.resolved_config_path.write_text(yaml.safe_dump(metrics["resolved_config"]), encoding="utf-8")

    with pytest.raises(module.ExperimentContractError, match="full Job-derived expected config"):
        module.validate_metrics(job.metrics_path, solver=job.solver, seed=job.seed, job=job)


def test_job_provenance_rejects_current_source_hash_mismatch(tmp_path):
    module = _load_module()
    job = module.build_jobs(seeds=[3407], output_root=tmp_path)[0]
    hashes = module._source_hashes(
        base_config=module.BASE_CONFIG,
        variant_config=module.VARIANT_CONFIG,
        source_archive=module.SOURCE_ARCHIVE,
    )
    job.output_dir.mkdir(parents=True)
    job.metrics_path.write_text("{}\n", encoding="utf-8")
    job.resolved_config_path.write_text("{}\n", encoding="utf-8")
    module._atomic_write_json(job.provenance_path, module._job_provenance(job, hashes))
    altered = json.loads(json.dumps(hashes))
    altered["metrics"]["sha256"] = "0" * 64

    with pytest.raises(module.ExperimentContractError, match="provenance/source hash mismatch"):
        module._validate_job_provenance(job, altered)


def test_python_source_tree_hash_changes_for_any_nested_python_file(tmp_path):
    module = _load_module()
    root = tmp_path / "decentralized_wb"
    nested = root / "baselines"
    nested.mkdir(parents=True)
    (root / "graph.py").write_text("VALUE = 1\n", encoding="utf-8")
    target = nested / "method.py"
    target.write_text("VALUE = 2\n", encoding="utf-8")
    before = module._python_source_tree(root)

    target.write_text("VALUE = 3\n", encoding="utf-8")
    after = module._python_source_tree(root)

    assert before["file_count"] == 2
    assert before["tree_sha256"] != after["tree_sha256"]
    assert [item["path"] for item in before["files"]] == ["baselines/method.py", "graph.py"]


def test_runtime_source_drift_helper_rejects_changed_snapshot():
    module = _load_module()
    frozen = {"decentralized_wb_python_tree": {"tree_sha256": "a"}}
    observed = {"decentralized_wb_python_tree": {"tree_sha256": "b"}}
    with pytest.raises(module.ExperimentContractError, match="drift detected"):
        module._assert_source_snapshot_matches(frozen, observed)


def test_provenance_rejects_metrics_content_tampering(tmp_path):
    module = _load_module()
    job = module.build_jobs(seeds=[3407], output_root=tmp_path)[0]
    hashes = module._source_hashes(
        base_config=module.BASE_CONFIG,
        variant_config=module.VARIANT_CONFIG,
        source_archive=module.SOURCE_ARCHIVE,
    )
    job.output_dir.mkdir(parents=True)
    job.metrics_path.write_text('{"value": 1}\n', encoding="utf-8")
    job.resolved_config_path.write_text("seed: 3407\n", encoding="utf-8")
    module._atomic_write_json(job.provenance_path, module._job_provenance(job, hashes))

    job.metrics_path.write_text('{"value": 2}\n', encoding="utf-8")
    with pytest.raises(module.ExperimentContractError, match="provenance/source hash mismatch"):
        module._validate_job_provenance(job, hashes)


def test_manifest_compatibility_rejects_job_command_tampering():
    module = _load_module()
    jobs = module.build_jobs(seeds=[3407])
    base, variant = _configs()
    diff = module.assert_controlled_config_diff(base, variant)
    expected = module._new_manifest(
        jobs=jobs,
        diff_evidence=diff,
        base_config=module.BASE_CONFIG,
        variant_config=module.VARIANT_CONFIG,
        source_archive=module.SOURCE_ARCHIVE,
    )
    tampered = json.loads(json.dumps(expected))
    tampered["jobs"][jobs[0].job_id]["command"].append("--tampered")

    with pytest.raises(module.ExperimentContractError, match="differs at command"):
        module._assert_manifest_compatible(tampered, expected)

    tampered_schema = json.loads(json.dumps(expected))
    tampered_schema["schema_version"] = 999
    with pytest.raises(module.ExperimentContractError, match="schema_version"):
        module._assert_manifest_compatible(tampered_schema, expected)


def test_validator_rejects_nonempty_cuda_visibility(tmp_path):
    module = _load_module()
    path = tmp_path / "metrics.json"
    metrics = _metrics(module, seed=3407, solver="sinkhorn")
    metrics["thread_environment"]["CUDA_VISIBLE_DEVICES"] = "0"
    path.write_text(json.dumps(metrics), encoding="utf-8")
    (tmp_path / module.RESOLVED_CONFIG_FILENAME).write_text(
        yaml.safe_dump(metrics["resolved_config"]), encoding="utf-8"
    )

    with pytest.raises(module.ExperimentContractError, match="CPU-only"):
        module.validate_metrics(path, solver="sinkhorn", seed=3407)


def test_summary_contains_paired_aggregates_and_source_result_hashes(tmp_path):
    module = _load_module()
    jobs = module.build_jobs(
        seeds=[11, 22],
        base_config=PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_1024.yaml",
        variant_config=PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_1024_sinkhorn.yaml",
        output_root=tmp_path,
    )
    for job in jobs:
        job.output_dir.mkdir(parents=True)
        metric = _metrics(
            module,
            seed=job.seed,
            solver=job.solver,
            runtime=(10.0 if job.solver == "emd" else 8.0) + job.seed / 100.0,
            curve_shift=0.2 if job.seed == 22 else 0.0,
            right_censored=job.seed == 22 and job.solver == "sinkhorn",
        )
        metric["resolved_config"] = module._expected_resolved_config(job)
        job.metrics_path.write_text(json.dumps(metric), encoding="utf-8")
        job.resolved_config_path.write_text(
            yaml.safe_dump(metric["resolved_config"]),
            encoding="utf-8",
        )
    archive = tmp_path / "reference.zip"
    archive.write_bytes(b"source archive fixture")
    base_config = PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_1024.yaml"
    variant_config = PROJECT_ROOT / "configs" / "decentralized_baseline_objective_curves_1024_sinkhorn.yaml"
    diff = module.assert_controlled_config_diff(
        yaml.safe_load(base_config.read_text(encoding="utf-8")),
        yaml.safe_load(variant_config.read_text(encoding="utf-8")),
    )

    summary = module.build_summary(
        jobs=jobs,
        diff_evidence=diff,
        base_config=base_config,
        variant_config=variant_config,
        source_archive=archive,
    )

    assert summary["claim_tier"] == "controlled_baseline"
    assert [row["seed"] for row in summary["paired_seeds"]] == [11, 22]
    expected_time_delta = -2.0 * 100.0 / 501.0
    assert summary["aggregates"]["paired_sinkhorn_minus_emd"]["time_to_stable_seconds"][
        "stats"
    ][
        "mean"
    ] == pytest.approx(expected_time_delta)
    assert summary["aggregates"]["paired_sinkhorn_minus_emd"]["time_to_stable_seconds"][
        "stats"
    ][
        "sample_std"
    ] == pytest.approx(0.0)
    assert summary["aggregates"]["paired_sinkhorn_minus_emd"]["time_to_stable_seconds"][
        "reached_count"
    ] == 1
    assert summary["aggregates"]["paired_sinkhorn_minus_emd"]["time_to_stable_seconds"][
        "right_censored_count"
    ] == 1
    assert summary["aggregates"]["paired_sinkhorn_minus_emd"]["time_to_stable_seconds"][
        "total_count"
    ] == 2
    assert summary["aggregates"]["sinkhorn"]["stable_relative_gap_0_1pct_round"][
        "reached_count"
    ] == 1
    assert summary["aggregates"]["sinkhorn"]["stable_relative_gap_0_1pct_round"][
        "right_censored_count"
    ] == 1
    censored_pair = next(item for item in summary["paired_seeds"] if item["seed"] == 22)
    assert censored_pair["stable_comparison_right_censored"] is True
    assert censored_pair["sinkhorn_minus_emd"]["stable_relative_gap_0_1pct_round"] is None
    assert censored_pair["sinkhorn_minus_emd"]["time_to_stable_seconds"] is None
    assert censored_pair["sinkhorn_over_emd_time_to_stable_ratio"] is None
    no_hits = module._right_censored_aggregate([None, None])
    assert no_hits == {
        "reached_count": 0,
        "right_censored_count": 2,
        "total_count": 2,
        "stats": None,
    }
    assert summary["descriptive_full_runtime_seconds"]["paired_sinkhorn_minus_emd"][
        "mean"
    ] == -2.0
    assert summary["scope"]["complete_multibaseline_figure3_reproduction"] is False
    assert summary["scope"]["comparison"] == "ours-only local-solver ablation (EMD versus Sinkhorn)"
    emd_band = summary["trajectory_bands"]["emd"]
    assert emd_band["sample_count"] == 2
    assert emd_band["rounds"] == list(range(501))
    assert emd_band["mean"][0] == pytest.approx(3.1)
    assert emd_band["sample_std"][0] == pytest.approx(2**0.5 / 10.0)
    assert emd_band["mean"][-1] == pytest.approx(1.1)
    assert emd_band["sample_std"][-1] == pytest.approx(2**0.5 / 10.0)
    assert len(summary["result_metrics_hashes"]) == 4
    assert summary["source_hashes"]["reference_archive"]["sha256"] == module._sha256(archive)
    assert summary["source_hashes"]["decentralized_wb_python_tree"]["file_count"] > 10
    assert summary["scientific_diff_guard"]["status"] == "passed"


def test_nonempty_invalid_job_directory_is_never_overwritten(tmp_path):
    module = _load_module()
    job = module.build_jobs(seeds=[3407], output_root=tmp_path)[0]
    job.output_dir.mkdir(parents=True)
    (job.output_dir / "keep.txt").write_text("do not overwrite", encoding="utf-8")

    with pytest.raises(module.ExperimentContractError, match="refusing to overwrite"):
        module._validate_existing_job(job)
