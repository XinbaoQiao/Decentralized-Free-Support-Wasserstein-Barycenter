from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = PROJECT_ROOT / "scripts" / "run_sinkhorn_solver_variant.py"
    spec = importlib.util.spec_from_file_location("run_sinkhorn_solver_variant_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def module():
    return _load_module()


def _base_config(module, seed: int, output_dir: str, *, timing: bool) -> dict:
    convergence = {
        "enabled": timing,
        "metric": "objective_change" if timing else "successive_update_residual",
        "tolerance": 1.0e-5 if timing else 1.0e-6,
        "patience": 5 if timing else 2,
        "min_rounds": 20 if timing else 1,
    }
    baselines = {
        module.OURS_METHOD_ID: {
            "enabled": True,
            "num_atoms": 2,
            "eta": 0.8,
            "solver": "emd",
            "algorithm_variant": "interpolate_then_gossip",
        }
    }
    for method in module.OTHER_METHODS:
        baselines[method] = {"enabled": method != "baheri_2025_log_gossip_sinkhorn" or not timing}
    return {
        "seed": seed,
        "output_dir": output_dir,
        "seed_sweep": {"seeds": list(module.SEEDS)},
        "claim_tier": "reproduction_variant",
        "requested_change": "num_agents_1024",
        "measure_setting": {
            "num_measures": 2,
            "data_seed": seed,
            "train_sample_seed": seed + 1,
            "eval_sample_seed": seed + 2,
        },
        "fixed_support": {"grid_shape": [2, 2]},
        "graph": {"topology": "exponential", "seed": seed + 20, "mixing_method": "metropolis"},
        "budget": {"rounds": 200, "gossip_steps": 1, "convergence": convergence},
        "baselines": baselines,
        "evaluation": {"objective_solver": "emd", "sinkhorn_reg": 0.05},
        "execution": {
            "num_workers": 2,
            "ot_num_threads": 1,
            "method_schedule": "sequential",
            "ordered_agent_reduction": True,
            "compute_gossip_equivalence": False,
        },
    }


def _run_payload(module, *, solver: str, completed_rounds: int, offset: float) -> dict:
    rounds = list(range(1, completed_rounds + 1))
    values = [1.0 + offset + 0.2 / (round_number + 1) for round_number in rounds]
    extra = {
        "solver": solver,
        "completed_rounds": completed_rounds,
        "converged": completed_rounds < 200,
        "stopping_reason": "objective_change_tolerance" if completed_rounds < 200 else "max_rounds",
    }
    if solver == "sinkhorn":
        extra["allow_emd_fallback"] = False
        expected_sinkhorn = 2 * 2 * completed_rounds
        expected_emd = 2 * completed_rounds
        per_sinkhorn_scope = 2 * completed_rounds

        def scope(emd: int, sinkhorn: int) -> dict:
            return {
                "solver_requested": {"emd": emd, "sinkhorn": sinkhorn},
                "effective_solver": {"emd": emd, "sinkhorn": sinkhorn},
                "sinkhorn_calls": sinkhorn,
                "sinkhorn_converged": sinkhorn,
                "converged_count": sinkhorn,
                "sinkhorn_not_converged": 0,
                "nonconverged_count": 0,
                "emd_fallbacks": 0,
                "fallback_count": 0,
            }

        extra["ot_solver_audit"] = {
            "solver_requested": {"emd": expected_emd, "sinkhorn": expected_sinkhorn},
            "effective_solver": {"emd": expected_emd, "sinkhorn": expected_sinkhorn},
            "sinkhorn_calls": expected_sinkhorn,
            "sinkhorn_converged": expected_sinkhorn,
            "converged_count": expected_sinkhorn,
            "sinkhorn_not_converged": 0,
            "nonconverged_count": 0,
            "emd_fallbacks": 0,
            "fallback_count": 0,
            "numeric_contract": copy.deepcopy(module.EXPECTED_NUMERIC_CONTRACT),
            "scopes": {
                "update_local_ot": scope(0, per_sinkhorn_scope),
                "round_diagnostic": scope(0, per_sinkhorn_scope),
                "exact_emd_evaluation": scope(expected_emd, 0),
                "unspecified": scope(0, 0),
            },
        }
    return {
        "method_id": module.OURS_METHOD_ID,
        "trajectory": {"rounds": rounds, "objective_values": values},
        "runtime": {"total_seconds": completed_rounds * (0.8 if solver == "emd" else 0.6)},
        "extra": extra,
    }


def _metrics(module, config: dict, *, solver: str, completed_rounds: int, offset: float) -> dict:
    return {
        "resolved_config": config,
        "thread_environment": copy.deepcopy(module.EXPECTED_RECORDED_ENV),
        "common_initialization": {"initial_wb_objective": 1.3 + offset},
        "runs": [
            _run_payload(
                module,
                solver=solver,
                completed_rounds=completed_rounds,
                offset=offset,
            )
        ],
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_variant(module, job, source_config: dict, *, completed_rounds: int, offset: float) -> dict:
    variant_config = copy.deepcopy(source_config)
    variant_config["output_dir"] = job.output_dir.relative_to(module.PROJECT_ROOT).as_posix()
    variant_config["baselines"][module.OURS_METHOD_ID]["solver"] = "sinkhorn"
    variant_config["evaluation"]["sinkhorn_reg"] = job.sinkhorn_reg
    for method in module.OTHER_METHODS:
        variant_config["baselines"][method]["enabled"] = False
    metrics = _metrics(
        module,
        variant_config,
        solver="sinkhorn",
        completed_rounds=completed_rounds,
        offset=offset,
    )
    job.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(job.output_dir / module.METRICS_FILENAME, metrics)
    (job.output_dir / module.RESOLVED_FILENAME).write_text(
        yaml.safe_dump(variant_config, sort_keys=False), encoding="utf-8"
    )
    (job.output_dir / "baseline_comparison.csv").write_text("ok\n", encoding="utf-8")
    (job.output_dir / "baseline_comparison_table.tex").write_text("ok\n", encoding="utf-8")
    return metrics


def _synthetic_tree(module, root: Path) -> tuple[list, dict]:
    module.PROJECT_ROOT = root
    module.FORMAL_CONFIG = Path("configs/formal.yaml")
    module.BASELINE_RUNNER = Path("scripts/run_decentralized_baseline_comparison.py")
    module.RESULTS_INDEX = Path("outputs/paper_agents_1024/RESULTS_INDEX.json")
    (root / module.FORMAL_CONFIG).parent.mkdir(parents=True, exist_ok=True)
    (root / module.FORMAL_CONFIG).write_text("seed: 3407\n", encoding="utf-8")
    (root / module.BASELINE_RUNNER).parent.mkdir(parents=True, exist_ok=True)
    (root / module.BASELINE_RUNNER).write_text(
        "from decentralized_wb.snapshot_probe import VALUE\n"
        "assert VALUE == 'frozen'\n",
        encoding="utf-8",
    )
    (root / module.ORCHESTRATOR).write_text(
        "# synthetic validation orchestrator\n",
        encoding="utf-8",
    )
    package = root / "src/decentralized_wb"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "snapshot_probe.py").write_text("VALUE = 'frozen'\n", encoding="utf-8")
    jobs = module.build_jobs(Path("outputs/variant"))
    artifacts = {"objective_trajectories": [], "convergence_timing": []}
    for job in jobs:
        timing = job.phase == "timing"
        source_config = _base_config(
            module,
            job.seed,
            job.source_metrics.relative_to(root).parent.as_posix(),
            timing=timing,
        )
        completed = 25 if timing else 200
        source_metrics = _metrics(
            module,
            source_config,
            solver="emd",
            completed_rounds=completed,
            offset=0.0,
        )
        _write_json(job.source_metrics, source_metrics)
        sha = hashlib.sha256(job.source_metrics.read_bytes()).hexdigest()
        artifacts["convergence_timing" if timing else "objective_trajectories"].append(
            {
                "path": job.source_metrics.relative_to(root).as_posix(),
                "sha256": sha,
                "authoritative": True,
            }
        )
        _write_variant(
            module,
            job,
            source_config,
            completed_rounds=completed,
            offset=0.02,
        )
    index = {
        "figures": {
            "figure3": {
                "components": {
                    key: {"artifacts": value} for key, value in artifacts.items()
                }
            }
        }
    }
    _write_json(root / module.RESULTS_INDEX, index)
    _write_json(root / "outputs/variant/manifest.json", {"status": "complete"})
    module._create_source_snapshot(root / "outputs/variant")
    return jobs, index


def test_cli_and_command_contract(module):
    args = module.parse_args(
        [
            "--dry-run",
            "--phase",
            "timing",
            "--max-parallel",
            "3",
            "--output-root",
            "outputs/custom",
            "--max-load",
            "7.5",
            "--sinkhorn-reg",
            "0.01",
        ]
    )
    assert args.dry_run and args.phase == "timing"
    assert args.max_parallel == 3 and args.max_load == 7.5
    assert args.sinkhorn_reg == 0.01
    jobs = module.build_jobs(args.output_root, args.sinkhorn_reg)
    assert len(jobs) == 10
    assert [job.seed for job in jobs[:5]] == list(module.SEEDS)
    timing = next(job for job in jobs if job.phase == "timing" and job.seed == 3419)
    command = list(timing.command)
    assert command[1:5] == [
        "scripts/run_decentralized_baseline_comparison.py",
        "--config",
        "configs/decentralized_baseline_objective_curves_1024.yaml",
        "--output-dir",
    ]
    overrides = [command[index + 1] for index, value in enumerate(command) if value == "--override"]
    assert "measure_setting.data_seed=3419" in overrides
    assert "measure_setting.train_sample_seed=3420" in overrides
    assert "measure_setting.eval_sample_seed=3421" in overrides
    assert "graph.seed=3439" in overrides
    assert f"baselines.{module.OURS_METHOD_ID}.solver=sinkhorn" in overrides
    assert "evaluation.sinkhorn_reg=0.01" in overrides
    assert timing.sinkhorn_reg == 0.01
    assert set(module.TIMING_OVERRIDES) <= set(overrides)
    assert all(
        f"baselines.{method}.enabled=false" in overrides for method in module.OTHER_METHODS
    )
    assert module.THREAD_ENV == {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    assert module.RESOURCE_ENV == {"CUDA_VISIBLE_DEVICES": ""}


def test_config_diff_gate_allows_only_solver_pruning_and_output(module):
    source = _base_config(module, 3407, "outputs/source", timing=False)
    variant = copy.deepcopy(source)
    variant["output_dir"] = "outputs/variant"
    variant["baselines"][module.OURS_METHOD_ID]["solver"] = "sinkhorn"
    for method in module.OTHER_METHODS:
        variant["baselines"][method]["enabled"] = False
    module._assert_allowed_config_diff(source, variant)
    variant["baselines"][module.OURS_METHOD_ID]["eta"] = 0.7
    with pytest.raises(module.ContractError, match="outside the allowed"):
        module._assert_allowed_config_diff(source, variant)


def test_config_diff_gate_allows_explicit_sinkhorn_regularization(module):
    source = _base_config(module, 3407, "outputs/source", timing=False)
    variant = copy.deepcopy(source)
    variant["output_dir"] = "outputs/tau001"
    variant["baselines"][module.OURS_METHOD_ID]["solver"] = "sinkhorn"
    variant["evaluation"]["sinkhorn_reg"] = 0.01
    for method in module.OTHER_METHODS:
        variant["baselines"][method]["enabled"] = False
    module._assert_allowed_config_diff(
        source,
        variant,
        expected_sinkhorn_reg=0.01,
    )
    with pytest.raises(module.ContractError, match="does not match"):
        module._assert_allowed_config_diff(
            source,
            variant,
            expected_sinkhorn_reg=0.02,
        )


def test_config_diff_gate_allows_new_runner_default_only_when_disabled(module):
    source = _base_config(module, 3407, "outputs/source", timing=False)
    source["baselines"].pop("zhang_2023_a2dwb")
    variant = copy.deepcopy(source)
    variant["output_dir"] = "outputs/variant"
    variant["baselines"][module.OURS_METHOD_ID]["solver"] = "sinkhorn"
    for method in module.OTHER_METHODS:
        variant["baselines"].setdefault(method, {})["enabled"] = False
    module._assert_allowed_config_diff(source, variant)
    variant["baselines"]["zhang_2023_a2dwb"]["enabled"] = True
    with pytest.raises(module.ContractError, match="must be disabled"):
        module._assert_allowed_config_diff(source, variant)


def test_audit_alias_normalization_and_fallback_rejection(module, tmp_path):
    jobs, index = _synthetic_tree(module, tmp_path)
    job = jobs[0]
    validated = module.validate_variant(job, index)
    assert validated["audit"]["sinkhorn_calls"] == 800
    metrics_path = job.output_dir / module.METRICS_FILENAME
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    audit = metrics["runs"][0]["extra"]["ot_solver_audit"]
    audit["emd_fallbacks"] = audit["fallback_count"] = 1
    _write_json(metrics_path, metrics)
    with pytest.raises(module.ContractError, match="fallback"):
        module.validate_variant(job, index)


def test_variant_rejects_sinkhorn_run_that_allows_emd_fallback(module, tmp_path):
    jobs, index = _synthetic_tree(module, tmp_path)
    job = jobs[0]
    metrics_path = job.output_dir / module.METRICS_FILENAME
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["runs"][0]["extra"]["allow_emd_fallback"] = True
    _write_json(metrics_path, metrics)
    with pytest.raises(module.ContractError, match="must disable EMD fallback"):
        module.validate_variant(job, index)


def test_audit_gate_rejects_wrong_solver_purpose_scope(module, tmp_path):
    jobs, index = _synthetic_tree(module, tmp_path)
    job = jobs[0]
    metrics_path = job.output_dir / module.METRICS_FILENAME
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    scopes = metrics["runs"][0]["extra"]["ot_solver_audit"]["scopes"]
    expected = 2 * 200
    scopes["update_local_ot"] = copy.deepcopy(scopes["exact_emd_evaluation"])
    scopes["exact_emd_evaluation"] = {
        **copy.deepcopy(scopes["round_diagnostic"]),
        "solver_requested": {"emd": 0, "sinkhorn": expected},
        "effective_solver": {"emd": 0, "sinkhorn": expected},
    }
    _write_json(metrics_path, metrics)

    with pytest.raises(module.ContractError, match="update_local_ot requested-solver"):
        module.validate_variant(job, index)


def test_stable_round_requires_entry_and_all_later_values_in_band(module):
    rounds = [1, 2, 3, 4, 5, 6]
    values = [1.2, 1.0005, 1.003, 1.0008, 1.0, 1.0004]
    assert module.stable_round(rounds, values) == 4


def test_stable_round_returns_none_when_final_suffix_never_reenters_band(module):
    assert module.stable_round([1, 2, 3, 4], [1.0, 1.1, 1.2, 1.3]) is None


def test_seed_record_rejects_timing_trajectory_that_is_not_full_prefix(module):
    full_config = _base_config(module, 3407, "outputs/full", timing=False)
    timing_config = _base_config(module, 3407, "outputs/timing", timing=True)
    emd_full = _metrics(module, full_config, solver="emd", completed_rounds=200, offset=0.0)
    emd_timing = _metrics(module, timing_config, solver="emd", completed_rounds=25, offset=0.0)
    sinkhorn_full = _metrics(
        module,
        full_config,
        solver="sinkhorn",
        completed_rounds=200,
        offset=0.02,
    )
    sinkhorn_timing = _metrics(
        module,
        timing_config,
        solver="sinkhorn",
        completed_rounds=25,
        offset=0.02,
    )
    sinkhorn_timing["runs"][0]["trajectory"]["objective_values"][3] += 1.0e-4

    with pytest.raises(module.ContractError, match="timing objectives do not match"):
        module._seed_record(
            3407,
            emd_full=emd_full,
            emd_timing=emd_timing,
            sinkhorn_full=sinkhorn_full,
            sinkhorn_timing=sinkhorn_timing,
        )


def test_seed_record_marks_unobserved_stability_as_right_censored(module):
    full_config = _base_config(module, 3407, "outputs/full", timing=False)
    timing_config = _base_config(module, 3407, "outputs/timing", timing=True)
    emd_full = _metrics(module, full_config, solver="emd", completed_rounds=200, offset=0.0)
    emd_timing = _metrics(module, timing_config, solver="emd", completed_rounds=25, offset=0.0)
    sinkhorn_full = _metrics(
        module,
        full_config,
        solver="sinkhorn",
        completed_rounds=200,
        offset=0.02,
    )
    sinkhorn_timing = _metrics(
        module,
        timing_config,
        solver="sinkhorn",
        completed_rounds=25,
        offset=0.02,
    )
    sinkhorn_full["runs"][0]["trajectory"]["objective_values"][25:] = [1.2] * 175
    record = module._seed_record(
        3407,
        emd_full=emd_full,
        emd_timing=emd_timing,
        sinkhorn_full=sinkhorn_full,
        sinkhorn_timing=sinkhorn_timing,
    )
    assert record["sinkhorn"]["stable_round"] is None
    assert record["sinkhorn"]["stable_round_observed"] is False
    assert record["sinkhorn"]["stable_round_right_censor_lower_bound"] == 200
    assert record["sinkhorn"]["stable_time_seconds"] is None
    assert record["sinkhorn"]["stable_time_right_censor_lower_bound_seconds"] > 0.0
    assert record["paired_delta"]["stable_round"]["status"] == (
        "not_comparable_due_right_censoring"
    )


def test_resume_and_nonempty_partial_guard(module, tmp_path):
    jobs, index = _synthetic_tree(module, tmp_path)
    action, validation = module.classify_job(jobs[0], index)
    assert action == "resume"
    assert validation is not None
    partial = jobs[1]
    (partial.output_dir / module.METRICS_FILENAME).unlink()
    with pytest.raises(module.ContractError, match="refusing to overwrite"):
        module.classify_job(partial, index)
    fresh = jobs[2]
    for path in fresh.output_dir.iterdir():
        path.unlink()
    assert module.classify_job(fresh, index) == ("run", None)


def test_synthetic_aggregate_writes_machine_csv_png_and_pdf(module, tmp_path):
    _synthetic_tree(module, tmp_path)
    summary = module.aggregate(Path("outputs/variant"))
    output = tmp_path / "outputs/variant"
    assert summary["claim_tier"] == "reproduction-variant"
    assert summary["sinkhorn_tau"] == 0.05
    assert summary["scientific_difference"] == "ours local OT solver only: emd -> sinkhorn"
    assert len(summary["per_seed"]) == 5
    assert summary["aggregate"]["round160"]["sinkhorn"]["mean"] > summary["aggregate"]["round160"]["emd"]["mean"]
    assert summary["aggregate"]["round160"]["paired_absolute_delta"]["mean"] == pytest.approx(0.02)
    assert summary["aggregate"]["stable_round"]["sinkhorn"]["num_right_censored"] == 0
    assert len(summary["aggregate"]["run_minimum_round"]["sinkhorn"]["samples"]) == 5
    assert summary["solver_audit_totals"]["sinkhorn_calls"] == 4500
    assert summary["solver_audit_totals"]["sinkhorn_converged"] == 4500
    assert summary["solver_audit_totals"]["sinkhorn_not_converged"] == 0
    assert summary["solver_audit_totals"]["emd_fallbacks"] == 0
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["aggregate_artifacts"]) == 4
    for artifact in manifest["aggregate_artifacts"]:
        artifact_path = tmp_path / artifact["path"]
        assert artifact_path.stat().st_size == artifact["size_bytes"]
        assert hashlib.sha256(artifact_path.read_bytes()).hexdigest() == artifact["sha256"]
    assert (output / "sinkhorn_solver_variant_summary.json").is_file()
    assert (output / "sinkhorn_solver_variant_per_seed.csv").is_file()
    assert (output / "sinkhorn_solver_variant_comparison.png").stat().st_size > 100
    assert (output / "sinkhorn_solver_variant_comparison.pdf").read_bytes().startswith(b"%PDF-")


def test_dry_run_is_side_effect_free(module, tmp_path, capsys):
    module.PROJECT_ROOT = tmp_path
    module.FORMAL_CONFIG = Path("configs/formal.yaml")
    module.BASELINE_RUNNER = Path("scripts/baseline.py")
    output = Path("outputs/dry")
    assert module.main(
        [
            "--dry-run",
            "--phase",
            "full",
            "--output-root",
            str(output),
            "--sinkhorn-reg",
            "0.01",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["jobs"]) == 5
    assert payload["sinkhorn_reg"] == 0.01
    assert not (tmp_path / output).exists()


def test_code_contract_detects_source_drift(module, tmp_path):
    module.PROJECT_ROOT = tmp_path
    module.BASELINE_RUNNER = Path("scripts/baseline.py")
    runner = tmp_path / module.BASELINE_RUNNER
    runner.parent.mkdir(parents=True)
    runner.write_text("# frozen\n", encoding="utf-8")
    contract = module._code_contract()
    runner.write_text("# changed\n", encoding="utf-8")
    assert module._code_contract() != contract


def test_source_snapshot_freezes_runner_config_index_and_reference_metrics(module, tmp_path):
    jobs, _ = _synthetic_tree(module, tmp_path)
    snapshot = module._load_source_snapshot(tmp_path / "outputs/variant")
    assert "VALUE == 'frozen'" in snapshot.path_for(module.BASELINE_RUNNER).read_text(
        encoding="utf-8"
    )
    assert snapshot.path_for(module.FORMAL_CONFIG).is_file()
    assert snapshot.path_for(module.RESULTS_INDEX).is_file()
    assert snapshot.path_for(jobs[0].source_metrics).is_file()
    assert snapshot.launcher.is_file()

    live_runner = tmp_path / module.BASELINE_RUNNER
    live_runner.write_text("# later concurrent edit\n", encoding="utf-8")
    reloaded = module._load_source_snapshot(tmp_path / "outputs/variant")
    assert "VALUE == 'frozen'" in reloaded.path_for(module.BASELINE_RUNNER).read_text(
        encoding="utf-8"
    )


def test_snapshot_command_uses_frozen_launcher_and_config(module, tmp_path):
    jobs, _ = _synthetic_tree(module, tmp_path)
    snapshot = module._load_source_snapshot(tmp_path / "outputs/variant")
    command = list(module._snapshot_command(jobs[0], snapshot))
    assert command[1] == "outputs/variant/source_snapshot/launch_frozen_runner.py"
    config_index = command.index("--config") + 1
    assert command[config_index] == (
        "outputs/variant/source_snapshot/configs/formal.yaml"
    )
    assert "scripts/run_decentralized_baseline_comparison.py" not in command[1:]


def test_frozen_launcher_ignores_later_live_runner_and_package_edits(module, tmp_path):
    jobs, _ = _synthetic_tree(module, tmp_path)
    snapshot = module._load_source_snapshot(tmp_path / "outputs/variant")
    (tmp_path / module.BASELINE_RUNNER).write_text(
        "raise RuntimeError('live runner was executed')\n",
        encoding="utf-8",
    )
    (tmp_path / "src/decentralized_wb/snapshot_probe.py").write_text(
        "VALUE = 'changed'\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["DWB_FROZEN_PROJECT_ROOT"] = str(tmp_path)
    completed = subprocess.run(
        [sys.executable, str(snapshot.launcher)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_snapshot_loader_rejects_incomplete_package_closure(module, tmp_path):
    _synthetic_tree(module, tmp_path)
    manifest_path = (
        tmp_path
        / "outputs/variant"
        / module.SOURCE_SNAPSHOT_DIRNAME
        / module.SOURCE_SNAPSHOT_MANIFEST
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["package_files"].remove("src/decentralized_wb/snapshot_probe.py")
    _write_json(manifest_path, manifest)
    with pytest.raises(module.ContractError, match="package closure is incomplete"):
        module._load_source_snapshot(tmp_path / "outputs/variant")


def test_validation_snapshot_freezes_post_run_validator(module, tmp_path):
    _synthetic_tree(module, tmp_path)
    root = tmp_path / "outputs/variant"
    snapshot = module._create_validation_snapshot(root)
    assert snapshot.source.read_text(encoding="utf-8") == (
        "# synthetic validation orchestrator\n"
    )
    (tmp_path / module.ORCHESTRATOR).write_text(
        "# changed validator\n",
        encoding="utf-8",
    )
    with pytest.raises(module.ContractError, match="differs from the frozen"):
        module._load_validation_snapshot(root)
