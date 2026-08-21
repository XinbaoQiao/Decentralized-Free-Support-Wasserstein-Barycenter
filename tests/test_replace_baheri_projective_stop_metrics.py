from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

from decentralized_wb.added_baseline_provenance import (
    canonical_sha256,
    validate_merged_provenance,
)
from provenance_chain_fixture import attach_five_seed_provenance


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = PROJECT_ROOT / "scripts" / "replace_baheri_projective_stop_metrics.py"
    spec = importlib.util.spec_from_file_location(
        "replace_baheri_projective_stop_metrics",
        path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
    }


def _config(module, seed: int) -> dict[str, Any]:
    return {
        "measure_setting": {
            "num_measures": 4,
            "dimension": 2,
            "data_seed": seed,
            "train_sample_seed": seed + 1,
            "eval_sample_seed": seed + 2,
        },
        "graph": {
            "topology": "exponential",
            "mixing_method": "metropolis",
            "seed": seed + 20,
        },
        "fixed_support": {"grid_shape": [2, 2]},
        "evaluation": {"objective_solver": "emd", "sinkhorn_reg": 0.05},
        "seed": seed,
        "seed_sweep": {"seeds": list(module.SEEDS)},
        "baselines": {
            method_id: {"enabled": True, "version": "frozen"}
            for method_id in module.EXPECTED_METHOD_IDS
        },
        "output_dir": "frozen",
    }


def _base_payload(module, seed: int) -> dict[str, Any]:
    config = _config(module, seed)
    runs = []
    for method_id in module.EXPECTED_METHOD_IDS:
        run = {
            "method_id": method_id,
            "trajectory": {"rounds": [0, 1], "objective_values": [2.0, 1.0]},
            "marker": f"frozen-{method_id}-{seed}",
        }
        if method_id == module.METHOD_ID:
            run["final_wb_objective"] = 0.125
            run["extra"] = {
                "completed_rounds": 500,
                "offline_consensus_mean_weights": [0.2, 0.3, 0.5],
            }
        runs.append(run)
    return {
        "resolved_config": config,
        "runs": runs,
        "runtime": {"total_seconds": 12.0},
        "artifacts": {"merged_metrics": f"seed_{seed}/old.json"},
    }


def _replacement_payload(module, seed: int) -> dict[str, Any]:
    config = _config(module, seed)
    config["baselines"][module.METHOD_ID] = {
        "enabled": True,
        "convergence_metric": "projective_log_scaling_residual",
        "convergence_tolerance": 1.0e-6,
        "initialization": "shared_uniform",
    }
    config["baselines"]["zhang_2023_a2dwb"]["enabled"] = False
    return {
        "resolved_config": config,
        "runs": [
            {
                "method_id": module.METHOD_ID,
                "trajectory": {
                    "rounds": [0, 1],
                    "objective_values": [2.0, 0.75],
                },
                "extra": {
                    "claim_tier": "controlled-baseline",
                    "completed_rounds": 7,
                    "initialization": "shared_uniform",
                    "initialization_audit": {
                        "round_zero_is_shared_uniform": True,
                    },
                    "offline_consensus_mean_weights": [
                        0.2000000001,
                        0.2999999998,
                        0.5000000001,
                    ],
                    "paper_constraint_alignment": {
                        "common_fixed_support": True,
                        "same_free_support_feasible_set_as_ours": False,
                    },
                },
                "final_wb_objective": 0.1250000000003,
                "marker": f"projective-stop-{seed}",
            }
        ],
    }


class _FakeRunner:
    @staticmethod
    def validate_metrics_payload(payload, *, expected_seed):
        run = payload["runs"][0]
        return {
            "status": "passed",
            "seed": expected_seed,
            "method_id": run["method_id"],
            "marker": run["marker"],
        }


def _fixture(tmp_path: Path, module, monkeypatch):
    base_root = tmp_path / "base"
    replacement_root = tmp_path / "replacement"
    output_root = tmp_path / "output"
    timing_root = tmp_path / "timing"
    curve_paths = []
    replacement_paths = []
    timing_paths = []
    for seed in module.SEEDS:
        curve_path = base_root / f"seed_{seed}" / module.METRICS_FILENAME
        replacement_path = (
            replacement_root
            / f"seed_{seed}"
            / "run"
            / module.METRICS_FILENAME
        )
        timing_path = timing_root / f"seed_{seed}.json"
        _write_json(curve_path, _base_payload(module, seed))
        _write_json(replacement_path, _replacement_payload(module, seed))
        _write_json(timing_path, {"resolved_config": {"seed": seed}})
        curve_paths.append(curve_path)
        replacement_paths.append(replacement_path)
        timing_paths.append(timing_path)
    attach_five_seed_provenance(curve_paths, timing_paths)

    source_file = tmp_path / "source.py"
    source_file.write_text("SOURCE = 'frozen'\n", encoding="utf-8")
    source_files = [
        {"role": role, **_record(source_file)}
        for role in sorted(module.REQUIRED_SOURCE_ROLES)
    ]
    runtime_environment = {
        "python_implementation": "CPython",
        "python_version": "3.test",
        "packages": {
            "numpy": "test",
            "scipy": "test",
            "POT": "test",
            "PyYAML": "test",
        },
    }
    canonical_source = {
        "schema": module.SOURCE_CONTRACT_SCHEMA,
        "files": source_files,
        "runtime_environment": runtime_environment,
    }
    source_hash = canonical_sha256(canonical_source)
    manifest = {
        "schema": module.MANIFEST_SCHEMA,
        "experiment": module.MANIFEST_EXPERIMENT,
        "claim_tier": "controlled-baseline",
        "paper_exact": False,
        "dry_run": False,
        "parameter_contract": {
            "controlled_initialization": (
                "shared uniform actual algorithm state"
            ),
            "objective_trace": (
                "exact EMD after each completed outer iteration"
            ),
            "nonalignable": "fixed common support differs from free support",
        },
        "stopping_contract": {
            "stop_is_data_dependent": True,
            "post_stop_updates": False,
        },
        "source_contract": {
            **canonical_source,
            "canonical_sha256": source_hash,
            "post_run_verification": {
                "status": "passed",
                "observed_canonical_sha256": source_hash,
            },
        },
        "jobs": [
            {
                "seed": seed,
                "metrics": _record(path),
                "source_contract_sha256": source_hash,
                "validation": _FakeRunner.validate_metrics_payload(
                    _replacement_payload(module, seed),
                    expected_seed=seed,
                ),
            }
            for seed, path in zip(module.SEEDS, replacement_paths, strict=True)
        ],
    }
    manifest_path = replacement_root / "manifest.json"
    _write_json(manifest_path, manifest)
    monkeypatch.setattr(module, "_load_replacement_runner", lambda: _FakeRunner)
    return {
        "base_root": base_root,
        "replacement_root": replacement_root,
        "output_root": output_root,
        "manifest_path": manifest_path,
        "timing_paths": timing_paths,
        "replacement_paths": replacement_paths,
    }


@pytest.fixture
def module():
    return _load_module()


def test_replaces_only_baheri_and_validates_both_provenance_chains(
    tmp_path,
    module,
    monkeypatch,
):
    paths = _fixture(tmp_path, module, monkeypatch)
    outputs = module.replace_all(
        base_root=paths["base_root"],
        replacement_root=paths["replacement_root"],
        manifest_path=paths["manifest_path"],
        output_root=paths["output_root"],
    )
    payloads = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in outputs
    ]
    provenance = validate_merged_provenance(
        curve_metric_paths=outputs,
        curve_payloads=payloads,
        timing_metric_paths=paths["timing_paths"],
    )
    assert len(provenance["baheri_projective_stop_replacements"]) == 5
    for seed, output, payload in zip(module.SEEDS, outputs, payloads, strict=True):
        base = json.loads(
            (
                paths["base_root"] / f"seed_{seed}" / module.METRICS_FILENAME
            ).read_text(encoding="utf-8")
        )
        replacement = json.loads(
            paths["replacement_paths"][module.SEEDS.index(seed)].read_text(
                encoding="utf-8"
            )
        )
        output_runs = {run["method_id"]: run for run in payload["runs"]}
        base_runs = {run["method_id"]: run for run in base["runs"]}
        assert output_runs[module.METHOD_ID] == replacement["runs"][0]
        audit = payload["provenance_root"][
            "baheri_projective_stop_replacement"
        ]["terminal_consistency"]
        assert audit["status"] == "passed"
        assert audit["base_completed_outer_rounds"] == 500
        assert audit["replacement_completed_outer_rounds"] == 7
        assert audit["offline_consensus_mean_weights"]["l1_delta"] <= 1.0e-8
        assert audit["offline_consensus_mean_weights"]["linf_delta"] <= 1.0e-9
        assert audit["final_wb_objective"]["abs_delta"] <= 1.0e-10
        for method_id in module.PRESERVED_METHOD_IDS:
            assert canonical_sha256(output_runs[method_id]) == canonical_sha256(
                base_runs[method_id]
            )
        assert output.is_file()


def test_current_output_is_atomically_overwritten(
    tmp_path,
    module,
    monkeypatch,
):
    paths = _fixture(tmp_path, module, monkeypatch)
    for seed in module.SEEDS:
        stale_path = (
            paths["output_root"] / f"seed_{seed}" / module.METRICS_FILENAME
        )
        stale_path.parent.mkdir(parents=True, exist_ok=True)
        stale_path.write_text('{"status":"stale"}\n', encoding="utf-8")

    outputs = module.replace_all(
        base_root=paths["base_root"],
        replacement_root=paths["replacement_root"],
        manifest_path=paths["manifest_path"],
        output_root=paths["output_root"],
    )

    assert len(outputs) == len(module.SEEDS)
    for output in outputs:
        payload = json.loads(output.read_text(encoding="utf-8"))
        assert payload.get("status") != "stale"
        assert len(payload["runs"]) == len(module.EXPECTED_METHOD_IDS)


@pytest.mark.parametrize("drift_target", ["frozen_base", "replacement"])
def test_validate_merged_provenance_fails_closed_on_chain_drift(
    tmp_path,
    module,
    monkeypatch,
    drift_target,
):
    paths = _fixture(tmp_path, module, monkeypatch)
    outputs = module.replace_all(
        base_root=paths["base_root"],
        replacement_root=paths["replacement_root"],
        manifest_path=paths["manifest_path"],
        output_root=paths["output_root"],
    )
    payloads = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in outputs
    ]
    target = (
        paths["base_root"] / f"seed_{module.SEEDS[0]}" / module.METRICS_FILENAME
        if drift_target == "frozen_base"
        else paths["replacement_paths"][0]
    )
    drifted = json.loads(target.read_text(encoding="utf-8"))
    drifted["tampered"] = True
    _write_json(target, drifted)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        validate_merged_provenance(
            curve_metric_paths=outputs,
            curve_payloads=payloads,
            timing_metric_paths=paths["timing_paths"],
        )


def test_shared_protocol_drift_is_rejected_before_any_output(
    tmp_path,
    module,
    monkeypatch,
):
    paths = _fixture(tmp_path, module, monkeypatch)
    replacement_path = paths["replacement_paths"][0]
    replacement = json.loads(replacement_path.read_text(encoding="utf-8"))
    replacement["resolved_config"]["evaluation"]["objective_solver"] = "sinkhorn"
    _write_json(replacement_path, replacement)
    manifest = json.loads(paths["manifest_path"].read_text(encoding="utf-8"))
    manifest["jobs"][0]["metrics"] = _record(replacement_path)
    _write_json(paths["manifest_path"], manifest)
    with pytest.raises(
        module.ReplacementContractError,
        match=r"resolved_config\.evaluation",
    ):
        module.replace_all(
            base_root=paths["base_root"],
            replacement_root=paths["replacement_root"],
            manifest_path=paths["manifest_path"],
            output_root=paths["output_root"],
        )
    assert not paths["output_root"].exists()


def test_manifest_validation_must_match_recomputed_validation(
    tmp_path,
    module,
    monkeypatch,
):
    paths = _fixture(tmp_path, module, monkeypatch)
    manifest = json.loads(paths["manifest_path"].read_text(encoding="utf-8"))
    manifest["jobs"][0]["validation"] = copy.deepcopy(
        manifest["jobs"][0]["validation"]
    )
    manifest["jobs"][0]["validation"]["marker"] = "unbound"
    _write_json(paths["manifest_path"], manifest)
    with pytest.raises(
        module.ReplacementContractError,
        match="validation is not bound",
    ):
        module.replace_all(
            base_root=paths["base_root"],
            replacement_root=paths["replacement_root"],
            manifest_path=paths["manifest_path"],
            output_root=paths["output_root"],
        )
    assert not paths["output_root"].exists()


def test_terminal_consistency_threshold_fails_closed(
    tmp_path,
    module,
    monkeypatch,
):
    paths = _fixture(tmp_path, module, monkeypatch)
    replacement_path = paths["replacement_paths"][0]
    replacement = json.loads(replacement_path.read_text(encoding="utf-8"))
    replacement["runs"][0]["extra"]["offline_consensus_mean_weights"][0] += 2.0e-8
    _write_json(replacement_path, replacement)
    manifest = json.loads(paths["manifest_path"].read_text(encoding="utf-8"))
    manifest["jobs"][0]["metrics"] = _record(replacement_path)
    manifest["jobs"][0]["validation"] = _FakeRunner.validate_metrics_payload(
        replacement,
        expected_seed=module.SEEDS[0],
    )
    _write_json(paths["manifest_path"], manifest)
    with pytest.raises(
        module.ReplacementContractError,
        match="inconsistent with the accepted prior terminal",
    ):
        module.replace_all(
            base_root=paths["base_root"],
            replacement_root=paths["replacement_root"],
            manifest_path=paths["manifest_path"],
            output_root=paths["output_root"],
        )
    assert not paths["output_root"].exists()
