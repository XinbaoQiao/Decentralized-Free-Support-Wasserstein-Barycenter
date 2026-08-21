import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = PROJECT_ROOT / "scripts" / "merge_added_baseline_metrics.py"
    spec = importlib.util.spec_from_file_location("merge_added_baseline_metrics", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(payload) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _protocol(seed=11):
    return {
        "budget": {"rounds": 500},
        "centralized_reference": {"value": 1},
        "common_initialization": {"value": 2},
        "convergence_policy": {"enabled": False},
        "execution": {"num_workers": 1},
        "fixed_support": {"grid_shape": [2, 2]},
        "graph": {"topology": "exponential"},
        "measure_setting": {"num_measures": 4},
        "resolved_config": {
            "budget": {"rounds": 500},
            "evaluation": {"objective_solver": "emd"},
            "execution": {"num_workers": 1},
            "fixed_support": {"grid_shape": [2, 2]},
            "graph": {"topology": "exponential", "seed": seed + 20},
            "measure_setting": {
                "num_measures": 4,
                "data_seed": seed,
                "train_sample_seed": seed + 1,
                "eval_sample_seed": seed + 2,
            },
            "seed": seed,
            "seed_sweep": {"seeds": [seed]},
            "baselines": {},
            "output_dir": "old",
        },
        "runtime": {"total_seconds": 1.5},
    }


def _original_run(method_id):
    return {
        "method_id": method_id,
        "trajectory": {"rounds": [0, 1], "objective_values": [2.0, 1.0]},
        "extra": {},
    }


def _a2dwb_state_audit(runner):
    checkpoints = []
    for index in range(501):
        checkpoints.append(
            {
                "round": index,
                "theta": 1.0,
                "max_abs_u": float(index),
                "max_abs_theta_squared_v": float(index),
                "max_abs_omega": float(index),
                "max_abs_delta": float(index),
                "max_abs_centered_dual": float(index),
                "max_cancellation_ratio": (
                    1.0e12 if index == 500 else float(index)
                ),
                "max_centered_normwise_condition_proxy": float(index),
                "max_expression_relative_error": 0.0,
                "max_softmax_input_reconstruction_error": 0.0,
                "max_primal_weight_l1_reconstruction_error": 0.0,
                "max_simplex_sum_error": 0.0,
                "min_primal_weight": 0.1,
                "max_effective_step_coefficient": float(index),
            }
        )
    limits = {
        "max_expression_relative_error": (
            runner.A2DWB_MAX_EXPRESSION_RELATIVE_ERROR
        ),
        "max_softmax_input_reconstruction_error": (
            runner.A2DWB_MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
        ),
        "max_primal_weight_l1_reconstruction_error": (
            runner.A2DWB_MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
        ),
    }
    return {
        "protocol": runner.A2DWB_NUMERICAL_AUDIT_PROTOCOL,
        "raw_state_nonfinite_count": 0,
        "simplex_fallback_count": 0,
        "limits": limits,
        "binding_metrics": list(limits),
        "passes_numerical_audit": True,
        "reference_precision": {
            "dtype": "longdouble",
            "bits": 64,
            "eps": 1.0842021724855044e-19,
            "float64_bits": 53,
        },
        "activation_summary": {
            "activation_count": 500 * 1024,
            "max_centered_normwise_condition_proxy": 500.0,
            "max_expression_relative_error": 0.0,
            "max_softmax_input_reconstruction_error": 0.0,
            "max_primal_weight_l1_reconstruction_error": 0.0,
            "max_cancellation_ratio": 1.0e12,
        },
        "checkpoints": checkpoints,
        "max_simplex_sum_error": 0.0,
        "min_primal_weight": 0.1,
        "max_cancellation_ratio": 1.0e12,
        "max_centered_normwise_condition_proxy": 500.0,
        "max_expression_relative_error": 0.0,
        "max_softmax_input_reconstruction_error": 0.0,
        "max_primal_weight_l1_reconstruction_error": 0.0,
        "state_decomposition_condition_proxy": {
            "metric": "max_cancellation_ratio",
            "binding": False,
            "max": 1.0e12,
        },
    }


def _controlled_run(module, method_id, *, qualification_sha256: str):
    trajectory = {
        "rounds": list(range(501)),
        "objective_values": [1.0] * 501,
        "consensus_residual": [0.0] * 501,
        "weight_update_residual": [0.0] * 501,
        "cumulative_runtime_seconds": [float(index) for index in range(501)],
        "cumulative_compute_cost_entries": [30 + 20 * index for index in range(501)],
        "cumulative_communication_scalars": [6 * index for index in range(501)],
        "cumulative_directed_messages": [2 * index for index in range(501)],
        "cumulative_node_activations": [2 * index for index in range(501)],
    }
    extra = {
        "claim_tier": "controlled-baseline",
        "readout_type": "offline_network_mean",
        "centralized_at_evaluation": True,
        "requested_rounds": 500,
        "completed_rounds": 500,
    }
    if method_id == "baheri_2025_log_gossip_sinkhorn":
        trajectory.update(
            {
                "cumulative_active_broadcasts": [2 * index for index in range(501)],
                "cumulative_outer_event_directed_messages": [
                    2 * index for index in range(501)
                ],
            }
        )
        extra.update(
            {
                "initialization_equations": {"z": "s"},
                "cap_hit_rate": 0.01,
            }
        )
        communication = {
            "node_activations": 1000,
            "active_broadcasts": 1000,
            "outer_event_directed_messages": 1000,
            "directed_messages": 1000,
            "communication_scalars": 3000,
        }
        computation = {
            "training_cost_entries": 5020,
            "objective_cost_entries": 5010,
            "histogram_projection_cost_entries": 10,
            "kernel_initialization_cost_entries": 10,
            "objective_cost_entries_per_evaluation": 10,
        }
    else:
        runner = module._load_added_runner()
        trajectory.update(
            {
                "cumulative_compute_cost_entries": [
                    20 + 20 * index for index in range(501)
                ],
                "cumulative_communication_scalars": [
                    6 + 6 * index for index in range(501)
                ],
                "cumulative_directed_messages": [
                    2 + 2 * index for index in range(501)
                ],
                "cumulative_broadcasts": [2 + 2 * index for index in range(501)],
                "cumulative_stochastic_samples": [2 * index for index in range(501)],
            }
        )
        extra.update(
            {
                "numerical_audit_protocol": runner.A2DWB_NUMERICAL_AUDIT_PROTOCOL,
                "state_audit": _a2dwb_state_audit(runner),
                "training_only_gamma_qualification": {
                    "artifact_sha256": qualification_sha256
                },
            }
        )
        communication = {
            "node_activations": 1000,
            "broadcasts": 1002,
            "directed_messages": 1002,
            "communication_scalars": 3006,
            "initialization_broadcasts": 2,
            "initialization_directed_messages": 2,
            "initialization_communication_scalars": 6,
        }
        computation = {
            "training_cost_entries": 5010,
            "objective_cost_entries": 5010,
            "initial_cache_cost_entries": 10,
            "objective_cost_entries_per_evaluation": 10,
            "stochastic_samples": 1000,
        }
    return {
        "method_id": method_id,
        "objective": {"source": "emd"},
        "trajectory": trajectory,
        "communication": communication,
        "computation": computation,
        "extra": extra,
    }


def _write_chain(
    tmp_path: Path,
    *,
    dry_run: bool = False,
    embedded_qualification_sha256: str | None = None,
):
    module = _load_module()
    runner = module._load_added_runner()
    seed = 11
    legacy_source_contract_sha256 = "e" * 64
    legacy_qualification_sha256 = "d" * 64
    failed_manifest_path = tmp_path / "failed_formal_manifest.json"
    failed_manifest_path.write_text(
        json.dumps(
            {
                "source_contract": {
                    "canonical_sha256": legacy_source_contract_sha256
                },
                "qualification": {
                    "artifact_sha256": legacy_qualification_sha256
                },
            }
        ),
        encoding="utf-8",
    )
    amendment = dict(module.EXPECTED_PROTOCOL_AMENDMENT)
    thresholds = {
        "max_expression_relative_error": (
            runner.A2DWB_MAX_EXPRESSION_RELATIVE_ERROR
        ),
        "max_softmax_input_reconstruction_error": (
            runner.A2DWB_MAX_SOFTMAX_INPUT_RECONSTRUCTION_ERROR
        ),
        "max_primal_weight_l1_reconstruction_error": (
            runner.A2DWB_MAX_PRIMAL_WEIGHT_L1_RECONSTRUCTION_ERROR
        ),
    }
    reference_precision = {
        "dtype": "longdouble",
        "bits": 64,
        "eps": 1.0842021724855044e-19,
        "float64_bits": 53,
    }
    failed_evidence = {
        "artifact": str(failed_manifest_path),
        "artifact_sha256": _sha256(failed_manifest_path),
        "source_contract_sha256": legacy_source_contract_sha256,
        "legacy_qualification_sha256": legacy_qualification_sha256,
        "failed_seeds": [3431, 3457],
        "legacy_failure_gate": "cancellation_ratio_bounded",
        "legacy_metrics_reused_as_pass_evidence": False,
    }
    qualification_path = tmp_path / "qualification.json"
    qualification_path.write_text(
        json.dumps(
            {
                "post_formal_amendment": amendment,
                "numerical_audit_protocol": (
                    runner.A2DWB_NUMERICAL_AUDIT_PROTOCOL
                ),
                "numerical_audit_thresholds": thresholds,
                "reference_precision": reference_precision,
                "failed_formal_manifest": failed_evidence,
            }
        ),
        encoding="utf-8",
    )
    qualification_sha256 = _sha256(qualification_path)
    embedded_hash = embedded_qualification_sha256 or qualification_sha256

    base = _protocol(seed)
    base["runs"] = [
        *[_original_run(method_id) for method_id in module.ORIGINAL_METHOD_IDS],
        _original_run("baheri_2025_log_gossip_sinkhorn"),
    ]
    added = _protocol(seed)
    added["thread_environment"] = module._load_added_runner().THREAD_ENV
    added["resolved_config"]["baselines"] = {
        method_id: {"enabled": True} for method_id in module.CONTROLLED_METHOD_IDS
    }
    added["runs"] = [
        _controlled_run(module, method_id, qualification_sha256=embedded_hash)
        for method_id in module.CONTROLLED_METHOD_IDS
    ]
    base_path = tmp_path / "base.json"
    added_path = tmp_path / "added.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    added_path.write_text(json.dumps(added), encoding="utf-8")

    authority_path = tmp_path / "RESULTS_INDEX.json"
    authority = {
        "figures": {
            "figure3": {
                "overall_status": "complete",
                "components": {
                    "objective_trajectories": {
                        "status": "complete",
                        "completed_seeds": [seed],
                        "artifacts": [
                            {
                                "authoritative": True,
                                "path": str(base_path),
                                "role": f"objective_trajectory_seed_{seed}",
                                "sha256": _sha256(base_path),
                                "size_bytes": base_path.stat().st_size,
                            }
                        ],
                    }
                },
            }
        }
    }
    authority_path.write_text(json.dumps(authority), encoding="utf-8")

    source_files = []
    for role in sorted(module.SOURCE_CONTRACT_ROLES):
        source_path = tmp_path / f"{role}.source"
        source_path.write_text(f"{role}\n", encoding="utf-8")
        source_files.append(
            {
                "role": role,
                "path": str(source_path),
                "size_bytes": source_path.stat().st_size,
                "sha256": _sha256(source_path),
            }
        )
    source_contract_payload = {
        "schema": module.SOURCE_CONTRACT_SCHEMA,
        "files": source_files,
    }
    source_contract_sha256 = _canonical_sha256(source_contract_payload)
    manifest_path = tmp_path / "manifest.json"
    manifest = {
        "experiment": "figure3_added_controlled_baselines",
        "dry_run": dry_run,
        "qualification": {
            "artifact": str(qualification_path),
            "artifact_sha256": qualification_sha256,
            "post_formal_amendment": amendment,
            "numerical_audit_protocol": runner.A2DWB_NUMERICAL_AUDIT_PROTOCOL,
            "numerical_audit_thresholds": thresholds,
            "reference_precision": reference_precision,
            "failed_formal_manifest": str(failed_manifest_path.resolve()),
            "failed_formal_manifest_sha256": _sha256(failed_manifest_path),
            "failed_formal_source_contract_sha256": (
                legacy_source_contract_sha256
            ),
            "failed_formal_legacy_qualification_sha256": (
                legacy_qualification_sha256
            ),
        },
        "source_contract": {
            **source_contract_payload,
            "canonical_sha256": source_contract_sha256,
            "post_run_verification": {
                "status": "passed",
                "expected_canonical_sha256": source_contract_sha256,
                "observed_canonical_sha256": source_contract_sha256,
            },
        },
        "jobs": [
            {
                "seed": seed,
                "metrics_path": str(added_path),
                "metrics_sha256": _sha256(added_path),
                "source_contract_sha256": source_contract_sha256,
                "validation": {
                    "status": "dry_run" if dry_run else "passed",
                    "method_ids": sorted(module.CONTROLLED_METHOD_IDS),
                    "qualification_sha256": qualification_sha256,
                    "source_contract_sha256": source_contract_sha256,
                },
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return module, base_path, added_path, authority_path, manifest_path


def _merge(module, base_path, added_path, authority_path, manifest_path, output_path):
    return module.merge_metrics(
        base_metrics_path=base_path,
        added_metrics_path=added_path,
        authority_index_path=authority_path,
        formal_manifest_path=manifest_path,
        output_path=output_path,
    )


def test_merge_accepts_valid_root_chain_and_records_unified_provenance(tmp_path):
    module, base_path, added_path, authority_path, manifest_path = _write_chain(tmp_path)
    output_path = tmp_path / "merged" / "metrics.json"

    merged = _merge(
        module,
        base_path,
        added_path,
        authority_path,
        manifest_path,
        output_path,
    )

    assert output_path.is_file()
    assert [item["method_id"] for item in merged["runs"]] == [
        *module.ORIGINAL_METHOD_IDS,
        *module.CONTROLLED_METHOD_IDS,
    ]
    assert merged["resolved_config"]["claim_tier"] == "controlled-baseline-augmented-figure"
    provenance = merged["provenance_root"]
    assert provenance["seed"] == 11
    assert provenance["authority_index"]["sha256"] == _sha256(authority_path)
    assert provenance["formal_manifest"]["sha256"] == _sha256(manifest_path)
    assert provenance["formal_manifest"]["source_contract_sha256"] == json.loads(
        manifest_path.read_text(encoding="utf-8")
    )["source_contract"]["canonical_sha256"]
    assert provenance["base_metrics"]["sha256"] == _sha256(base_path)
    assert provenance["added_metrics"]["sha256"] == _sha256(added_path)
    assert provenance["qualification"]["sha256"] == _sha256(
        tmp_path / "qualification.json"
    )
    amendment = provenance["protocol_amendment"]
    assert amendment["status"] == "post_formal_protocol_amendment"
    assert amendment["gamma_reopened"] is False
    assert amendment["screening_or_ranking_reopened"] is False
    assert amendment["legacy_formal_metrics_reused_as_pass_evidence"] is False
    assert amendment["failed_formal_manifest"]["failed_seeds"] == [3431, 3457]
    assert amendment["qualification"]["sha256"] == _sha256(
        tmp_path / "qualification.json"
    )


@pytest.mark.parametrize(
    ("target", "field", "message"),
    [
        ("qualification", "post_formal_amendment", "protocol amendment"),
        ("manifest", "numerical_audit_thresholds", "thresholds differs"),
        ("qualification", "failed_formal_manifest", "failed-formal provenance"),
    ],
)
def test_merge_rejects_missing_protocol_amendment_evidence(
    tmp_path, target, field, message
):
    module, base_path, added_path, authority_path, manifest_path = _write_chain(
        tmp_path
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    qualification_path = Path(manifest["qualification"]["artifact"])
    if target == "manifest":
        del manifest["qualification"][field]
    else:
        qualification = json.loads(qualification_path.read_text(encoding="utf-8"))
        del qualification[field]
        qualification_path.write_text(json.dumps(qualification), encoding="utf-8")
        manifest["qualification"]["artifact_sha256"] = _sha256(qualification_path)
        manifest["jobs"][0]["validation"]["qualification_sha256"] = _sha256(
            qualification_path
        )
        added = json.loads(added_path.read_text(encoding="utf-8"))
        a2dwb = next(
            item
            for item in added["runs"]
            if item["method_id"] == "zhang_2023_a2dwb"
        )
        a2dwb["extra"]["training_only_gamma_qualification"][
            "artifact_sha256"
        ] = _sha256(qualification_path)
        added_path.write_text(json.dumps(added), encoding="utf-8")
        manifest["jobs"][0]["metrics_sha256"] = _sha256(added_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _merge(
            module,
            base_path,
            added_path,
            authority_path,
            manifest_path,
            tmp_path / "out.json",
        )


def test_merge_rejects_tampered_protocol_amendment_even_when_rehashed(tmp_path):
    module, base_path, added_path, authority_path, manifest_path = _write_chain(
        tmp_path
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    qualification_path = Path(manifest["qualification"]["artifact"])
    qualification = json.loads(qualification_path.read_text(encoding="utf-8"))
    qualification["post_formal_amendment"]["gamma_reopened"] = True
    qualification_path.write_text(json.dumps(qualification), encoding="utf-8")
    manifest["qualification"]["post_formal_amendment"]["gamma_reopened"] = True
    manifest["qualification"]["artifact_sha256"] = _sha256(qualification_path)
    manifest["jobs"][0]["validation"]["qualification_sha256"] = _sha256(
        qualification_path
    )
    added = json.loads(added_path.read_text(encoding="utf-8"))
    a2dwb = next(
        item
        for item in added["runs"]
        if item["method_id"] == "zhang_2023_a2dwb"
    )
    a2dwb["extra"]["training_only_gamma_qualification"][
        "artifact_sha256"
    ] = _sha256(qualification_path)
    added_path.write_text(json.dumps(added), encoding="utf-8")
    manifest["jobs"][0]["metrics_sha256"] = _sha256(added_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="protocol amendment is invalid"):
        _merge(
            module,
            base_path,
            added_path,
            authority_path,
            manifest_path,
            tmp_path / "out.json",
        )


@pytest.mark.parametrize("target", ["base", "added"])
def test_merge_fails_when_indexed_or_manifest_metrics_are_tampered(tmp_path, target):
    module, base_path, added_path, authority_path, manifest_path = _write_chain(tmp_path)
    path = base_path if target == "base" else added_path
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["tampered"] = True
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="(size|SHA256) mismatch"):
        _merge(
            module,
            base_path,
            added_path,
            authority_path,
            manifest_path,
            tmp_path / "out.json",
        )


def test_merge_rejects_dry_run_manifest(tmp_path):
    module, base_path, added_path, authority_path, manifest_path = _write_chain(
        tmp_path,
        dry_run=True,
    )

    with pytest.raises(ValueError, match="non-dry"):
        _merge(
            module,
            base_path,
            added_path,
            authority_path,
            manifest_path,
            tmp_path / "out.json",
        )


def test_merge_rejects_wrong_embedded_qualification_hash(tmp_path):
    module, base_path, added_path, authority_path, manifest_path = _write_chain(
        tmp_path,
        embedded_qualification_sha256="f" * 64,
    )

    with pytest.raises(ValueError, match="qualification hash differs"):
        _merge(
            module,
            base_path,
            added_path,
            authority_path,
            manifest_path,
            tmp_path / "out.json",
        )


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("source_file", "source_contract (size|SHA256) mismatch"),
        ("source_hash", "source_contract SHA256 mismatch"),
        ("canonical_hash", "canonical SHA256 mismatch"),
    ],
)
def test_merge_rejects_source_contract_tampering(tmp_path, tamper, message):
    module, base_path, added_path, authority_path, manifest_path = _write_chain(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_contract = manifest["source_contract"]
    if tamper == "source_file":
        source_path = Path(source_contract["files"][0]["path"])
        source_path.write_text(source_path.read_text(encoding="utf-8") + "tampered\n")
    elif tamper == "source_hash":
        source_contract["files"][0]["sha256"] = "f" * 64
        canonical_payload = {
            "schema": source_contract["schema"],
            "files": source_contract["files"],
        }
        source_contract["canonical_sha256"] = _canonical_sha256(canonical_payload)
        source_contract["post_run_verification"]["expected_canonical_sha256"] = (
            source_contract["canonical_sha256"]
        )
        source_contract["post_run_verification"]["observed_canonical_sha256"] = (
            source_contract["canonical_sha256"]
        )
    else:
        source_contract["canonical_sha256"] = "f" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _merge(
            module,
            base_path,
            added_path,
            authority_path,
            manifest_path,
            tmp_path / "out.json",
        )


@pytest.mark.parametrize("binding", ["job", "validation"])
def test_merge_rejects_source_contract_job_binding_tampering(tmp_path, binding):
    module, base_path, added_path, authority_path, manifest_path = _write_chain(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if binding == "job":
        manifest["jobs"][0]["source_contract_sha256"] = "f" * 64
    else:
        manifest["jobs"][0]["validation"]["source_contract_sha256"] = "f" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="source_contract SHA256 mismatch"):
        _merge(
            module,
            base_path,
            added_path,
            authority_path,
            manifest_path,
            tmp_path / "out.json",
        )


def test_merge_rejects_failed_source_contract_post_run_verification(tmp_path):
    module, base_path, added_path, authority_path, manifest_path = _write_chain(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_contract"]["post_run_verification"]["status"] = "failed"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="post-run verification did not pass"):
        _merge(
            module,
            base_path,
            added_path,
            authority_path,
            manifest_path,
            tmp_path / "out.json",
        )


def test_merge_fails_on_frozen_protocol_mismatch(tmp_path):
    module, base_path, added_path, authority_path, manifest_path = _write_chain(tmp_path)
    added = json.loads(added_path.read_text(encoding="utf-8"))
    added["graph"] = {"topology": "grid"}
    added_path.write_text(json.dumps(added), encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["jobs"][0]["metrics_sha256"] = _sha256(added_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="graph"):
        _merge(
            module,
            base_path,
            added_path,
            authority_path,
            manifest_path,
            tmp_path / "out.json",
        )
