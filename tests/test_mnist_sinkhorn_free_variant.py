from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = PROJECT_ROOT / "scripts" / "run_mnist_sinkhorn_free_variant.py"
    spec = importlib.util.spec_from_file_location("run_mnist_sinkhorn_free_variant", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scope(*, emd: int = 0, sinkhorn: int = 0, nonconverged: int = 0, fallback: int = 0):
    return {
        "solver_requested": {"emd": emd, "sinkhorn": sinkhorn},
        "effective_solver": {"emd": emd, "sinkhorn": sinkhorn},
        "sinkhorn_calls": sinkhorn,
        "converged_count": sinkhorn - nonconverged,
        "nonconverged_count": nonconverged,
        "fallback_count": fallback,
    }


def _audit(*, agents: int = 2, rounds: int = 1, secondary: bool = True):
    update = agents * rounds
    diagnostic = update + (agents if secondary else 0)
    return {
        **_scope(emd=agents, sinkhorn=update + diagnostic),
        "fallback_count": 0,
        "nonconverged_count": 0,
        "numeric_contract": {"method": "sinkhorn", "numItermax": 1000},
        "scopes": {
            "update_local_ot": _scope(sinkhorn=update),
            "round_diagnostic": _scope(sinkhorn=diagnostic),
            "exact_emd_evaluation": _scope(emd=agents),
            "unspecified": _scope(),
        },
    }


def _write_fixture(tmp_path: Path) -> tuple[Path, Path]:
    authority = tmp_path / "authority"
    round_data = authority / "round_data"
    round_data.mkdir(parents=True)
    config = {
        "seed": 7,
        "output_dir": str(authority),
        "run": {
            "save_round_data": True,
            "round_data_dir": "round_data",
            "storage_mode": "checkpoint_only",
            "history_mode": "checkpoints",
            "round_metrics_mode": "checkpoints",
            "save_checkpoint_node_states": True,
            "checkpoints": {
                "fixed_support": [0, 1],
                "auxiliary_fixed_support": [0, 1],
                "free_support": [0, 1],
            },
            "progress_every": 1,
        },
        "dataset": {
            "source": "synthetic",
            "num_agents": 2,
            "image_shape": [2, 2],
        },
        "graph": {"topology": "ring"},
        "mixing": {"method": "metropolis", "gossip_steps": 1},
        "fixed_support": {"rounds": 1},
        "auxiliary_fixed_support": {"enabled": True, "rounds": 1},
        "free_support": {
            "rounds": 1,
            "num_atoms": 2,
            "initialization": "coarse_grid",
            "eta": 0.9,
            "solver": "emd",
            "sinkhorn_reg": 0.05,
        },
        "evaluation": {
            "objective_solver": "emd",
            "sinkhorn_reg": 0.05,
            "compute_sinkhorn_objective": True,
        },
        "visualization": {"image_size": 2},
        "execution": {
            "num_workers": 1,
            "ot_num_threads": 1,
            "ordered_agent_reduction": True,
            "compute_gossip_equivalence": False,
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    fixed_method = {"name": "fixed", "history": [{"round": 0, "value": 1.0}]}
    fixed_78_method = {"name": "fixed78", "history": [{"round": 0, "value": 2.0}]}
    metrics = {
        "seed": 7,
        "dataset": {"image_shape": [2, 2], "num_agents": 2},
        "graph": {"topology": "ring"},
        "visualization": {"image_size": 2},
        "methods": {
            "fixed_support": fixed_method,
            "fixed_78": fixed_78_method,
            "free_support": {
                "name": "free",
                "solver": "emd",
                "communication": {"scalar_payload_total": 8},
                "runtime": {"total_seconds": 1.0},
                "history": [],
                "final_emd_objective": 1.0,
                "final_sinkhorn_objective": 1.0,
            },
        },
        "runtime_by_phase": {},
        "round_data": {
            "enabled": True,
            "directory": "round_data",
            "storage_mode": "checkpoint_only",
            "history_mode": "checkpoints",
            "round_metrics_mode": "checkpoints",
            "files": {
                "adjacency": "adjacency.npy",
                "mixing_matrix": "mixing_matrix.npy",
                "manifest": "manifest.json",
            },
            "local_measures": {
                "storage": "dense_npy",
                "supports": "local_measure_supports.npy",
                "weights": "local_measure_weights.npy",
            },
            "fixed_support": {"support": "fixed_support.npy"},
            "fixed_78": {"support": "fixed_78_support.npy"},
            "free_support": {"initial_support": "free_initial_support.npy"},
        },
    }
    (authority / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (round_data / "manifest.json").write_text(
        json.dumps(metrics["round_data"], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    adjacency = np.array([[0.0, 1.0], [1.0, 0.0]])
    mixing = np.full((2, 2), 0.5)
    np.save(round_data / "adjacency.npy", adjacency)
    np.save(round_data / "mixing_matrix.npy", mixing)
    supports = np.array(
        [
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0, 0.0], [1.0, 1.0]],
        ],
        dtype=np.float64,
    )
    weights = np.full((2, 2), 0.5)
    np.save(round_data / "local_measure_supports.npy", supports)
    np.save(round_data / "local_measure_weights.npy", weights)
    np.save(round_data / "fixed_support.npy", supports[0])
    np.save(round_data / "fixed_78_support.npy", supports[0])
    np.save(round_data / "fixed_consensus_weights.npy", weights)
    np.save(round_data / "fixed_78_consensus_weights.npy", weights)
    np.save(round_data / "free_initial_support.npy", supports[0])
    return config_path, authority


def test_config_diff_gate_allows_only_solver_output_and_workers(tmp_path):
    module = _load_module()
    config_path, _ = _write_fixture(tmp_path)
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    variant = module.resolve_variant_config(
        base,
        output_dir=tmp_path / "variant",
        max_workers=2,
    )
    evidence = module.assert_solver_only_config(base, variant)
    assert evidence["scientific_change"] == {
        "free_support.solver": {"authority": "emd", "variant": "sinkhorn"}
    }
    assert evidence["evaluation_contract"]["objective_solver"] == "emd"
    tampered = copy.deepcopy(variant)
    tampered["free_support"]["eta"] = 0.5
    with pytest.raises(module.ExperimentContractError, match="free_support.eta"):
        module.assert_solver_only_config(base, tampered)


def test_tau_001_is_explicitly_recorded_as_a_reproduction_variant(tmp_path):
    module = _load_module()
    config_path, authority = _write_fixture(tmp_path)
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    variant = module.resolve_variant_config(
        base,
        output_dir=tmp_path / "tau_001",
        max_workers=1,
        sinkhorn_reg=0.01,
    )
    evidence = module.assert_solver_only_config(
        base,
        variant,
        expected_sinkhorn_reg=0.01,
    )
    assert variant["free_support"]["sinkhorn_reg"] == 0.01
    assert variant["evaluation"]["sinkhorn_reg"] == 0.01
    assert evidence["claim_tier"] == "reproduction-variant"
    assert evidence["scientific_change"] == {
        "free_support.solver": {"authority": "emd", "variant": "sinkhorn"},
        "free_support.sinkhorn_reg": {"authority": 0.05, "variant": 0.01},
        "evaluation.sinkhorn_reg": {"authority": 0.05, "variant": 0.01},
    }
    plan = module.dry_run_plan(
        config_path=config_path,
        authority_dir=authority,
        output_dir=tmp_path / "tau_001",
        max_workers=1,
        sinkhorn_reg=0.01,
    )
    assert plan["sinkhorn_reg"] == 0.01
    assert plan["output_dir"] == str(tmp_path / "tau_001")


@pytest.mark.parametrize("sinkhorn_reg", [0.0, -0.01, float("nan")])
def test_invalid_sinkhorn_regularization_is_rejected(tmp_path, sinkhorn_reg):
    module = _load_module()
    config_path, _ = _write_fixture(tmp_path)
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    with pytest.raises(module.ExperimentContractError, match="finite and positive"):
        module.resolve_variant_config(
            base,
            output_dir=tmp_path / "variant",
            max_workers=1,
            sinkhorn_reg=sinkhorn_reg,
        )


def test_authority_hash_detects_content_changes(tmp_path):
    module = _load_module()
    config_path, authority = _write_fixture(tmp_path)
    before = module.hash_authority(config_path=config_path, authority_dir=authority)
    path = authority / "round_data" / "fixed_support.npy"
    path.write_bytes(path.read_bytes() + b"tamper")
    after = module.hash_authority(config_path=config_path, authority_dir=authority)
    assert before["aggregate_sha256"] != after["aggregate_sha256"]


def test_baseline_preservation_rejects_metric_or_artifact_changes():
    module = _load_module()
    authority = {
        "methods": {
            "fixed_support": {"value": 1},
            "fixed_78": {"value": 2},
        },
        "round_data": {
            "fixed_support": {"file": "fixed.npy"},
            "fixed_78": {"file": "fixed_78.npy"},
        },
    }
    merged = copy.deepcopy(authority)
    evidence = {
        "file_count": 1,
        "files": [
            {"path": "fixed.npy", "authority_sha256": "a", "output_sha256": "a"}
        ],
    }
    assert module.validate_baseline_preservation(authority, merged, evidence)["status"] == "passed"
    merged["methods"]["fixed_support"]["value"] = 3
    with pytest.raises(module.ExperimentContractError, match="fixed_support"):
        module.validate_baseline_preservation(authority, merged, evidence)


def test_solver_audit_rejects_fallback_and_requires_exact_emd():
    module = _load_module()
    good = _audit()
    assert module.validate_solver_audit(
        good,
        num_agents=2,
        rounds=1,
        compute_sinkhorn_objective=True,
    )["expected_exact_emd_evaluation_calls"] == 2
    fallback = copy.deepcopy(good)
    fallback["fallback_count"] = 1
    with pytest.raises(module.ExperimentContractError, match="fallback"):
        module.validate_solver_audit(
            fallback,
            num_agents=2,
            rounds=1,
            compute_sinkhorn_objective=True,
        )
    wrong_eval = copy.deepcopy(good)
    wrong_eval["scopes"]["exact_emd_evaluation"]["solver_requested"]["emd"] = 1
    with pytest.raises(module.ExperimentContractError, match="every agent with EMD"):
        module.validate_solver_audit(
            wrong_eval,
            num_agents=2,
            rounds=1,
            compute_sinkhorn_objective=True,
        )


def test_synthetic_smoke_writes_merged_artifacts_without_touching_authority(tmp_path):
    module = _load_module()
    config_path, authority = _write_fixture(tmp_path)
    output = tmp_path / "variant"
    before = module.hash_authority(config_path=config_path, authority_dir=authority)
    provenance = module.run_variant(
        config_path=config_path,
        authority_dir=authority,
        output_dir=output,
        max_workers=1,
    )
    after = module.hash_authority(config_path=config_path, authority_dir=authority)
    assert before == after
    assert provenance["status"] == "complete"
    assert provenance["solver_audit_gate"]["expected_exact_emd_evaluation_calls"] == 2
    merged = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    authority_metrics = json.loads((authority / "metrics.json").read_text(encoding="utf-8"))
    assert merged["methods"]["fixed_support"] == authority_metrics["methods"]["fixed_support"]
    assert merged["methods"]["fixed_78"] == authority_metrics["methods"]["fixed_78"]
    assert merged["methods"]["free_support"]["solver"] == "sinkhorn"
    assert merged["methods"]["free_support"]["final_emd_objective"] >= 0.0
    audit = json.loads((output / "solver_audit.json").read_text(encoding="utf-8"))
    assert audit["scopes"]["exact_emd_evaluation"]["effective_solver"]["emd"] == 2
    assert audit["fallback_count"] == 0
    assert (output / "resolved_config.yaml").is_file()
    assert (output / "provenance.json").is_file()
    assert (output / "round_data" / "free_consensus_support.npy").is_file()
    assert (
        module._sha256(output / "round_data" / "fixed_support.npy")
        == module._sha256(authority / "round_data" / "fixed_support.npy")
    )
