from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = PROJECT_ROOT / "scripts" / "run_sharp_sinkhorn_free_variant.py"
    spec = importlib.util.spec_from_file_location("run_sharp_sinkhorn_free_variant", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scope(calls: int) -> dict:
    return {
        "solver_requested": {"emd": 0, "sinkhorn": calls},
        "effective_solver": {"emd": 0, "sinkhorn": calls},
        "sinkhorn_calls": calls,
        "converged_count": calls,
        "nonconverged_count": 0,
        "fallback_count": 0,
        "emd_fallbacks": 0,
    }


def _empty_scope() -> dict:
    return {
        "solver_requested": {"emd": 0, "sinkhorn": 0},
        "effective_solver": {"emd": 0, "sinkhorn": 0},
        "sinkhorn_calls": 0,
        "converged_count": 0,
        "nonconverged_count": 0,
        "fallback_count": 0,
        "emd_fallbacks": 0,
    }


def _audit(
    num_agents: int,
    rounds: int,
    *,
    sinkhorn_reg: float = 0.05,
) -> dict:
    calls = num_agents * rounds
    aggregate = _scope(2 * calls)
    return {
        **aggregate,
        "scopes": {
            "update_local_ot": _scope(calls),
            "round_diagnostic": _scope(calls),
            "exact_emd_evaluation": _empty_scope(),
            "unspecified": _empty_scope(),
        },
        "numeric_contract": {
            "method": "sinkhorn_epsilon_scaling",
            "effective_fallback_policy": "disabled",
            "numItermax": 1000,
            "stopThr": 1.0e-9,
            "dtype": "float64",
            "cost_metric": "sqeuclidean",
            "cost_scaling": "none",
            "marginal_tol": 1.0e-6,
        },
        "specialized_adapter": {
            "method": "sinkhorn_epsilon_scaling",
            "calls": 2 * calls,
            "reg": sinkhorn_reg,
            "fallback_enabled": False,
            "cost_arguments_forwarded_unchanged": True,
            "dtype": "float64",
            "marginal_tol": 1.0e-6,
            "terminal_nonconverged_calls": 0,
            "pot_nonconvergence_warnings": 0,
            "calls_with_pot_nonconvergence_warnings": 0,
            "warning_classification": "recorded",
        },
    }


def _synthetic_free_run(authority: dict) -> dict:
    initial = np.asarray(authority["artifacts"]["free_initial_support"], dtype=np.float64)
    support = initial + 0.01
    node_supports = np.repeat(
        support[None, :, :],
        repeats=int(authority["line"]["metadata"]["num_agents"]),
        axis=0,
    )
    weights = np.full(support.shape[0], 1.0 / support.shape[0], dtype=np.float64)
    display_round = int(authority["display_rounds"]["free"])
    return {
        "final_node_supports": node_supports,
        "final_support": support,
        "final_weights": weights,
        "final_round_idx": int(authority["resolved_config"]["free"]["rounds"]),
        "display_support": support,
        "display_weights": weights,
        "display_round": display_round,
        "last_metrics": {"consensus_residual": 0.0},
        "runtime_seconds": 0.01,
        "round_results_retained": 0,
    }


def test_strict_config_diff_allows_only_output_and_free_solver(tmp_path):
    module = _load_module()
    _, _, resolved, _ = module.validate_authority(10)
    variant = module.build_variant_config(resolved, output_dir=tmp_path / "10")
    assert module.controlled_config_diff(resolved, variant) == {
        "free.solver": {"authority": "emd", "variant": "sinkhorn"},
        "output_dir": {
            "authority": "outputs/sharp_features_fixed_vs_free_formal_10",
            "variant": str((tmp_path / "10").resolve()),
        },
    }
    variant["free"]["eta"] = 0.123
    with pytest.raises(module.ExperimentContractError, match=r"free\.eta"):
        module.controlled_config_diff(resolved, variant)


def test_tau001_config_diff_is_explicit_and_isolated(tmp_path):
    module = _load_module()
    _, _, resolved, _ = module.validate_authority(10)
    output_dir = tmp_path / "sinkhorn_tau_001" / "10"
    variant = module.build_variant_config(
        resolved,
        output_dir=output_dir,
        sinkhorn_reg=0.01,
    )
    assert module.controlled_config_diff(
        resolved,
        variant,
        sinkhorn_reg=0.01,
    ) == {
        "free.sinkhorn_reg": {"authority": 0.05, "variant": 0.01},
        "free.solver": {"authority": "emd", "variant": "sinkhorn"},
        "output_dir": {
            "authority": "outputs/sharp_features_fixed_vs_free_formal_10",
            "variant": str(output_dir.resolve()),
        },
    }
    assert variant["free"]["sinkhorn_reg"] == 0.01


def test_audit_requires_all_converged_and_rejects_fallback():
    module = _load_module()
    evidence = module.validate_sinkhorn_audit(_audit(10, 20), num_agents=10, rounds=20)
    assert evidence["expected_total"] == 400

    bad = _audit(10, 20)
    bad["scopes"]["round_diagnostic"]["fallback_count"] = 1
    bad["scopes"]["round_diagnostic"]["emd_fallbacks"] = 1
    with pytest.raises(module.ExperimentContractError, match="forbidden EMD fallback"):
        module.validate_sinkhorn_audit(bad, num_agents=10, rounds=20)

    bad = _audit(10, 20)
    bad["scopes"]["update_local_ot"]["nonconverged_count"] = 1
    with pytest.raises(module.ExperimentContractError, match="nonconverged"):
        module.validate_sinkhorn_audit(bad, num_agents=10, rounds=20)

    bad = _audit(10, 20)
    bad["specialized_adapter"]["terminal_nonconverged_calls"] = 1
    with pytest.raises(module.ExperimentContractError, match="terminal nonconvergence"):
        module.validate_sinkhorn_audit(bad, num_agents=10, rounds=20)

    with pytest.raises(module.ExperimentContractError, match="regularization mismatch"):
        module.validate_sinkhorn_audit(
            _audit(10, 20),
            num_agents=10,
            rounds=20,
            sinkhorn_reg=0.01,
        )


def test_formal_call_location_identifies_round_scope_and_agent():
    module = _load_module()
    assert module._formal_call_location(call=2, num_agents=10) == {
        "round": 1,
        "scope": "update_local_ot",
        "agent": 1,
        "call": 2,
    }
    assert module._formal_call_location(call=11, num_agents=10) == {
        "round": 1,
        "scope": "round_diagnostic",
        "agent": 0,
        "call": 11,
    }
    assert module._formal_call_location(call=21, num_agents=10) == {
        "round": 2,
        "scope": "update_local_ot",
        "agent": 0,
        "call": 21,
    }


def test_exact_emd_evaluator_contract_rejects_sinkhorn_objective():
    module = _load_module()
    objective = {
        "train_emd": 1.0,
        "eval_emd": 2.0,
        "evaluator": {
            "objective_solver": "emd2",
            "exact_discrete_measures": True,
            "rendering_used": False,
        },
    }
    module.validate_exact_emd_objective(objective)
    objective["evaluator"]["objective_solver"] = "sinkhorn"
    with pytest.raises(module.ExperimentContractError, match="exact EMD2"):
        module.validate_exact_emd_objective(objective)


def test_merge_preserves_authority_payload_hashes_and_renderer_contract(tmp_path):
    module = _load_module()
    config_path, metrics_path, resolved, authority = module.validate_authority(10)
    variant = module.build_variant_config(resolved, output_dir=tmp_path / "10")
    bindings = module.authority_bindings(
        config_path=config_path,
        metrics_path=metrics_path,
        metrics=authority,
    )
    free_run = _synthetic_free_run(authority)
    dataset = module.sharp_runner._build_dataset(variant)
    merged = module.merge_metrics(
        authority_metrics=authority,
        authority_config=resolved,
        variant_config=variant,
        free_run=free_run,
        audit=_audit(10, 20),
        dataset=dataset,
        initial_support=np.asarray(authority["artifacts"]["free_initial_support"], dtype=np.float64),
        bindings=bindings,
    )

    assert merged["methods"]["fixed"] == authority["methods"]["fixed"]
    assert merged["methods"]["centralized"] == authority["methods"]["centralized"]
    assert merged["methods"]["free"]["params"]["solver"] == "sinkhorn"
    assert merged["methods"]["free"]["objective"]["evaluator"]["objective_solver"] == "emd2"
    assert merged["variant_provenance"]["variant_solver_sinkhorn_reg"] == 0.05
    assert merged["variant_provenance"]["evaluation_contract"] == {
        "objective_solver": "emd2",
        "exact_discrete_measures": True,
        "compute_sinkhorn_objective": False,
        "sinkhorn_reg": 0.05,
        "sinkhorn_reg_status": "dormant",
    }
    assert (
        merged["variant_provenance"]["authority_bindings"]["fixed_payload_sha256"]
        == bindings["fixed_payload_sha256"]
    )
    contract = module.validate_renderer_contract(metrics=merged, config=variant, scale=10)
    assert contract["state"]["free_support"].shape == (50, 2)
    assert contract["stored_endpoints"].shape == (10, 2, 2)


def test_merge_rejects_authority_hash_mismatch(tmp_path):
    module = _load_module()
    config_path, metrics_path, resolved, authority = module.validate_authority(10)
    variant = module.build_variant_config(resolved, output_dir=tmp_path / "10")
    bindings = module.authority_bindings(
        config_path=config_path,
        metrics_path=metrics_path,
        metrics=authority,
    )
    bindings["centralized_payload_sha256"] = "0" * 64
    with pytest.raises(module.ExperimentContractError, match="centralized payload hash"):
        module.merge_metrics(
            authority_metrics=authority,
            authority_config=resolved,
            variant_config=variant,
            free_run=_synthetic_free_run(authority),
            audit=_audit(10, 20),
            dataset=module.sharp_runner._build_dataset(variant),
            initial_support=np.asarray(
                authority["artifacts"]["free_initial_support"],
                dtype=np.float64,
            ),
            bindings=bindings,
        )


def test_tau001_metadata_separates_solver_reg_from_dormant_evaluation_reg(tmp_path):
    module = _load_module()
    config_path, metrics_path, resolved, authority = module.validate_authority(10)
    variant = module.build_variant_config(
        resolved,
        output_dir=tmp_path / "tau001" / "10",
        sinkhorn_reg=0.01,
    )
    merged = module.merge_metrics(
        authority_metrics=authority,
        authority_config=resolved,
        variant_config=variant,
        free_run=_synthetic_free_run(authority),
        audit=_audit(10, 20, sinkhorn_reg=0.01),
        dataset=module.sharp_runner._build_dataset(variant),
        initial_support=np.asarray(
            authority["artifacts"]["free_initial_support"],
            dtype=np.float64,
        ),
        bindings=module.authority_bindings(
            config_path=config_path,
            metrics_path=metrics_path,
            metrics=authority,
        ),
    )
    provenance = merged["variant_provenance"]
    evaluator = merged["methods"]["free"]["objective"]["evaluator"]
    assert provenance["variant_solver_sinkhorn_reg"] == 0.01
    assert provenance["evaluation_contract"]["sinkhorn_reg"] == 0.05
    assert provenance["evaluation_contract"]["sinkhorn_reg_status"] == "dormant"
    assert evaluator["sinkhorn_reg"] == 0.05
    assert evaluator["compute_sinkhorn_objective"] is False


def test_actual_tiny_sinkhorn_smoke_has_no_fallback():
    module = _load_module()
    _, _, resolved, authority = module.validate_authority(10)
    tiny = deepcopy(resolved)
    tiny["line"]["num_agents"] = 2
    tiny["line"]["local_support_size_train"] = 4
    tiny["line"]["local_support_size_eval"] = 4
    tiny["line"]["domain"] = {"low": [-0.1, -0.1], "high": [0.1, 0.1]}
    tiny["line"]["endpoint_min_separation"] = 0.001
    tiny["free"]["rounds"] = 1
    tiny["free"]["num_atoms"] = 4
    tiny["free"]["solver"] = "sinkhorn"
    tiny["centralized"]["num_atoms"] = 4
    tiny["execution"]["num_workers"] = 1
    tiny["visualization"]["display_rounds"]["free"] = 1
    dataset = module.sharp_runner._build_dataset(tiny)
    adjacency = module.build_graph_topology(2, "ring", seed=int(tiny["graph"]["seed"]))
    mixing = module.build_mixing_matrix(adjacency, method=tiny["mixing"]["method"])
    initial = module.sharp_runner._initial_free_support(
        tiny,
        module.sharp_runner._domain_for_grid(tiny, dataset),
    )
    with module._sinkhorn_method_adapter() as adapter_audit:
        module.reset_ot_solver_audit()
        runner = module.InterpolateThenGossipRunner(
            measures=dataset.train_measures,
            initial_support=initial,
            mixing_matrix=mixing,
            gossip_steps=int(tiny["mixing"]["gossip_steps"]),
            rounds=1,
            eta=float(tiny["free"]["eta"]),
            solver="sinkhorn",
            sinkhorn_reg=0.05,
            algorithm_variant=tiny["free"]["algorithm_variant"],
            num_workers=1,
            compute_gossip_equivalence=False,
            allow_emd_fallback=False,
        )
        runner.run(retain_history=False)
        audit = module._specialized_sinkhorn_audit(
            module.get_ot_solver_audit(),
            adapter_audit,
        )
    module.validate_sinkhorn_audit(audit, num_agents=2, rounds=1)
    assert authority["methods"]["centralized"]["params"]["solver"] == "emd"


def test_formal_plain_and_log_sinkhorn_fail_but_epsilon_scaling_preflight_passes():
    module = _load_module()
    for scale in (10, 1024):
        _, _, resolved, _ = module.validate_authority(scale)
        dataset = module.sharp_runner._build_dataset(resolved)
        initial = module.sharp_runner._initial_free_support(
            resolved,
            module.sharp_runner._domain_for_grid(resolved, dataset),
        )
        weights = np.full(initial.shape[0], 1.0 / initial.shape[0], dtype=np.float64)
        module.reset_ot_solver_audit()
        with pytest.raises(FloatingPointError, match="fallback is disabled"):
            module.compute_ot_plan(
                initial,
                weights,
                dataset.train_measures[0],
                solver="sinkhorn",
                sinkhorn_reg=0.05,
                audit_scope="update_local_ot",
                allow_emd_fallback=False,
            )
        assert module.get_ot_solver_audit()["scopes"]["update_local_ot"]["emd_fallbacks"] == 0

        module.reset_ot_solver_audit()
        with module._sinkhorn_method_adapter(method="sinkhorn_log"):
            with pytest.raises(FloatingPointError, match="did not satisfy"):
                module.compute_ot_plan(
                    initial,
                    weights,
                    dataset.train_measures[1],
                    solver="sinkhorn",
                    sinkhorn_reg=0.05,
                    audit_scope="update_local_ot",
                    allow_emd_fallback=False,
                )
        failed_log_scope = module.get_ot_solver_audit()["scopes"]["update_local_ot"]
        assert failed_log_scope["nonconverged_count"] == 1
        assert failed_log_scope["emd_fallbacks"] == 0

        preflight = module.formal_initial_sinkhorn_preflight(config=resolved)
        assert preflight["status"] == "passed"
        assert preflight["method"] == "sinkhorn_epsilon_scaling"
        assert preflight["emd_fallbacks"] == 0
        assert preflight["terminal_nonconverged_calls"] == 0
        assert 1 in preflight["sampled_agent_indices"]


def test_dry_run_plans_both_scales_without_writing(tmp_path):
    command = [
        sys.executable,
        "scripts/run_sharp_sinkhorn_free_variant.py",
        "--scale",
        "both",
        "--dry-run",
        "--output-dir",
        str(tmp_path),
    ]
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["formal_execution_started"] is False
    assert [job["scale"] for job in payload["jobs"]] == [10, 1024]
    assert all(job["scientific_config_diff"]["free.solver"]["variant"] == "sinkhorn" for job in payload["jobs"])
    assert all(job["status"] == "ready" for job in payload["jobs"])
    assert all(
        job["numeric_preflight"]["method"] == "sinkhorn_epsilon_scaling"
        for job in payload["jobs"]
    )
    assert all(job["numeric_preflight"]["emd_fallbacks"] == 0 for job in payload["jobs"])
    assert not any(tmp_path.iterdir())


def test_tau001_dry_run_records_selected_reg_without_writing(tmp_path):
    command = [
        sys.executable,
        "scripts/run_sharp_sinkhorn_free_variant.py",
        "--scale",
        "10",
        "--dry-run",
        "--sinkhorn-reg",
        "0.01",
        "--output-dir",
        str(tmp_path),
    ]
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    job = payload["jobs"][0]
    assert job["status"] == "ready"
    assert job["variant_solver_sinkhorn_reg"] == 0.01
    assert job["evaluation_contract"] == {
        "objective_solver": "emd2",
        "compute_sinkhorn_objective": False,
        "sinkhorn_reg": 0.05,
        "sinkhorn_reg_status": "dormant",
    }
    assert job["scientific_config_diff"]["free.sinkhorn_reg"] == {
        "authority": 0.05,
        "variant": 0.01,
    }
    assert job["numeric_preflight"]["emd_fallbacks"] == 0
    assert not any(tmp_path.iterdir())
